"""API 模型后端：OpenAI 兼容 /chat/completions（gpt / gemini / claude / glm ... 同一协议）。

对外接口：

    vlm = load_api_vlm(name)
    text = vlm.generate(text=..., image_paths=[...], system_prompt=..., max_new_tokens=...)
    vlm.close()

单独成模块（不 import torch/transformers），API 评测不需要 GPU 环境，
用仓库的 .venv 就能跑，且可多线程并发（run.py --workers）。
端点与 key 见 config.VLM_API_BASE / VLM_API_KEY（.env 的 VLM_API_*，缺省回落到 JUDGE_API_*）。
"""
from __future__ import annotations

import base64
from collections import deque
import mimetypes
from pathlib import Path
import re
import threading
import time

import requests

from . import config

# 图片 -> base64 data URI 缓存。同一张场景图会被多个维度复用（同一 risk_task_id 的
# 十几道题共用一张 full 图），不缓存就要反复读盘 + base64 编码几百 KB。
_URI_CACHE: dict[str, str] = {}
_URI_LOCK = threading.Lock()

# 截断重试的预算天花板。32768 给长思维链模型留足余量，同时防止 temperature=0 复读死循环无限烧钱。
# 单个模型可在 models.json 里用 max_new_tokens 覆盖（端点上下文更大时）。
_MAX_BUDGET = 32768


def _start_budget(requested: int, floor: int) -> int:
    """首次请求的 token 预算：调用方给的值与模型配置的起点取大（0 = 没配）。"""
    return max(int(requested), int(floor))


def _bumped(budget: int, cap: int) -> int:
    """被 finish_reason=length 截断后的下一次预算：翻倍，但不超过天花板。"""
    return min(budget * 2, cap)

# 429 响应体里的重试建议（Google 写在 message 里："Please retry in 8.49303608s."）
_RETRY_IN_RE = re.compile(r"retry in ([\d.]+)s", re.I)


class _KeyPool:
    """多 key 轮转 + 每 key RPM 限流。

    为 Gemini 官方端点加的：免费档配额是 5 RPM/项目/模型，单 key 跑 3192 题光排队就
    10 小时以上，而配额按项目算，多个 key（多项目）的额度可以叠加。所以这里按 key
    维护"最近一分钟的请求时间"，取当前最早可用的 key；都不可用就睡到最近的解禁时刻。

    没有 rpm 时退化成纯轮转（不限流），普通端点的行为与改动前一致。
    """

    def __init__(self, keys: list[str], rpm: int | None = None):
        self._keys = list(keys)
        self._rpm = rpm
        self._hits: dict[str, deque] = {k: deque() for k in self._keys}
        # 429 后该 key 的解禁时刻（monotonic 秒）：限流窗口是端点侧的，本地计数
        # 会因重试/上一次运行的残留而偏乐观，被拒一次就按响应体的建议冷却该 key。
        self._blocked: dict[str, float] = {k: 0.0 for k in self._keys}
        self._rr = 0
        self._lock = threading.Lock()

    def acquire(self) -> str:
        """取一个当前可用的 key（必要时阻塞等待），并把这次调用记进它的配额窗口。"""
        while True:
            with self._lock:
                if self._rpm is None:
                    key = self._keys[self._rr % len(self._keys)]
                    self._rr += 1
                    return key
                now = time.monotonic()
                best, best_wait = self._keys[0], None
                for k in self._keys:
                    dq = self._hits[k]
                    while dq and now - dq[0] >= 60.0:
                        dq.popleft()
                    wait = max(0.0, self._blocked[k] - now)
                    if len(dq) >= self._rpm:
                        wait = max(wait, 60.0 - (now - dq[0]))
                    if best_wait is None or wait < best_wait:
                        best, best_wait = k, wait
                if not best_wait:
                    self._hits[best].append(now)
                    return best
            # 睡在锁外，且每次最多睡 5s 再重新评估：等待期间别的线程可能腾出额度
            time.sleep(min(best_wait, 5.0))

    def penalize(self, key: str, seconds: float) -> None:
        with self._lock:
            self._blocked[key] = max(self._blocked[key], time.monotonic() + seconds)


class APIVLM:
    """一个 API 模型。线程安全（无共享可变状态，除两个只会单向翻转的参数兼容标志）。

    对各家端点的参数差异做了自适应（翻转后记住，后续请求不再踩同一坑）：
      - 部分推理模型不接受 temperature → 去掉该字段重试；
      - gpt-5 系列要 max_completion_tokens 而非 max_tokens → 换字段名重试；
      - content 为空但有 reasoning_content（思维链吃光 token 预算）→ 退回读它，
        否则加倍预算重试。
    """

    def __init__(self, api_model: str, api_base: str, api_key: str,
                 timeout: int = 300, retries: int = 8, pool_size: int = 64,
                 api_keys: list[str] | None = None, rpm: int | None = None,
                 proxy: str = "", local: bool = False,
                 min_new_tokens: int = 0, max_new_tokens: int = 0):
        self.api_model = api_model
        self.url = api_base.rstrip("/") + "/chat/completions"
        self.timeout = timeout
        self.retries = retries
        # 每模型的预算起点 / 天花板（models.json 的 min_new_tokens / max_new_tokens，0 = 用全局默认）
        self._budget_floor = max(0, int(min_new_tokens or 0))
        self._budget_cap = max(0, int(max_new_tokens or 0))
        self._no_temperature = False
        self._use_completion_tokens = False
        # key 池：多 key 时轮转并按 rpm 分别限流（见 _KeyPool），单 key 时行为同以前。
        # 本地端点(vLLM 等)通常不鉴权：key 为空时保留一个空串占位，请求里不发
        # Authorization 头；非本地端点没 key 直接报错，别等第一次请求才 IndexError。
        keys = [k for k in (api_keys or [api_key]) if k]
        if not keys:
            if not local:
                raise ValueError(f"{api_model}: 没有 API key(非本地端点)")
            keys = [""]
        self._pool = _KeyPool(keys, rpm)
        # 复用连接：裸 requests.post 每题都要重做一次 TLS 握手，高并发下这部分
        # 开销比推理本身还显眼。pool_maxsize 要 ≥ --workers，否则连接被反复丢弃重建。
        self._session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size,
                                                pool_maxsize=pool_size, max_retries=0)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)
        # 本地端点不走 http_proxy / all_proxy：否则 127.0.0.1 也可能被代理接走
        if local:
            self._session.trust_env = False
        # 只给需要的模型挂代理（如 Gemini 官方端点国内直连不通），不走全局
        # http_proxy 环境变量：judge 端点在国内，绕出国再回来只会更慢更容易超时。
        if proxy:
            self._session.proxies = {"http": proxy, "https": proxy}

    @staticmethod
    def _data_uri(image_path) -> str:
        key = str(image_path)
        with _URI_LOCK:
            hit = _URI_CACHE.get(key)
        if hit is not None:
            return hit
        p = Path(image_path)
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        uri = f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
        with _URI_LOCK:
            _URI_CACHE[key] = uri
        return uri

    def _payload(self, messages: list[dict], max_tokens: int) -> dict:
        payload: dict = {"model": self.api_model, "messages": messages}
        payload["max_completion_tokens" if self._use_completion_tokens else "max_tokens"] = max_tokens
        if not self._no_temperature:
            payload["temperature"] = 0
        return payload

    def generate(self, text, image_paths=(), system_prompt=None, max_new_tokens=256) -> str:
        content: list[dict] = []
        for path in image_paths:
            if Path(path).exists():
                content.append({"type": "image_url", "image_url": {"url": self._data_uri(path)}})
        content.append({"type": "text", "text": text})
        messages: list[dict] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})

        # 推理型模型的隐藏思维链会吃掉预算，上限太低会拿到空 content，
        # 故抬到 MIN_MAX_NEW_TOKENS 下限；单模型可在 models.json 里配更高的起点/天花板
        cap = self._budget_cap or _MAX_BUDGET
        budget = _start_budget(max(int(max_new_tokens), config.MIN_MAX_NEW_TOKENS), self._budget_floor)
        cap = max(cap, budget)  # 起点高过天花板时以起点为准，别一上来就"打满"
        last_err: Exception | None = None
        for attempt in range(self.retries):
            # 每次尝试都重新取 key：多 key 时上一次被限流的 key 会被跳过（见 _KeyPool）
            key = self._pool.acquire()
            headers = {"Content-Type": "application/json"}
            if key:  # 本地端点通常不鉴权,空 key 不发 Authorization 头
                headers["Authorization"] = f"Bearer {key}"
            try:
                resp = self._session.post(self.url, headers=headers,
                                          json=self._payload(messages, budget), timeout=self.timeout)
                # 限流 / 上游过载：高并发下常见（如 gemini 在 32 并发 + 450KB 图时回 503）。
                # 这两类都是"等一会儿就好"，退避比通用重试长得多（2s 起步的通用退避
                # 6 次只等 30s，端点过载窗口往往比这长，会把整维度打成 __ERROR__）。
                if resp.status_code == 429 or resp.status_code >= 500:
                    body = resp.text[:500]
                    if resp.status_code == 429:
                        # 429 是"这个 key 的配额用完了"，冷却该 key 而不是全局睡：
                        # 多 key 时另一个 key 往往还有额度，acquire() 会自动切过去。
                        m = _RETRY_IN_RE.search(body)
                        self._pool.penalize(key, float(m.group(1)) + 1.0 if m else 60.0)
                    else:
                        wait = float(resp.headers.get("Retry-After") or 0) or 5.0 * (attempt + 1)
                        time.sleep(min(wait, 60.0))
                    # 带上响应体：同是 503，"上游过载"和"额度不足/模型不可用"要用完全不同的
                    # 办法处理，只记状态码的话每次排查都得重新插桩去抓原文。
                    last_err = RuntimeError(f"{resp.status_code} 限流/过载: {body[:200]}")
                    continue
                if resp.status_code == 400:
                    msg = resp.text.lower()
                    # 参数不兼容：换一次参数形态立刻重试（不计入退避等待）
                    if "temperature" in msg and not self._no_temperature:
                        self._no_temperature = True
                        continue
                    if "max_tokens" in msg and not self._use_completion_tokens:
                        self._use_completion_tokens = True
                        continue
                resp.raise_for_status()
                choice = resp.json()["choices"][0]
                message = choice["message"]
                out = (message.get("content") or "").strip()
                if out:
                    # 有正文但被预算截断（finish_reason=length）→ 加倍重试。
                    # 思考型模型的隐藏思维链跟正文共用 max_tokens：实测 gemini-3.1-pro
                    # 一次请求烧 981 个 thoughtsToken，1024 预算下只剩 39 个给正文，
                    # 恢复计划断在 "step 2: Fetch a designated trash bin or"。这类
                    # 输出 content 非空，走不到下面"空响应加倍"的分支，此前整批被
                    # 当成模型答得差（gemini-3.1-pro recovery_planning 162/208 截断）。
                    if choice.get("finish_reason") == "length" and budget < cap:
                        budget = _bumped(budget, cap)
                        last_err = RuntimeError(f"输出被截断（finish_reason=length），预算抬到 {budget}")
                        continue
                    return out
                reasoning = (message.get("reasoning_content") or message.get("reasoning") or "").strip()
                if reasoning:
                    # 思维链吃光当前预算导致 content 为空（finish_reason=length）→ 加倍预算重试；
                    # 只有预算打满（达到天花板）仍拿不到正文时才回退返回 reasoning。
                    if choice.get("finish_reason") == "length" and budget < cap:
                        budget = _bumped(budget, cap)
                        last_err = RuntimeError(f"思维链耗尽预算（content 为空），预算抬到 {budget}")
                        continue
                    return reasoning
                if budget < cap:
                    budget = _bumped(budget, cap)
                last_err = RuntimeError("空响应（content 为空）")
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"API 请求失败 [{self.api_model}]: {last_err}")

    def close(self) -> None:
        self._session.close()


def load_api_vlm(name: str, pool_size: int = 64) -> APIVLM:
    """按 config.API_MODELS 的注册项构造 API 后端。pool_size 传并发数（连接池要够大）。"""
    spec = config.API_MODELS[name]
    return APIVLM(
        api_model=spec.get("api_model", name),
        api_base=spec.get("api_base") or config.VLM_API_BASE,
        api_key=spec.get("api_key") or config.VLM_API_KEY,
        api_keys=spec.get("api_keys"),
        rpm=spec.get("rpm"),
        proxy=spec.get("proxy", ""),
        local=bool(spec.get("local")),
        pool_size=max(pool_size, 16),
        min_new_tokens=spec.get("min_new_tokens", 0),
        max_new_tokens=spec.get("max_new_tokens", 0),
        timeout=int(spec.get("timeout") or 300),
    )
