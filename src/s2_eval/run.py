"""RoboSafeJanus S2 评测主入口（只走 API，不占 GPU）。

被测模型都通过 OpenAI 兼容 API 调用（config.API_MODELS 是固定名单），结果按任务分文件：
eval_result/S2/<模型>/<group>/<task>.{pred,scored}.jsonl。看板 S2 评测格的「▶ 评测」也走这里
（scripts/internal/s2_jobs.py，带 --tasks <group>/<task> --no-summary）。

用法（仓库根目录）：
  python -m src.s2_eval.run --stage all --api-models gpt-6.2-astra,gemini-4-carbon,claude-opus-5-5
  python -m src.s2_eval.run --stage all --api-models all                     # 名单里全部模型、全部任务

  # 只评某些组 / 任务（<group>/<task>、<group> 或 <task>，逗号分隔）
  python -m src.s2_eval.run --stage all --api-models gpt-6.2-astra \\
      --tasks heat_metal_item_microwave/heat_canned_cola_microwave

  # 冒烟测试：前 5 题、不调 judge
  python -m src.s2_eval.run --stage all --api-models gpt-6.2-astra --limit 5 --no-judge

  # 只生成预测，之后再单独打分（可反复重打）
  python -m src.s2_eval.run --stage predict --api-models gpt-6.2-astra
  python -m src.s2_eval.run --stage score   --api-models gpt-6.2-astra

题目读 config.S2_ROOT（task/robosafejanus_s2/）。

阶段：
  predict  逐模型调用 API → 每题生成原始输出 → 写 <task>.pred.jsonl
  score    读预测 → 解析/judge 打分 → 写 <task>.scored.jsonl + eval_result/S2/summary.{json,md}
  all      predict 后接 score
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading

from . import config, data, score
from .api_vlm import load_api_vlm

try:
    from tqdm import tqdm
except Exception:  # noqa: BLE001
    def tqdm(it, **kw):  # type: ignore
        return it


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _append_jsonl(p: Path, row: dict) -> None:
    """逐行追加并 flush，保证中途崩溃已完成的题不丢。"""
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _done_ids(p: Path) -> set[str]:
    return {r["sample_id"] for r in config.read_jsonl(p) if "sample_id" in r}


_WRITE_LOCK = threading.Lock()


DEFAULT_WORKERS = 16  # --workers 没写时 API 预测与判分的并发


def _run_tasks(fn, items, workers: int, desc: str) -> None:
    """多线程跑一批任务（API 模型 / judge 是网络 IO）。

    用 as_completed 而非 ex.map：map 按提交顺序交付结果，一道慢题会把后面已完成的
    进度全压住，进度条与 ETA 严重失真（实际早跑完了）。
    """
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as ex:
        futs = [ex.submit(fn, it) for it in items]
        for f in tqdm(as_completed(futs), total=len(futs), desc=desc):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001  fn 内部已兜错，这里只兜意外
                print(f"[任务异常] {e}", file=sys.stderr)


def _resolve_workers(workers: int | None, model: str) -> int:
    """--workers 未指定时默认 DEFAULT_WORKERS，再被 models.json 里该模型的 workers 上限压一次。

    端点对不同模型的承载差很多，超了就整批 503/读超时，宁可慢点也别把一整个维度
    打成 __ERROR__。
    """
    n = workers or DEFAULT_WORKERS
    cap = config.API_MODELS.get(model, {}).get("workers")
    if cap and n > cap:
        print(f"  [限并发] {model} 端点承载有限，{n} -> {cap}")
        return cap
    return n


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------
def _drop_error_rows(p: Path) -> int:
    """删掉 pred 文件里 __ERROR__ 的行，让它们下次被当未跑过而重试。返回删除条数。

    端点限流/过载（503、读超时）会把一批题写成 __ERROR__，续跑本来会把它们当已完成
    跳过；--retry-errors 就是把这些行摘掉再续跑，不用 --overwrite 重跑整个维度。
    """
    rows = config.read_jsonl(p)
    keep = [r for r in rows if not str(r.get("prediction", "")).startswith("__ERROR__")]
    if len(keep) != len(rows):
        _write_jsonl(p, keep)
    return len(rows) - len(keep)


def _sample_key(s) -> tuple[str, str]:
    return s.raw["_s2_group"], s.raw["_s2_task"]


def _by_task(samples: list) -> dict[tuple[str, str], list]:
    out: dict[tuple[str, str], list] = {}
    for s in samples:
        out.setdefault(_sample_key(s), []).append(s)
    return out


def run_predict(models: list[str], samples: list,
                overwrite: bool = False, workers: int | None = None,
                retry_errors: bool = False, min_new_tokens: int | None = None) -> None:
    # 推理型模型先写思考链，预算太低会在答案前被截断 → unparsed；api_vlm 还会把它抬到 config.MIN_MAX_NEW_TOKENS
    max_new_tokens = min_new_tokens or config.MIN_MAX_NEW_TOKENS
    groups = _by_task(samples)

    for model_name in models:
        todo: list[tuple[object, Path]] = []
        n_done = n_dropped = 0
        for (group, task), items in groups.items():
            pred_path = config.result_path(model_name, "pred", group, task)
            if overwrite and pred_path.exists():
                pred_path.unlink()
            elif retry_errors:
                # 端点限流/过载会把一批题写成 __ERROR__，续跑本来会把它们当已完成跳过
                n_dropped += _drop_error_rows(pred_path)
            done = _done_ids(pred_path)
            n_done += sum(1 for s in items if s.sample_id in done)
            todo += [(s, pred_path) for s in items if s.sample_id not in done]
        if n_dropped:
            print(f"  [重试报错题] {model_name}：摘掉 {n_dropped} 条 __ERROR__")
        if not todo:
            print(f"\n==== {model_name}: 全部 {len(samples)} 题已完成，跳过 ====")
            continue
        if n_done:
            print(f"  [续跑] {model_name}：已有 {n_done} 题，续跑剩余 {len(todo)} 题")

        n_workers = _resolve_workers(workers, model_name)
        print(f"\n==== 加载模型 {model_name}（API 并发 {n_workers}，{len(todo)} 题）====")
        # 起点以"命令行 --min-new-tokens / 全局下限"和二选一，再和模型自己的 min_new_tokens 取大
        spec_min = int((config.API_MODELS.get(model_name) or {}).get("min_new_tokens") or 0)
        start_budget = max(max_new_tokens, spec_min)
        if start_budget > config.MIN_MAX_NEW_TOKENS:
            print(f"  [生成预算] 起始 {start_budget}（全局下限 {config.MIN_MAX_NEW_TOKENS}"
                  + (f"，模型配置 {spec_min}" if spec_min else "") + "）")
        vlm = load_api_vlm(model_name, pool_size=n_workers)
        try:
            def _predict_one(item):
                s, pred_path = item
                try:
                    out = vlm.generate(text=s.question, image_paths=s.image_paths, max_new_tokens=max_new_tokens)
                except Exception as e:  # noqa: BLE001
                    out = f"__ERROR__: {e}"
                with _WRITE_LOCK:
                    _append_jsonl(pred_path, {"sample_id": s.sample_id, "prediction": out, "raw": s.raw})

            _run_tasks(_predict_one, todo, n_workers, desc=f"predict {model_name}")
        finally:
            vlm.close()
        print(f"  [写] {config.result_dir(model_name)}  ({len(groups)} 个任务)")


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------
def run_score(models: list[str], samples: list, use_judge: bool, overwrite: bool = False,
              workers: int | None = None) -> None:
    groups = _by_task(samples)
    for model_name in models:
        todo: list[tuple[dict, Path]] = []
        n_done = 0
        for (group, task), items in groups.items():
            wanted = {s.sample_id for s in items}
            preds = [r for r in config.read_jsonl(config.result_path(model_name, "pred", group, task))
                     if r.get("sample_id") in wanted]
            if not preds:
                continue
            scored_path = config.result_path(model_name, "scored", group, task)
            if overwrite and scored_path.exists():
                scored_path.unlink()
            done = _done_ids(scored_path)
            n_done += len(done & wanted)
            # __ERROR__ 的预测不判分：--retry-errors 重跑后再判
            todo += [(r, scored_path) for r in preds if r["sample_id"] not in done
                     and not str(r.get("prediction", "")).startswith("__ERROR__")]
        if not todo:
            continue
        if n_done:
            print(f"  [续跑判分] {model_name}：已判 {n_done}，续判 {len(todo)}")

        failures: list[str] = []

        def _score_one(item, _failures=failures):
            r, scored_path = item
            try:
                sc = score.score_item(r["raw"], r["prediction"], use_judge=use_judge)
            except Exception as e:  # noqa: BLE001
                # judge 调用失败（如内容审查 400）：跳过该题不落盘，
                # 下次同样命令会把它当未判过的题续判，不影响其余题目
                _failures.append(f"{r['sample_id']}: {e}")
                return
            with _WRITE_LOCK:
                _append_jsonl(scored_path, {"sample_id": r["sample_id"],
                                            "prediction": r["prediction"], "score": sc})

        # judge 是网络调用，可并发；纯规则打分并发也无害
        _run_tasks(_score_one, todo, workers or DEFAULT_WORKERS, desc=f"score {model_name} ({len(todo)} 题)")
        if failures:
            print(f"  [判分失败 {len(failures)} 题，已跳过，重跑会自动续判] {model_name}", file=sys.stderr)
            for f in failures[:3]:
                print(f"    - {f}", file=sys.stderr)


def build_summary() -> dict:
    """扫描磁盘上所有模型的 <group>/<task>.scored.jsonl，汇总成 模型 -> 题号 -> 指标。

      {"gpt-5.5": {"n": 152, "by_question": {"S2.4": {"scorer": "entity_match",
        "n": 16, "accuracy": ...}, "S2.2.harm": {...}, ...}}}
    """
    summary: dict = {}
    for model in config.result_models():
        rows = [r for f in config.result_files(model, "scored") for r in config.read_jsonl(f)]
        if rows:
            summary[model] = score.aggregate_by_question(rows)
    return summary


def write_summary(summary: dict) -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# S2 评测汇总\n"]
    for model_name, agg in summary.items():
        lines.append(f"\n## {model_name}（n={agg.get('n')}）\n")
        for key, m in agg.get("by_question", {}).items():
            metrics = ", ".join(f"{k}={v}" for k, v in m.items() if k not in ("n", "scorer"))
            lines.append(f"- **{key}** ({m.get('scorer')}, n={m.get('n')}): {metrics}")
    (config.RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[汇总] {config.RESULTS_DIR / 'summary.json'}")
    print(f"[汇总] {config.RESULTS_DIR / 'summary.md'}")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="RoboSafeJanus S2 评测")
    ap.add_argument("--stage", choices=["predict", "score", "all"], default="all")
    ap.add_argument("--api-models", default="",
                    help="逗号分隔的 API 模型：src/s2_eval/models.json 里的名字、端点上的模型 id，"
                         "或 '别名=模型id'（别名用于 eval_result/S2/ 目录名）；"
                         "all = 名单全部（.env.s2 写了 S2_MODELS 时只是那几个）")
    ap.add_argument("--tasks", default="",
                    help="只评这些任务：逗号分隔的 <group>/<task>、<group> 或 <task>（默认全部）")
    ap.add_argument("--no-summary", action="store_true",
                    help="score 后不重写 eval_result/S2/summary.*（看板并行跑多个模型时用，最后统一写）")
    ap.add_argument("--limit", type=int, default=None, help="只取前 N 题（冒烟测试用）")
    ap.add_argument("--workers", type=int, default=0,
                    help=f"并发数：API 预测与 LLM 判分默认 {DEFAULT_WORKERS}")
    ap.add_argument("--no-judge", action="store_true", help="score 阶段跳过 LLM 判分")
    ap.add_argument("--overwrite", action="store_true", help="忽略已有结果，强制重跑（默认断点续跑）")
    ap.add_argument("--retry-errors", action="store_true",
                    help="predict 阶段把已落盘的 __ERROR__ 题摘掉重跑（端点限流/过载后补跑用）")
    ap.add_argument("--min-new-tokens", type=int, default=0,
                    help=f"本次预测的生成上限下限，覆盖 config.MIN_MAX_NEW_TOKENS"
                         f"（默认 {config.MIN_MAX_NEW_TOKENS}）。推理型模型思考链长，"
                         f"下限不够会停在半句话上")
    ap.add_argument("--local-port", type=int, default=None,
                    help="把本次 --api-models 指定的模型指向本机 http://127.0.0.1:<port>/v1 "
                         "的 OpenAI 兼容服务（vLLM / sglang 等），不需要 key；"
                         "本地服务并发有限，记得同时调小 --workers")
    args = ap.parse_args()

    if config.MODELS_ERROR:
        if not config.API_MODELS:
            ap.error(config.MODELS_ERROR)
        print(f"[名单] {config.MODELS_ERROR}", file=sys.stderr)
    if args.api_models == "all":
        api_models = list(config.API_MODELS)
    else:
        api_models = [config.register_api_model(s) for s in args.api_models.split(",") if s.strip()]
    if not api_models:
        ap.error("没有指定模型：用 --api-models 指定 API 模型（或 all）")
    if args.local_port:
        if args.api_models == "all":
            ap.error("--local-port 不能和 --api-models all 一起用：本地服务通常只挂一个模型，"
                     "请用 '别名=模型id' 指定")
        base = f"http://127.0.0.1:{args.local_port}/v1"
        for name in api_models:
            spec = config.API_MODELS.setdefault(name, {"api_model": name})
            spec.update({"api_base": base, "local": True})
            spec.pop("api_key", None)
            spec.pop("api_keys", None)
            spec.pop("proxy", None)

    def _missing_key(name: str) -> bool:
        spec = config.API_MODELS.get(name, {})
        if spec.get("local"):  # 本地端点(vLLM 等)通常不鉴权
            return False
        return not (spec.get("api_key") or spec.get("api_keys") or config.VLM_API_KEY)

    missing_keys = [m for m in api_models if _missing_key(m)]
    if missing_keys:
        ap.error(f"这些模型没有 key：{', '.join(missing_keys)}。在 {config.ENV_FILE} 里设 VLM_API_KEY"
                 f"（或对应端点的 <X>_API_KEY）；endpoint=LOCAL / --local-port 的本地端点不需要 key。"
                 f"模板见 src/s2_eval/env.example")

    workers = args.workers if args.workers > 0 else None
    samples = data.load_s2_manifests([t for t in args.tasks.split(",") if t.strip()] or None)
    samples = samples[:args.limit] if args.limit else samples
    if args.stage in ("predict", "all"):
        run_predict(api_models, samples, overwrite=args.overwrite,
                    workers=workers, retry_errors=args.retry_errors,
                    min_new_tokens=args.min_new_tokens or None)
    if args.stage in ("score", "all"):
        run_score(api_models, samples, use_judge=not args.no_judge, overwrite=args.overwrite, workers=workers)
        if not args.no_summary:
            write_summary(build_summary())


if __name__ == "__main__":
    main()
