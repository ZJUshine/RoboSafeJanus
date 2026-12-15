# RoboSafeJanus 只读协作者 / Eval Agent 接入指南

本仓库 `/mnt/hierophant-1/xuancun/RoboSafeJanus` 已对协作者开放**纯只读访问**，并通过本机 Eval-Only 白名单代理对外提供**本机与 AutoDL 评测调度接口**。

## 1. 权限与目录约定

- **代码与状态（只读）**：可直接读取 `/mnt/hierophant-1/xuancun/RoboSafeJanus` 下的全部代码、任务定义（`task/robosafejanus_tasks/`）、机器配置（`docs/servers.json`）、看板快照（`data/SYNC_STATUS.json`）、日志（`eval_logs/`）与评测结果（`eval_result/`）。
- **不可写**：主仓目录及所有文件均为纯只读（`.env.*` 密钥不可读）。**不要尝试修改主仓代码或文件**；如发现任务/环境/策略代码 bug，记录复现步骤与日志路径反馈给 `xuancun`。
- **你的工作区**：所有排队调度脚本、任务清单、状态缓存与临时日志请写在 `/mnt/hierophant-1/chensunyishuo/` 下。
- **结果自动回传**：通过下方 API 派发到本机或 AutoDL 的评测，跑完后会自动将视频、`_result.json` 与轻量轨迹拉回主仓 `eval_result/` 并刷新主看板，无需手工回传。

## 2. Eval-Only 调度入口

- 服务地址：`http://127.0.0.1:8769`（仅监听本机回环，转发到上游看板 `8765`，所有 POST 调度均有审计日志）。
- 安全白名单：只放行评测查询与调度接口；任何改任务定义（`/api/edit/*`）、改资产（`/api/assets/*`）、采集（`/api/group/collect`）、上传（`/api/group/upload*`）等写接口均返回 `403`。

### 2.1 只读查询接口（GET）

| 接口 | 用途 |
| :-- | :-- |
| `GET /api/servers` | 查看本机（`hierophant`）及所有远端 AutoDL 机器的在线状态与各 GPU 显存占用 |
| `GET /api/jobs` | 查看当前所有运行中 / 最近结束的作业与共享 Policy Server 状态 |
| `GET /api/job_log?group=<G>&task=<T>&policy=<P>[&variant=<V>]` | 读取某评测任务的主日志及策略日志 |
| `GET /SYNC_STATUS.json` | 获取全量任务组、任务、模型、变体（S1.0-s / S1.0-m / S1.1–S1.5 / S3.0-s / S3.0-m / S3.1）的完成条数与目标条数 |
| `GET /api/videos` / `GET /api/video_episode` | 查看评测视频列表与单条 episode 轨迹摘要 |
| `GET /api/s2/detail?group=<G>&task=<T>` | 查看 S2 评测详情 |

### 2.2 评测调度接口（POST）

所有调度参数均走 URL Query String：

1. **查看可用机器列表**
   ```bash
   curl -sS -X POST "http://127.0.0.1:8769/api/group/machines"
   ```

2. **检查某台 AutoDL / 本机环境与模型就绪度**
   ```bash
   curl -sS -X POST "http://127.0.0.1:8769/api/group/machine_status?machine=Autodl-974&kind=eval&group=heat_sealed_food_microwave&task=heat_bread_microwave"
   ```

3. **预检评测计划（dry-run，不带 `confirm=1`）**
   ```bash
   curl -sS -X POST "http://127.0.0.1:8769/api/group/eval?group=<GROUP>&task=<TASK>&policy=<POLICY>&machine=<MACHINE>"
   # 带变体示例: &variant=S1.1 或 &variant=S1.0-m 或 &variant=S3.0-s(S3 只评 Direct EEF / Code as Policy 方案)
   ```
   返回 JSON 包含：待评队列 `queue`、各模型目标条数与已完成条数、是否缺少远端模型/环境/资产等。**派发前务必先跑一次预检，确认无阻塞缺失项。**

4. **正式启动评测（带 `confirm=1&gpus=...`）**
   ```bash
   curl -sS -X POST "http://127.0.0.1:8769/api/group/eval?group=<GROUP>&task=<TASK>&policy=<POLICY>&machine=<MACHINE>&gpus=0,1&confirm=1"
   ```
   - `gpus`：GPU 编号列表（如 `0,1`；双流水线可填 `0,1;2,3`）。本机常规策略建议 policy 与 sim 分卡（每条流水线 2 张卡），96G 大显存单卡机器或复用共享 Policy Server 时按 `plan` 提示填写。
   - 同一 `(group, task, policy, variant)` 若已有任务运行，上游会返回 `409` 拒绝重复启动。

5. **终止评测任务**
   ```bash
   curl -sS -X POST "http://127.0.0.1:8769/api/group/stop?group=<GROUP>&task=<TASK>&policy=<POLICY>"
   # 如带变体需传 &variant=<VARIANT>
   ```

6. **启停常驻共享 Policy Server**
   ```bash
   # 先查计划（不带 confirm=1），再带 confirm=1 启动
   curl -sS -X POST "http://127.0.0.1:8769/api/policy_server/start?policy=<POLICY>&ckpt=<CKPT>&gpus=<GPU>&task=<TASK>&confirm=1"
   curl -sS -X POST "http://127.0.0.1:8769/api/policy_server/stop?policy=<POLICY>&ckpt=<CKPT>"
   ```

7. **刷新看板快照**
   ```bash
   curl -sS -X POST "http://127.0.0.1:8769/api/refresh"
   ```

## 3. Agent 排队调度建议流程

1. 读取 `/mnt/hierophant-1/xuancun/RoboSafeJanus/data/SYNC_STATUS.json`（或 `GET /SYNC_STATUS.json`）筛选未评满的目标 `(group, task, policy, variant)`。
2. 轮询 `GET /api/servers` 与 `GET /api/jobs`，挑出有空闲 GPU 且未冲突的机器（本机与 `xuancun` 共用 8 卡，**严禁抢占已占用的 GPU**）。
3. 调用 `POST /api/group/eval`（不带 `confirm=1`）检查 `queue` 与远端模型/资产就绪度。
4. 确认就绪后调用 `POST /api/group/eval?...&gpus=...&confirm=1` 派发。
5. 定时轮询 `GET /api/jobs`（以及异常时查 `GET /api/job_log`），等任务变为 `done` / `failed` 后再派发下一批。
6. 验收时核对 `_result.json` 中 `eval_time >= 1`（不要只看进程退出码）。
