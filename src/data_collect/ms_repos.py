"""RoboSafeJanus 在 ModelScope 上的仓库 id(默认值都在这里,环境变量可覆盖)。

HDF5 和 Lerobot 共用 Benchmark 仓库,资产、评测和模型各自使用独立 Preview 仓库。采集中转不再单独建仓库,
远端直接传到 ``DATA_REPO`` 的一次性 ``collect/<run_id>/`` 子树(见 ``scripts/internal/transfer_collect.py``)。
"""

import os

OWNER = "zjushine"
SUFFIX = "-Preview"

DATA_REPO = os.environ.get("MS_DATA_REPO_ID", f"{OWNER}/RoboSafeJanus-Benchmark{SUFFIX}")  # 采集 HDF5(dataset)
LEROBOT_REPO = os.environ.get("MS_LEROBOT_REPO_ID", DATA_REPO)
ASSET_NAME = f"RoboSafeJanus-Asset{SUFFIX}"
ASSET_REPO = os.environ.get("MS_ASSET_REPO_ID", f"{OWNER}/{ASSET_NAME}")
EVAL_REPO = os.environ.get("MS_EVAL_REPO_ID", f"{OWNER}/RoboSafeJanus-Evaluation{SUFFIX}")  # 评测结果(dataset)
MODEL_REPO = os.environ.get("MS_MODEL_REPO_ID", f"{OWNER}/RoboSafeJanus-Model{SUFFIX}")  # 策略 checkpoint + W&B(model)
