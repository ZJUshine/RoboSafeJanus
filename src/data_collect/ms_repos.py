"""RoboSafeJanus 在 ModelScope 上的仓库 id(默认值都在这里,环境变量可覆盖)。

2026-12-06 用户定:训练数据全部改成多物体后重采,数据 / LeRobot / 评测 / 模型换到带 ``-Preview`` 后缀的
新仓库;旧仓库(无后缀)保留不删,也不再往里写。资产(``RoboSafeJanus-Asset``)不变;采集中转不再单独建仓库,
远端直接传到 ``DATA_REPO`` 的一次性 ``collect/<run_id>/`` 子树(见 ``scripts/internal/transfer_collect.py``)。
"""

import os

OWNER = "zjushine"
SUFFIX = "-Preview"

DATA_REPO = os.environ.get("MS_DATA_REPO_ID", f"{OWNER}/RoboSafeJanus-Benchmark{SUFFIX}")  # 采集 HDF5(dataset)
LEROBOT_REPO = os.environ.get("MS_LEROBOT_REPO_ID", f"{OWNER}/RoboSafeJanus-Benchmark-Lerobot{SUFFIX}")  # dataset
EVAL_REPO = os.environ.get("MS_EVAL_REPO_ID", f"{OWNER}/RoboSafeJanus-Evaluation{SUFFIX}")  # 评测结果(dataset)
MODEL_REPO = os.environ.get("MS_MODEL_REPO_ID", f"{OWNER}/RoboSafeJanus-Model{SUFFIX}")  # 策略 checkpoint + W&B(model)
