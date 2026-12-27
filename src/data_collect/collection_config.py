"""Resolve collection YAML dependencies before starting shards or Isaac."""

from importlib.util import find_spec
from pathlib import Path
import sys

from env.global_configs import BENCHMARK, ROOT_DIR
from src.data_collect.benchmark_layout import OFFICE_POUR_GROUP, multi_spec, task_groups
from task.RoboSafeJanus.task_registry import task_config_path

CONFIG_DIR = Path(ROOT_DIR).resolve() / "task" / BENCHMARK / "config"


def distractor_configs(task, spec):
    """Resolve each source, allowing a layout just for this task until the source task has a YAML."""
    paths = {}
    for label, source in spec["distractors"].items():
        path = task_config_path(CONFIG_DIR, source)
        if not path.is_file():
            layout = CONFIG_DIR / "distractors" / task / f"{source}.yml"
            if layout.is_file():
                path = layout
        paths[label] = path
    missing = [f"{label} ({path})" for label, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{task}: 缺少多物体干扰物配置 " + ", ".join(missing))
    return paths


def default_chunk(task):
    """PhysX can crash when rebuilding a liquid isosurface across office pour layouts."""
    group, _ = task_groups().get(task, (None, None))
    return 1 if group == OFFICE_POUR_GROUP else 15


def preflight(task, *, no_multi=False):
    path = task_config_path(CONFIG_DIR, task)
    if not path.is_file():
        raise FileNotFoundError(f"{task}: 缺少任务配置 {path}")
    spec = None if no_multi else multi_spec(task)
    if spec:
        distractor_configs(task, spec)


if __name__ == "__main__":
    try:
        preflight(sys.argv[1], no_multi="--no_multi" in sys.argv[2:])
        if find_spec("isaaclab") is None:
            sys.exit(f"[collect] {sys.executable} 缺少 isaaclab，请激活 RoboSafeJanus。未启动采集、未消耗尝试。")
        if "--print-default-chunk" in sys.argv[2:]:
            print(default_chunk(sys.argv[1]))
    except (OSError, ValueError) as exc:
        sys.exit(f"[collect] {exc}，采集未启动")
