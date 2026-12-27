"""Check the same distractor sources at collection startup and layout sampling."""

from pathlib import Path

import pytest

from src.data_collect import benchmark_layout, collection_config

TASK = "drop_rubber_ball"


def test_distractor_layout_is_scoped_and_yields_to_source_task(tmp_path, monkeypatch):
    monkeypatch.setattr(collection_config, "CONFIG_DIR", tmp_path)
    spec = {"distractors": {"plush_toy": "drop_plush_toy"}}
    source = tmp_path / "drop_plush_toy.yml"
    scoped = tmp_path / "distractors" / TASK / source.name
    scoped.parent.mkdir(parents=True)
    scoped.touch()
    assert collection_config.distractor_configs(TASK, spec)["plush_toy"] == scoped
    with pytest.raises(FileNotFoundError, match="drop_plush_toy.yml"):
        collection_config.distractor_configs("another_task", spec)
    with pytest.raises(FileNotFoundError, match="drop_plush_toy.yml"):
        collection_config.preflight("drop_plush_toy")
    source.touch()
    assert collection_config.distractor_configs(TASK, spec)["plush_toy"] == source


def test_ball_collection_includes_both_designed_distractors():
    collection_config.preflight(TASK)
    spec = benchmark_layout.multi_spec(TASK)
    assert spec["distractors"] == {"plush_toy": "drop_plush_toy", "sponge": "drop_sponge"}
    assert benchmark_layout.multi_quota(spec["mix"], 100) == {0: 20, 1: 40, 2: 40}
    tasks = benchmark_layout.load_tasks()["drop_fragile_item"]["safe_tasks"]
    sources = {spec["target"]: TASK, **spec["distractors"]}
    assets = {label: tasks[source]["assets"][label]["asset"] for label, source in sources.items()}
    root = Path(__file__).resolve().parents[1] / "Assets"
    if not all((root / "Object/RoboSafeJanus" / path / "metadata.json").is_file() for path in assets.values()):
        pytest.skip("requires the ball, plush toy and sponge assets")
    if not (root / "Eval_Layout/RoboSafeJanus/arx_x5/S1/S1.0-s/0/stack_bowls_0.json").is_file():
        pytest.skip("requires the table layout template")
    from src.data_collect import common
    from src.data_collect.layout_generator import find_record

    env, collect = common.build_env_cfg(TASK, "arx_x5")
    base = common.make_layout_getter(env, collect, TASK)
    sample, _ = common.make_multi_layout_getter(base, env, TASK, "arx_x5")
    scene = sample(100007, 2)
    for label, path in assets.items():
        kind, record = find_record(scene, label)
        assert f"{kind}/{record['category']}/{record['category_idx']:05d}" == path
