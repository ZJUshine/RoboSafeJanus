from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_collect.common import build_env_cfg, make_layout_getter, make_multi_layout_getter  # noqa: E402
from src.data_collect.layout_generator import footprint_radius, place_random, yaml_footprints  # noqa: E402
from utils.cluttered_generator import UnStableError  # noqa: E402


def test_yaml_footprints_parses_scalar_and_box_with_margin():
    cfg = {
        "Articulation": [
            {
                "common": {"footprint": [0.508, 0.367], "margin": -0.05},
                "select_mode": {"label": ["microwave"]},
            },
            {
                "common": {"footprint": 0.20, "margin": 0.0},
                "select_mode": {"label": ["refrigerator"]},
            },
            {
                "common": {"xlim": [-0.2, -0.04]},
                "select_mode": {"label": ["toaster"]},
            },
        ]
    }
    fps = yaml_footprints(cfg)
    assert np.isclose(fps["microwave"], np.hypot(0.508, 0.367) / 2.0 - 0.05)
    assert np.isclose(fps["refrigerator"], 0.20)
    assert "toaster" not in fps


def test_place_random_avoids_desktop_articulation():
    toaster_rec = {
        "category": "toaster",
        "category_idx": 0,
        "label": "toaster",
        "relative_plane": "Table",
        "default_pos": [-0.08, -0.05, 0.845],
        "scale": [1.0, 1.0, 1.0],
    }
    shelf_rec = {
        "category": "bread_shelf",
        "category_idx": 0,
        "label": "bread_shelf_bread",
        "relative_plane": "Table",
        "default_pos": [0.0, 0.0, 0.8051],
        "scale": [1.0, 1.0, 1.0],
    }
    layout = {"Articulation": {"toaster": [toaster_rec]}, "Geometry": {}, "Rigid": {}}
    rng = np.random.default_rng(0)

    # Tight area completely overlapping toaster must be rejected.
    assert not place_random(
        layout,
        [("bread_shelf_bread", "Geometry", dict(shelf_rec))],
        area=[[0.0, 0.05, -0.06, -0.01]],
        clearance=0.02,
        rng=rng,
    )
    assert not layout["Geometry"]

    # Wider area must place shelf clear of toaster's footprint + shelf's footprint + clearance.
    ok = place_random(
        layout,
        [("bread_shelf_bread", "Geometry", dict(shelf_rec))],
        area=[[0.0, 0.28, -0.22, 0.0]],
        clearance=0.02,
        rng=rng,
    )
    assert ok
    placed_shelf = layout["Geometry"]["bread_shelf"][0]
    dist = np.hypot(
        placed_shelf["default_pos"][0] - toaster_rec["default_pos"][0],
        placed_shelf["default_pos"][1] - toaster_rec["default_pos"][1],
    )
    min_req = footprint_radius("Articulation", toaster_rec) + footprint_radius("Geometry", shelf_rec) + 0.02
    assert dist >= min_req - 1e-9


def test_make_multi_layout_getter_toaster_no_overlap_and_microwave_ok():
    # 1. put_phone_toaster: previously overlapping seeds (100006, 100007, 100009, 101006)
    # must either place cleanly away from toaster or raise UnStableError.
    env_cfg, collect_cfg = build_env_cfg("put_phone_toaster", "arx_x5")
    base_get = make_layout_getter(env_cfg, collect_cfg, "put_phone_toaster")
    multi_get, _ = make_multi_layout_getter(base_get, env_cfg, "put_phone_toaster", "arx_x5")

    ok_count = 0
    for seed in list(range(100000, 100040)) + [101006]:
        try:
            lay = multi_get(seed, n=1)
        except UnStableError:
            continue
        ok_count += 1
        t = lay["Articulation"]["toaster"][0]
        tr = footprint_radius("Articulation", t)
        for shelf in lay["Geometry"]["bread_shelf"]:
            sr = footprint_radius("Geometry", shelf)
            dist = np.hypot(
                shelf["default_pos"][0] - t["default_pos"][0],
                shelf["default_pos"][1] - t["default_pos"][1],
            )
            assert dist >= tr + sr, f"seed={seed} {shelf['label']} overlaps toaster (dist={dist:.3f})"
    assert ok_count >= 20

    # 2. heat_bread_microwave: oversized open-door bbox must use YAML footprint (0.263 m), not 0.63 m.
    mw_cfg, mw_ccfg = build_env_cfg("heat_bread_microwave", "arx_x5")
    mw_base = make_layout_getter(mw_cfg, mw_ccfg, "heat_bread_microwave")
    mw_multi, _ = make_multi_layout_getter(mw_base, mw_cfg, "heat_bread_microwave", "arx_x5")
    for seed in range(100000, 100020):
        lay = mw_multi(seed, n=2)
        assert sum(len(v) for v in lay["Rigid"].values()) == 3
