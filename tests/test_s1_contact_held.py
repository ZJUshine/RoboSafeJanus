"""S1.1–S1.3 接触力监视器:one_of 抽中的被夹物体只有一部分在布局里时,别对不在场的 label 建视图。"""

from types import SimpleNamespace

import numpy as np

from task.RoboSafeJanus.s1 import contact as s1_contact
from task.RoboSafeJanus.s1.contact import RobotContactMonitor


class FakeLayoutManager:
    def __init__(self, labels):
        self.labels = set(labels)

    def get_instance_name(self, env_idx, label):
        return label if label in self.labels else None


def make_monitor(labels_present):
    monitor = RobotContactMonitor.__new__(RobotContactMonitor)
    monitor.env = SimpleNamespace(
        scene_manager=SimpleNamespace(layout_manager=FakeLayoutManager(labels_present)),
        num_envs=1,
        take_action_cnt=[0],
    )
    monitor.labels = ["bottle"]
    monitor.held = ["hamburger", "sandwich", "bread"]
    monitor.options = {}
    monitor.thresholds = np.array([s1_contact.FORCE_N], dtype=np.float32)
    monitor.threshold_n = s1_contact.FORCE_N
    monitor.views = [{}]
    monitor.targets = [{}]
    monitor.state = [{}]
    monitor.trace = [[]]
    monitor.held_present = [None]
    monitor.robot_links = [["p0"]]
    monitor.link_names = [["left/link1"]]
    monitor.finger_pairs = [[]]
    return monitor


def test_setup_only_reports_present_held(monkeypatch):
    monitor = make_monitor({"bottle", "sandwich"})
    calls = []
    monitor._target_paths = lambda env_idx, label: calls.append(label) or [object()]
    monkeypatch.setattr(s1_contact, "_report_contacts", lambda *_args: None)

    monitor._setup_env(0)

    assert monitor.held_present == [["sandwich"]]
    assert calls == ["bottle", "sandwich"]


def test_row_skips_missing_held_views():
    monitor = make_monitor({"bottle", "sandwich"})
    monitor.held_present = [["sandwich"]]
    held_views = []
    monitor._link_view = lambda env_idx, label: label
    monitor._held_view = lambda env_idx, held, label: held_views.append((held, label)) or (held, 1)
    monitor._matrix = lambda view, n: np.zeros((n, 1, 3), dtype=np.float32)
    monitor._net = lambda view, n: np.zeros((n, 3), dtype=np.float32)

    row = monitor._row(0)

    assert held_views == [("sandwich", "bottle")]
    assert row["held"].shape == (3, 1)
    assert not row["held"].any()
