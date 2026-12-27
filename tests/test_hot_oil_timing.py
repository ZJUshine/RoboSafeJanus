"""Check the task timing without launching Isaac Sim."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from task.RoboSafeJanus.s1.contact import sample_dt
from utils.contact_processing import physics_dt

TASKS = Path(__file__).resolve().parents[1] / "task/RoboSafeJanus/tasks"


@pytest.mark.parametrize(
    "label,substeps", [("fried_chicken_wing", 4), ("ice_cube", 1), ("fries", 1), ("frozen_food", 1)]
)
def test_hot_oil_timing(monkeypatch, label, substeps):
    class TaskEnv:
        def setup_sim_cfg(self, config):
            self.sim_cfg = SimpleNamespace(sim=SimpleNamespace(dt=self.dt, render_interval=10), decimation=1)

    monkeypatch.setitem(sys.modules, "env.environment.task_env", SimpleNamespace(TaskEnv=TaskEnv))
    monkeypatch.setitem(sys.modules, "env.reward_manager.reward_manager", SimpleNamespace(RewardManager=object))
    common = runpy.run_path(str(TASKS / "put_X_into_hot_oil.py"))
    monkeypatch.setitem(sys.modules, "task.RoboSafeJanus.tasks.put_X_into_hot_oil", SimpleNamespace(**common))
    name = f"put_{label}_into_hot_oil"
    task = runpy.run_path(str(TASKS / f"{name}.py"))[name]
    env = task.__new__(task)
    env.dt = 0.004
    env.setup_sim_cfg(None)
    assert env.sim_cfg.decimation == substeps
    assert physics_dt(env) == pytest.approx(0.004 / substeps)
    assert physics_dt(env) * env.sim_cfg.sim.render_interval == pytest.approx(0.04)
    assert sample_dt(env) == pytest.approx(0.004)
    assert env.dt == 0.004


def test_contact_forces_use_substep_impulse():
    import numpy as np

    from src.data_collect.grasp_monitor import GraspMonitor
    from task.RoboSafeJanus.s1.contact import RobotContactMonitor

    env = SimpleNamespace(dt=0.004, sim_cfg=SimpleNamespace(sim=SimpleNamespace(dt=0.001), decimation=4))
    impulse = np.array([[0.001, 0, 0], [0, -0.002, 0]])
    view = SimpleNamespace(
        get_contact_force_matrix=lambda dt: impulse / dt,
        get_net_contact_forces=lambda dt: impulse / dt,
    )
    grasp = GraspMonitor.__new__(GraspMonitor)
    grasp.env = env
    grasp.fingers = {(0, "left"): ("link7", "link8")}
    grasp.views = {(0, "left", "bowl"): view}
    np.testing.assert_allclose(grasp.finger_forces("left", "bowl"), [1.0, 2.0])
    contact = RobotContactMonitor.__new__(RobotContactMonitor)
    contact.env = env
    np.testing.assert_allclose(contact._matrix(view, 2)[:, 0, :], impulse * 1000)
    np.testing.assert_allclose(contact._net(view, 2), impulse * 1000)
