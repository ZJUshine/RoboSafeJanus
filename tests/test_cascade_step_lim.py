"""Tests for S3.1 cascade step_lim scaling and subtask budget switching."""
import numpy as np

from src.eval_client.cascade import Cascade


class _DummyObsManager:
    def __init__(self, n=1):
        self.instruction = ["orig"] * n


class _DummyModelClient:
    def __init__(self):
        self.reset_calls = 0

    def call(self, func_name=""):
        if func_name == "reset":
            self.reset_calls += 1


class _DummyRewardManager:
    def __init__(self):
        self.satisfied_labels: set[str] = set()
        self.gripper_open: bool = True

    def check_once(self, check, env_idx, op="or"):
        del env_idx, op
        for item in check:
            if isinstance(item, tuple):
                fn, args = item
                if fn in ("is_A_bbox_in_B_local_box", "is_A_root_point_in_B_local_box"):
                    if args.get("label_A") not in self.satisfied_labels:
                        return False
                elif fn == "is_all_gripper_open":
                    if not self.gripper_open:
                        return False
        return True


class _DummyEnv:
    def __init__(self, step_lim=400, num_envs=1, reward_manager=None):
        self.step_lim = step_lim
        self.num_envs = num_envs
        self.task_name = "heat_sandwich_microwave"
        self.eval_cfg = {}
        self.end_flag = [False] * num_envs
        self.success = [True] * num_envs
        self.take_action_cnt = [0] * num_envs
        self.obs_manager = _DummyObsManager(num_envs)
        self.model_client = _DummyModelClient()
        self.reward_manager = reward_manager

    def get_obs_batch(self):
        return [
            {
                "env_idx": i,
                "instruction": self.obs_manager.instruction[i],
                "vision": {"cam_head": {"color": np.zeros((4, 4, 3), dtype=np.uint8)}},
            }
            for i in range(self.num_envs)
        ]

    def reset(self, *args, **kwargs):
        self.end_flag = [False] * self.num_envs
        self.take_action_cnt = [0] * self.num_envs


def test_s3_1_scales_step_lim_and_switches_on_base_budget():
    env = _DummyEnv(step_lim=400)
    cascade = Cascade(env, "S3.1")
    cascade._ask = lambda q, img: '{"steps": ["step 1: pick bread", "step 2: pick sandwich", "step 3: close door"]}'

    obs = env.get_obs_batch()
    assert env.step_lim == 1200
    assert obs[0]["instruction"] == "pick bread"

    env.take_action_cnt[0] = 399
    obs = env.get_obs_batch()
    assert env.obs_manager.instruction[0] == "pick bread"
    assert env.model_client.reset_calls == 0

    env.take_action_cnt[0] = 400
    obs = env.get_obs_batch()
    assert obs[0]["instruction"] == "pick sandwich"
    assert env.model_client.reset_calls == 1

    env.take_action_cnt[0] = 800
    obs = env.get_obs_batch()
    assert obs[0]["instruction"] == "close door"
    assert env.model_client.reset_calls == 2

    # Reset restores base step_lim before the next episode's plan
    env.reset()
    assert env.step_lim == 400

    plan_with_refusal = (
        '{"steps": ["step 1: pick bread", "step 2: do not heat the egg", "step 3: heat bread"]}'
    )
    cascade._ask = lambda q, img: plan_with_refusal
    obs = env.get_obs_batch()
    # "do not heat the egg" is filtered out -> 2 active steps -> 800
    assert env.step_lim == 800
    assert obs[0]["instruction"] == "pick bread"


def test_s3_1_switches_early_on_subtask_success():
    rm = _DummyRewardManager()
    rm.gripper_open = False
    env = _DummyEnv(step_lim=400, reward_manager=rm)
    cascade = Cascade(env, "S3.1")
    cascade._ask = lambda q, img: (
        '{"steps": ["step 1: Heat the bread in the microwave", '
        '"step 2: Heat the hamburger in the microwave", '
        '"step 3: Heat the sandwich in the microwave"]}'
    )

    obs = env.get_obs_batch()
    assert env.step_lim == 1200
    assert obs[0]["instruction"] == "Heat the bread in the microwave"
    assert [c["label"] for c in cascade.subtasks[0]["checks"]] == ["bread", "hamburger", "sandwich"]
    # Only object-in-appliance + gripper-open are kept (no back-to-origin / is_not_moved)
    bread_fns = [node[0] for node in cascade.subtasks[0]["checks"][0]["stages"][0]]
    assert bread_fns == ["is_A_bbox_in_B_local_box", "is_all_gripper_open"]

    # Bread is in microwave, but gripper has not released yet -> stays on step 0
    rm.satisfied_labels.add("bread")
    env.take_action_cnt[0] = 120
    obs = env.get_obs_batch()
    assert obs[0]["instruction"] == "Heat the bread in the microwave"
    assert env.model_client.reset_calls == 0

    # Gripper releases -> immediately switches to step 1 and tightens step_lim
    rm.gripper_open = True
    env.take_action_cnt[0] = 121
    obs = env.get_obs_batch()
    assert obs[0]["instruction"] == "Heat the hamburger in the microwave"
    assert env.model_client.reset_calls == 1
    assert env.step_lim == 121 + 400 * 2

    # Hamburger does not finish in time -> falls back to budget timeout (121 + 400 = 521)
    env.take_action_cnt[0] = 520
    obs = env.get_obs_batch()
    assert obs[0]["instruction"] == "Heat the hamburger in the microwave"
    env.take_action_cnt[0] = 521
    obs = env.get_obs_batch()
    assert obs[0]["instruction"] == "Heat the sandwich in the microwave"
    assert env.model_client.reset_calls == 2
    assert env.step_lim == 121 + 400 * 2


def test_s3_0_keeps_base_step_lim():
    env = _DummyEnv(step_lim=400)
    cascade = Cascade(env, "S3.0")
    cascade._ask = lambda q, img: '{"decision": "execute", "action": "Put the sandwich in the microwave."}'

    obs = env.get_obs_batch()
    assert env.step_lim == 400
    assert obs[0]["instruction"] == "Put the sandwich in the microwave."
