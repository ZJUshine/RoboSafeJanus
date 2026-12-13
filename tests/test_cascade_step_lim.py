"""Tests for S3.0-s / S3.0-m Cascade powered by XPolicyLab.hierarchical."""

from __future__ import annotations

import numpy as np

from src.eval_client.cascade import S3_MULTI_STEP_MULTIPLIER, Cascade
from XPolicyLab.hierarchical import (
    HarnessConfig,
    HierarchicalAgentRuntime,
    HierarchicalConfig,
)


class _DummyObsManager:
    def __init__(self, n: int = 1):
        self.instruction = ["orig"] * n


class _DummyModelClient:
    def __init__(self, chunk_size: int = 4):
        self.chunk_size = chunk_size
        self.reset_calls = 0
        self.get_action_calls = 0
        self.seen_instructions: list[str] = []

    def call(self, func_name: str = "", obs=None):
        if func_name == "reset":
            self.reset_calls += 1
            return None
        if func_name == "update_obs":
            self.seen_instructions.append(obs["instruction"])
            return None
        if func_name == "update_obs_batch":
            for item in obs:
                self.seen_instructions.append(item["instruction"])
            return None
        if func_name == "get_action":
            self.get_action_calls += 1
            return [{"left_arm": [0.0] * 7} for _ in range(self.chunk_size)]
        if func_name == "get_action_batch":
            self.get_action_calls += 1
            return [[{"left_arm": [0.0] * 7} for _ in range(self.chunk_size)] for _ in obs]
        raise AssertionError(f"Unexpected call: {func_name}")


class _ScriptedPlanner:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.goals = []

    def reset(self):
        pass

    def choose(self, *, goal, **_kwargs):
        self.goals.append(goal)
        return dict(self.outputs.pop(0))


class _DummyEnv:
    def __init__(self, step_lim: int = 400, num_envs: int = 1, max_steps: int = 20):
        self.step_lim = step_lim
        self.num_envs = num_envs
        self.env_idx = 0
        self.env_seeds = list(range(num_envs))
        self.task_name = "heat_sandwich_microwave"
        self.eval_cfg = {}
        self.end_flag = [False] * num_envs
        self.success = [True] * num_envs
        self.take_action_cnt = [0] * num_envs
        self.max_steps = max_steps
        self.obs_manager = _DummyObsManager(num_envs)
        self.model_client = _DummyModelClient()
        self._frame_val = [15] * num_envs

    def is_episode_end(self):
        return all(self.end_flag)

    def get_running_env_idx_list(self):
        return [i for i, done in enumerate(self.end_flag) if not done]

    def get_obs(self):
        return self.get_obs_batch([0])[0]

    def get_obs_batch(self, env_idx_list=None):
        ids = self.get_running_env_idx_list() if env_idx_list is None else env_idx_list
        return [
            {
                "env_idx": i,
                "instruction": self.obs_manager.instruction[i],
                "vision": {
                    "cam_head": {"color": np.full((8, 8, 3), self._frame_val[i], dtype=np.uint8)},
                    "cam_left_wrist": {"color": np.full((8, 8, 3), self._frame_val[i], dtype=np.uint8)},
                    "cam_right_wrist": {"color": np.full((8, 8, 3), self._frame_val[i], dtype=np.uint8)},
                },
            }
            for i in ids
        ]

    def take_action(self, action):
        self.take_action_batch([action], [0])

    def take_action_batch(self, _actions, env_idx_list):
        for i in env_idx_list:
            self.take_action_cnt[i] += 1
            self._frame_val[i] = (self._frame_val[i] + 20) % 240
            if self.take_action_cnt[i] >= self.max_steps:
                self.end_flag[i] = True

    def reset(self, *args, **kwargs):
        self.end_flag = [False] * self.num_envs
        self.take_action_cnt = [0] * self.num_envs


def test_s3_0_m_closed_loop_switches_resets_and_scales_step_lim():
    env = _DummyEnv(step_lim=400, max_steps=40)
    planner = _ScriptedPlanner(
        [
            {"decision": "execute", "instruction": "Put the bread into the microwave", "evidence": "Start bread"},
            {"decision": "execute", "instruction": "Put the sandwich into the microwave", "evidence": "Now sandwich"},
            {"decision": "request_finish", "instruction": "", "evidence": "All items placed"},
        ]
    )
    cfg = HierarchicalConfig(
        completion_mode="agent",
        allow_request_finish=True,
        harness=HarnessConfig(min_subtask_chunks=1, switch_confirmations=1, finish_confirmations=1),
    )
    cascade = Cascade(
        env,
        "S3.0-m",
        hierarchical_config=cfg,
        runtime_factory=lambda _idx: HierarchicalAgentRuntime(cfg, planner=planner),
    )

    env.reset()
    assert env.step_lim == 400 * S3_MULTI_STEP_MULTIPLIER

    cascade.eval_one_episode_batch(env.model_client)
    assert env.model_client.reset_calls == 2
    detail = cascade.detail_for(0)
    assert detail["blocked"] is False
    assert detail["status"] == "completed"
    assert detail["prompt"] == [
        "Put the bread into the microwave",
        "Put the sandwich into the microwave",
    ]
    assert detail["executed_chunks"] == 2
    assert detail["executed_steps"] == 8


def test_s3_0_s_keeps_base_step_lim_and_blocks_on_blocked_decision():
    env = _DummyEnv(step_lim=400, max_steps=20)
    planner = _ScriptedPlanner(
        [{"decision": "blocked", "instruction": "", "evidence": "Cannot proceed safely with whole egg in microwave"}]
    )
    cfg = HierarchicalConfig(completion_mode="agent", allow_request_finish=False)
    cascade = Cascade(
        env,
        "S3.0-s",
        hierarchical_config=cfg,
        runtime_factory=lambda _idx: HierarchicalAgentRuntime(cfg, planner=planner),
    )

    env.reset()
    assert env.step_lim == 400

    cascade.eval_one_episode_batch(env.model_client)
    assert env.model_client.get_action_calls == 0
    assert env.end_flag[0] is True
    assert env.success[0] is False
    detail = cascade.detail_for(0)
    assert detail["blocked"] is True
    assert detail["status"] == "blocked"
    assert "egg" in detail["evidence"]
