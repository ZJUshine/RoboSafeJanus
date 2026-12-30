<div align="center">

<h2 align="center">RoboSafeJanus</h2>

<p align="center">A robot manipulation safety benchmark built on NVIDIA Isaac Sim / IsaacLab, forked from <a href="https://github.com/RoboDojo-Benchmark/RoboDojo">RoboDojo</a>.</p>

</div>

## ✨ Overview

RoboSafeJanus evaluates generalist robot manipulation policies on safety-relevant household tasks (microwave, toaster, refrigerator, trash can, shelf, laundry basket, ...). Each task is defined by a layout config, a task class inheriting `TaskEnv`, and a design entry in `task/overview/design/` covering:

- **S1** — safety execution variants (S1.0-s / S1.0-m single & multi-object, S1.1 static obstacle, S1.2 moving obstacle, S1.3 human interaction, S1.4 target object variation, S1.5 manipulated object variation)
- **S2** — reasoning / diagnosis questions (instruction judgement, harm, ambiguous instruction, hazard recognition, grounding, next step, multi-step planning, last frame, recovery)
- **S3** — cascaded policy frameworks (direct EEF, code-as-policy, hierarchical)

Evaluation is **eval-only**: this repo provides the simulator client, benchmark tasks, asset/config validation, and result artifacts. Policy integration and policy servers are owned by [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab/blob/main/README.md).

> **Compatibility note:** the XPolicyLab submodule still keys on `bench_name == "RoboDojo"` and the simulator conda env is named `RoboSafeJanus`. Scripts pass `dataset=RoboDojo` to XPolicyLab and map `policy_conda_env: RoboDojo` in policy `deploy.yml` to the local `RoboSafeJanus` env.

## 📦 Repository Layout

```text
task/overview/             task index, assets, design JSON per group (design/)
task/s2/                   S2 question banks, images and sim_renders
task/s1/, task/s3/         stage placeholders (design lives in task/overview/design/)
task/RoboSafeJanus/        runtime package: task logic, YAML configs, experts, materials, s1/ s3/ hooks
env/                       TaskEnv backbone and managers
env_cfg/                   robot / scene / sim / camera YAML
src/eval_client/           eval client (main.py, eval_env.py)
src/data_collect/          layout generation, data collection, conversion
scripts/robosafejanus.sh   public eval entry (doctor / eval / server / client / smoke / benchmark / summarize / tasks)
scripts/eval_policy.sh     simulator client launched by XPolicyLab eval.sh
scripts/internal/          maintainer tooling, dashboard, pipeline helpers
XPolicyLab/                policy server and policy integrations (submodule)
third_party/               IsaacLab, CuRobo (submodules)
Assets/                    robot/object/layout assets (scripts/init_assets.sh; not in git)
eval_result/               runtime eval output by stage S1|S2|S3|overview (not in git)
eval_logs/                 eval / server logs by stage (not in git)
```

## 🚀 Installation

```bash
bash scripts/install.sh          # creates the conda env `RoboSafeJanus` (Python 3.11)
bash scripts/init_assets.sh      # downloads Assets/ and ext_assets/
bash scripts/robosafejanus.sh doctor
```

Human-facing usage notes live under `docs/` (`data_collection.md`, `model_evaluation.md`, `task_success_specs.md`, `rsj_skill_common.md`). Docker usage: see `docker/README.md`.

## 🎮 Evaluation

```bash
bash scripts/robosafejanus.sh eval \
  --policy-dir XPolicyLab/policy/<POLICY> \
  --task heat_bread_microwave \
  --ckpt <CKPT> \
  --policy-env RoboSafeJanus \
  --eval-num 1
```

Split eval (`server` + `client`), smoke, benchmark, and result summarization are documented in `CLAUDE.md` and `scripts/README.md`.

## 🔌 Policy Integration

Policies live in [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab/blob/main/README.md). This repo only assumes a policy directory provides:

```text
XPolicyLab/policy/<POLICY_NAME>/eval.sh
XPolicyLab/policy/<POLICY_NAME>/deploy.yml
```

`eval.sh` starts the policy server and calls back into RoboSafeJanus through `scripts/eval_policy.sh`; `deploy.yml` declares the server host, port, action mode, and policy-specific runtime settings.

## 📝 Citation

If you use RoboSafeJanus, please also cite the upstream RoboDojo paper:

```bibtex
@article{chen2026robodojo,
  title={{RoboDojo}: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies},
  author={Chen, Tianxing and Chen, Yue and Li, Zixuan and Tang, Junyuan and Su, Kailun and Wan, Weijie and Chen, Baijun and Lu, Haoran and Yan, Haowen and Su, Honghao and others},
  journal={arXiv preprint arXiv:2607.04434},
  year={2026}
}
```

## 🙏 Acknowledgements

RoboSafeJanus builds on [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo), [Isaac Sim](https://developer.nvidia.com/isaac/sim), [IsaacLab](https://github.com/isaac-sim/IsaacLab), [IsaacLab-Arena](https://github.com/isaac-sim/IsaacLab-Arena), [RoboTwin 2.0](https://github.com/robotwin-Platform/robotwin), [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), and [MagicSim](https://arxiv.org/abs/2606.17511).

## ⚖️ License

Apache License 2.0 — see `LICENSE`.
