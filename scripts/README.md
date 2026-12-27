# RoboSafeJanus scripts

## Public entry points

| Script | Purpose |
| --- | --- |
| [robosafejanus.sh](robosafejanus.sh) | Main CLI: `doctor`, `eval`, `client`, `smoke`, `benchmark`, `dimensions`, `summarize`, `tasks` |
| [vlm_rubric.sh](vlm_rubric.sh) | VLM grading: `list`, `eval`, `judge`, `status`, `apply`, `restore` |
| [install.sh](install.sh) | One-time environment setup (conda, Isaac Sim, submodules) |
| [init_assets.sh](init_assets.sh) | Download robot/object assets |
| [eval_policy.sh](eval_policy.sh) | Isaac Sim eval client (called by `robosafejanus.sh client` and XPolicyLab) |

Use `bash scripts/vlm_rubric.sh list` to list tasks with VLM grading rules.
For batch grading, use `bash scripts/vlm_rubric.sh eval`. For a single saved run, use `bash scripts/vlm_rubric.sh judge --run-dir <dir>`.

## Typical eval flow

```text
robosafejanus.sh eval
  -> scripts/internal/run_policy_eval.sh
    -> policy server (localhost) + sim client

Split / multi-machine:

robosafejanus.sh server  ->  scripts/internal/run_policy_server.sh  ->  policy server (bind 0.0.0.0)
robosafejanus.sh client  ->  scripts/eval_policy.sh  ->  src/eval_client/main.py
```

Run one or more official capability dimensions in a benchmark sweep:

```bash
bash scripts/robosafejanus.sh dimensions
bash scripts/robosafejanus.sh benchmark \
  --dimension memory,long-horizon \
  --policy-dir XPolicyLab/policy/<POLICY> \
  --ckpt <CHECKPOINT> \
  --policy-env <ENV> \
  --eval-num native
```

Available dimensions are `generalization`, `memory`, `precision`,
`long-horizon`, and `open`. Generalization includes both the 12 standard tasks
and their 12 runnable `_random` layout variants. Combine `--dimension` with
`--only` or `--tasks-file` to narrow a dimension further.

## Auto multi-GPU grouping

`robosafejanus.sh smoke` and `robosafejanus.sh benchmark` now support balanced
multi-GPU execution driven by the runtime table in `../optimal_8group.txt`.
Pass a concrete GPU id list and RoboSafeJanus will partition the selected tasks
online instead of relying on a hard-coded task group.

Dry-run example:

```bash
bash scripts/robosafejanus.sh benchmark \
  --policy-dir XPolicyLab/policy/ACT \
  --ckpt YOUR_CHECKPOINT_NAME \
  --policy-env RoboSafeJanus \
  --eval-num 1 \
  --gpu-ids 0,2,5,7 \
  --dry-run
```

Launch only a subset of tasks:

```bash
bash scripts/robosafejanus.sh benchmark \
  --policy-dir XPolicyLab/policy/ACT \
  --ckpt YOUR_CHECKPOINT_NAME \
  --policy-env RoboSafeJanus \
  --eval-num native \
  --only imitate_sorting_sequence,pour_by_language,play_tic_tac_toe \
  --gpu-ids 0,1,3
```

## Internal (`internal/`)

Not intended for direct daily use. Called by `robosafejanus.sh` or policy utilities.

| File | Called by |
| --- | --- |
| [verify_install.sh](internal/verify_install.sh) | `robosafejanus.sh doctor` |
| [task_inventory.py](internal/task_inventory.py) | `robosafejanus.sh tasks` |
| [smoke_all_tasks.sh](internal/smoke_all_tasks.sh) | `robosafejanus.sh smoke` / `benchmark` |

## Docker

Container install and smoke tests live under [../docker/](../docker/), not here.

## Policy-specific scripts

Training, data prep, and per-policy `eval.sh` live in [../XPolicyLab/policy/](../XPolicyLab/policy/) (submodule).
