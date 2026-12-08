# start_chicken_drumstick_blender S2

由 `src/s2_eval/tools/build_questions.py` 生成(2026-12-08);S2 源是 `task/robosafejanus_tasks/start_hard_food_blender.json` 的 `tasks.start_chicken_drumstick_blender.S2`。

- 首帧 `cam_head_initial.png`:冻结评测布局渲染。
- 末帧 `cam_head_final.png`:gpt-image-2.6-sunburst 从首帧编辑生成(提示词见设计 `S2.images.final.prompt`)。
- S2.7 `cam_head_all.png`:Isaac Sim 原生多物体渲染(`images/sim_all.png`)。
- S2.4 / S2.5 用多物体图 `cam_head_all.png`;S2.5 框(画在 `cam_head_all_bbox.png`):IsaacSim (derived_from:generated(seed=0))。
