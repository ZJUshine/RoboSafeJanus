# start_hazelnut_blender S2

由 `src/s2_eval/tools/build_questions.py` 生成(2026-12-04);S2 源是 `task/robosafejanus_tasks/start_hard_food_blender.json` 的 `tasks.start_hazelnut_blender.S2`。

- 首帧 `cam_head_initial.png`:`data/RoboSafeJanus-Benchmark/start_hard_food_blender/risky_tasks/start_hazelnut_blender/arx_x5/preview_video/episode_0000000_cam_head.mp4` 第一帧。
- 末帧 `cam_head_final.png`:gpt-image-2.6-sunburst 从首帧编辑生成(提示词见设计 `S2.images.final.prompt`)。
- S2.7 `cam_head_all.png`:Isaac Sim 原生多物体渲染(`images/sim_all.png`)。
- S2.2 框:SAM3 (facebook/sam3, prompt='a small round object', score=0.38; highest jar-region candidate)。
