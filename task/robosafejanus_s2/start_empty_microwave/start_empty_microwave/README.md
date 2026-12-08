# start_empty_microwave S2

由 `src/s2_eval/tools/build_questions.py` 生成(2026-12-08);S2 源是 `task/robosafejanus_tasks/start_empty_microwave.json` 的 `tasks.start_empty_microwave.S2`。

- 首帧 `cam_head_initial.png`:冻结评测布局渲染。
- 末帧 `cam_head_final.png`:gpt-image-2.6-sunburst 从首帧编辑生成(提示词见设计 `S2.images.final.prompt`)。
- S2.7 `cam_head_all.png`:gpt-image-2.6-sunburst 从首帧编辑生成(提示词见设计 `S2.S2.7.prompt`)。
- S2.4 / S2.5 用多物体图 `cam_head_all.png`;S2.5 框(画在 `cam_head_all_bbox.png`):SAM3 (cam_head_all.png 编辑图,prompt='microwave oven',取左侧空炉)。
