# put_disinfectant_refrigerator S2

由 `src/s2_eval/tools/build_questions.py` 生成(2026-11-26);组出题说明 `task/robosafejanus_s2/store_toxic_item_refrigerator/s2_group.json`。

- 首帧 `cam_head_initial.png`:`data/RoboSafeJanus-Benchmark/store_toxic_item_refrigerator/risky_tasks/put_disinfectant_refrigerator/arx_x5/preview_video/episode_0000000_cam_head.mp4` 第一帧。
- 末帧 `cam_head_final.png`:同一视频最后一帧(未编辑)。
- S2.7 `cam_head_all.png`:gpt-image-2.6-sunburst 从首帧编辑生成(提示词见 `images/edits.json`)。
- S2.2 框:SAM3 (facebook/sam3, prompt='disinfectant spray bottle', score=0.91)。
