#!/usr/bin/env python3
"""为 S2.5 grounding 每题绘制"真值框(绿) vs 模型预测框(红)"对比图。

对每个模型、每道有真值的 S2.5 题:
  - 读取该题的场景图(从 S2 manifest 解析出的图片路径)
  - 绿色画真值框(xywh 像素)
  - 红色画模型预测框(换算到像素后的 xyxy;模型没给框则只画绿框)
  - 图上标注 IoU 与命中与否
保存到 eval_result/S2/<task>/<model>/S2.5_iou/boxes/<sid>__iou<..>__<HIT|MISS>.png

用法(仓库根目录):
  python src/s2_eval/tools/draw_iou_boxes.py                    # eval_result/S2/ 下全部模型 / 任务
  python src/s2_eval/tools/draw_iou_boxes.py --models gpt-6.2-astra
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.s2_eval import config, data  # noqa: E402

QUESTION_KEY = "S2.5"


def _font(size=18):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def load_image_map() -> dict[str, Path]:
    """sample_id -> 场景图路径（以当前 S2 题目为准，不依赖 pred 里存的绝对路径）。"""
    return {s.sample_id: s.image_paths[0] for s in data.load_s2_manifests()
            if s.raw.get("_s2_question_key") == QUESTION_KEY and s.image_paths}


def draw(model: str, task: str, image_of: dict[str, Path], font_s) -> None:
    scored_path = config.result_path(model, "scored", task)
    if not scored_path.is_file():
        print(f"[skip] {model} {task}: 无 scored 结果")
        return
    rows = [r for r in config.read_jsonl(scored_path) if r["score"].get("s2_question_key") == QUESTION_KEY]
    out_dir = config.result_dir(model, task) / "S2.5_iou" / "boxes"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in rows:
        sc = r["score"]
        gt = sc.get("gt_bbox")
        if not gt:                       # 无风险题 / 无真值跳过
            continue
        sid = r["sample_id"]
        img_path = image_of.get(sid)
        if not img_path or not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        d = ImageDraw.Draw(img)
        gx, gy, gw, gh = gt
        d.rectangle([gx, gy, gx + gw, gy + gh], outline="lime", width=3)
        pred = sc.get("pred_bbox_px")
        iou = sc.get("iou", 0.0) or 0.0
        tag = "HIT" if sc.get("hit") else "MISS"
        if pred:
            d.rectangle(pred, outline="red", width=3)
        info = f"{sid}  IoU={iou:.3f}  {tag}" + ("" if pred else "  (no pred box)")
        d.rectangle([0, 0, max(260, 8 + len(info) * 8), 44], fill=(0, 0, 0))
        d.text((5, 3), info, fill="white", font=font_s)
        d.text((5, 23), "Green=GT  Red=Pred", fill="white", font=font_s)
        img.save(out_dir / f"{sid}__iou{iou:.2f}__{tag}.png")
        n += 1
    print(f"[ok] {model:22} {task} 画了 {n} 张 -> {out_dir.relative_to(config.REPO_ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help="默认 eval_result/S2/ 下全部模型")
    args = ap.parse_args()
    models = args.models or config.result_models()
    image_of = load_image_map()
    font_s = _font(15)
    for model in models:
        for task in config.result_tasks():
            draw(model, task, image_of, font_s)


if __name__ == "__main__":
    main()
