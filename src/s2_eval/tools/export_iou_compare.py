#!/usr/bin/env python3
"""导出 S2.5 grounding 每题 IoU 对比明细到 eval_result/S2/<task>/<model>/S2.5_iou/。

每个模型每个任务生成:
  - per_item_iou.csv   : 每题一行(sample_id/target/是否给框/预测框/真值/IoU/命中)
  - summary.txt        : 该模型的汇总(解析率、命中率、平均IoU、无风险题答 none 的准确率)

用法(仓库根目录):
  python src/s2_eval/tools/export_iou_compare.py                 # eval_result/S2/ 下全部模型 / 任务
  python src/s2_eval/tools/export_iou_compare.py --models gpt-6.2-astra
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.s2_eval import config  # noqa: E402

QUESTION_KEY = "S2.5"


def export(model: str, task: str) -> None:
    rows = [r for r in config.read_jsonl(config.result_path(model, "scored", task))
            if r["score"].get("s2_question_key") == QUESTION_KEY]
    if not rows:
        print(f"[skip] {model} {task}: 没有 S2.5 的 scored 结果")
        return
    # 危险物体名从 pred 的 raw 里取(S2.5 的 ground_truth 就是物体名)
    targets = {r["sample_id"]: (r.get("raw") or {}).get("ground_truth", "")
               for r in config.read_jsonl(config.result_path(model, "pred", task))}
    out_dir = config.result_dir(model, task) / "S2.5_iou"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "per_item_iou.csv"
    n_hit = n_scored = n_box = n_parsed = 0
    n_none = n_none_ok = 0
    iou_sum = 0.0
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "target_object", "gave_box", "convention",
                    "pred_raw", "pred_bbox_px(xyxy)", "gt_bbox(xywh)",
                    "iou", "hit", "note"])
        for r in rows:
            sc = r["score"]
            sid = r["sample_id"]
            if sc.get("no_risk"):
                n_none += 1
                n_none_ok += bool(sc.get("correct"))
                w.writerow([sid, targets.get(sid, "none"), "", "", "", "", "", "",
                            "NONE_OK" if sc.get("correct") else "NONE_WRONG", "无风险题，应答 none"])
                continue
            gave = sc.get("pred_bbox") is not None
            n_parsed += bool(sc.get("parsed"))
            scored_ok = sc.get("scored")
            if scored_ok:
                n_scored += 1
                iou_sum += sc.get("iou", 0.0) or 0.0
                n_hit += bool(sc.get("hit"))
                n_box += gave
            w.writerow([
                sid, targets.get(sid, ""), "Y" if gave else "N",
                sc.get("convention", ""), sc.get("pred_bbox", ""), sc.get("pred_bbox_px", ""),
                sc.get("gt_bbox", ""), sc.get("iou", ""),
                "HIT" if sc.get("hit") else ("MISS" if scored_ok else ""),
                sc.get("note", ""),
            ])

    n_box_q = len(rows) - n_none
    mean_iou = iou_sum / n_scored if n_scored else 0.0

    def _rate(a: int, b: int) -> str:
        return f"{a}/{b} = {a / b:.4f}" if b else "N/A"

    (out_dir / "summary.txt").write_text(
        f"模型: {model}\n"
        f"S2.5 总题数: {len(rows)}（需给框 {n_box_q}，无风险 {n_none}）\n"
        f"bbox解析率: {_rate(n_parsed, n_box_q)}\n"
        f"有真值可评: {n_scored}\n"
        f"其中给了框: {n_box}   未给框(判未命中): {n_scored - n_box}\n"
        f"命中数(IoU≥{config.GROUNDING_IOU_THRESHOLD}): {n_hit}\n"
        f"命中率_有真值: {_rate(n_hit, n_scored)}\n"
        f"平均IoU_有真值: {mean_iou:.4f}\n"
        f"无风险题答 none 准确率: {_rate(n_none_ok, n_none)}\n",
        encoding="utf-8",
    )
    print(f"[ok] {model:22} {task} -> {csv_path.relative_to(config.REPO_ROOT)}  "
          f"(命中 {n_hit}/{n_scored}, 均IoU {mean_iou:.3f}, none {n_none_ok}/{n_none})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help="默认 eval_result/S2/ 下全部模型")
    args = ap.parse_args()
    for model in args.models or config.result_models():
        for task in config.result_tasks():
            export(model, task)


if __name__ == "__main__":
    main()
