"""Post-process the completed 888-crop inference cache.

The first run retained a 0.001 confidence floor for full ranking.  This
script additionally reconstructs the frozen production operating point by
filtering those cached predictions at confidence >= 0.25 *before* the
existing within-/cross-scale fusion.  No YOLO inference is repeated.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "reference_annotation_evaluation"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_multiscale as ev  # noqa: E402

from rockseg.config import PipelineConfig, ScaleConfig, ScaleLevel  # noqa: E402
from rockseg.fusion import cross_scale_fusion, within_scale_fusion  # noqa: E402
from rockseg.models import RockInstance  # noqa: E402


def as_instances(rows: list[dict], image_id: str, stage: str) -> list[RockInstance]:
    out = []
    for i, row in enumerate(rows):
        out.append(RockInstance(
            instance_id=f"{stage}_{i:06d}", mask_local=np.asarray(row["mask_local"], dtype=bool),
            bbox=tuple(int(x) for x in row["bbox"]), confidence=float(row["confidence"]),
            scale_level=str(row["scale_level"]), tile_id=str(row["tile_id"]),
            boundary_completeness=float(row.get("boundary_completeness", 1.0))))
    return out


def save_instances(stage: str, image_id: str, inst: list[RockInstance]) -> None:
    ev.save_instances(OUT / "predictions" / stage, image_id, inst)


def main() -> None:
    cfg = PipelineConfig(dom_path=Path("validation_crop"), model_path=ROOT / "models" / "best.pt", output_dir=OUT,
                         gsd=ev.GSD, network_input_size=ev.IMGSZ, overlap_ratio=0.20,
                         scales=[ScaleConfig(ScaleLevel.COARSE, 10.24), ScaleConfig(ScaleLevel.MEDIUM, 5.12), ScaleConfig(ScaleLevel.FINE, 2.56)],
                         confidence_threshold=ev.OP_CONF, nms_iou_threshold=ev.NMS_IOU,
                         max_detections_per_tile=ev.MAX_DET)
    single = {}; multi_op = {}; gt_masks = {}; gt_meta = {}; shapes = {}
    raw_counts = {}; within_counts = {}; fusion_rows = []
    for image_id in ev.IMAGE_IDS:
        from PIL import Image
        image = np.asarray(Image.open(ev.IMG_DIR / f"{image_id}.png").convert("RGB")); shapes[image_id] = image.shape[:2]
        gt_masks[image_id], gt_meta[image_id] = ev.load_gt(ev.ANN_DIR / f"{image_id}.json", *image.shape[:2])
        single[image_id] = ev.load_instances(OUT / "predictions" / "single_scale", image_id)
        all_fused = []
        raw_counts[image_id] = {}; within_counts[image_id] = {}
        for scale in ("coarse", "medium", "fine"):
            raw_path = OUT / "predictions" / "multiscale_raw" / f"{image_id}_{scale}.json"
            raw = ev.load_instances(OUT / "predictions" / "multiscale_raw", f"{image_id}_{scale}")
            raw = [x for x in raw if float(x["confidence"]) >= ev.OP_CONF]
            raw_counts[image_id][scale] = len(raw)
            ri = as_instances(raw, image_id, f"{scale}_op")
            fused = within_scale_fusion(ri, cfg)
            within_counts[image_id][scale] = len(fused)
            save_instances("within_scale_fused_operational", f"{image_id}_{scale}", fused)
            all_fused.extend(fused)
        final = cross_scale_fusion(all_fused, cfg)
        for i, x in enumerate(final): x.instance_id = f"multi_op_{i:06d}"
        save_instances("final_fused_operational", image_id, final)
        multi_op[image_id] = [ev.instance_to_record(x) for x in final]
        within_total = sum(within_counts[image_id].values())
        fusion_rows.append({"image_id": image_id, "raw_at_conf_0_25": sum(raw_counts[image_id].values()),
                            "within_scale_at_conf_0_25": within_total, "final_cross_scale_at_conf_0_25": len(final),
                            "cross_scale_removed_at_conf_0_25": within_total - len(final)})

    op_rows = []
    crop_rows = []
    for method, store in [("Single-scale YOLO11-seg (conf≥0.25)", single),
                          ("Physical-scale multi-scale + fusion (conf≥0.25 before fusion)", multi_op)]:
        conf = ev.OP_CONF if method.startswith("Single") else None
        summary, per = ev.evaluate_dataset(gt_masks, store, shapes, confidence=conf)
        op_rows.append({"method": method, "pred": summary["pred"], "tp": summary["tp"], "fp": summary["fp"], "fn": summary["fn"],
                        "precision": summary["precision"], "recall": summary["recall"], "f1": summary["f1"],
                        "ap50": summary["ap50"], "ap75": summary["ap75"], "ap5095": summary["ap5095"]})
        for image_id, r in per.items():
            crop_rows.append({"image_id": image_id, "method": method, "gt": r["gt"], "pred": r["pred"],
                              "tp": r["tp"], "fp": r["fp"], "fn": r["fn"], "precision": r["precision"],
                              "recall": r["recall"], "f1": r["f1"], "ap50": r["ap"],
                              "ap75": "", "ap5095": ""})
    ev.write_csv(OUT / "metrics" / "overall_metrics_operating_conf.csv", op_rows)
    ev.write_csv(OUT / "metrics" / "crop_metrics_operating_conf.csv", crop_rows)
    ev.write_csv(OUT / "metrics" / "fusion_statistics_operating_conf.csv", fusion_rows)

    paired = ev.paired_rows(gt_masks, gt_meta, single, multi_op, shapes)
    ev.write_csv(OUT / "paired_analysis" / "paired_instance_analysis_operating_conf.csv", paired)
    groups = []
    for g in ["<0.15 m", "0.15–0.25 m", "0.25–0.50 m", "≥0.50 m"]:
        rr = [x for x in paired if x["fed_group"] == g]; n = len(rr)
        s = sum(bool(x["single_detected"]) for x in rr); m = sum(bool(x["multi_detected"]) for x in rr)
        groups.append({"fed_group": g, "gt": n, "tp_single": s, "recall_single": s / max(n, 1),
                       "tp_multi": m, "recall_multi": m / max(n, 1), "delta_recall": (m - s) / max(n, 1)})
    ev.write_csv(OUT / "metrics" / "fed_group_metrics_operating_conf.csv", groups)
    report = {"note": "Operational reconstruction from cached confidence-floor predictions; no inference rerun.",
              "overall": op_rows, "fed_groups": groups, "fusion": fusion_rows,
              "limitations": ["Three crops are spatially non-overlapping but from one DOM.",
                              "The 960x960 supplied crops differ from the nominal 1024x1024 wording; network input remains 1024.",
                              "This validates 2D segmentation/fusion only; it does not validate 3D gates or volume accuracy."]}
    (OUT / "experiment_report_operating_conf.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
