"""Native 1024 px validation for Figs. 7–8 and Section 3.1."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import mask_evaluation as ev
from rockseg.config import PipelineConfig, ScaleConfig, ScaleLevel  # noqa: E402
from rockseg.fusion import cascade_deduplication, within_scale_fusion  # noqa: E402
from rockseg.models import RockInstance, TileMetadata  # noqa: E402
from rockseg.segmentation import SegmentationPredictor, predictions_to_instances  # noqa: E402
from rockseg.tiling import generate_tiles  # noqa: E402

OUT_DIR = PROJECT_ROOT / "outputs" / "validation_1024"
IMG_DIR = PROJECT_ROOT / "repro_data/reference_annotation/crops"
ANN_DIR = PROJECT_ROOT / "repro_data/reference_annotation/annotations"
MODEL_PATH = PROJECT_ROOT / "models/segmentation_checkpoint.pt"

IMAGE_IDS = [
    "far_scale_id81_x819_y8190_crop1024",
    "far_scale_id91_x2457_y9009_crop1024",
    "far_scale_id188_x3276_y18837_crop1024",
]

GSD = 0.01
IMGSZ = 1024
OP_CONF = 0.25
NMS_IOU = 0.70
MAX_DET = 1000
EVAL_SIZE = 1024
ev.EVAL_SIZE = EVAL_SIZE


def fast_iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    if not len(gt) or not len(pred):
        return np.zeros((len(gt), len(pred)), dtype=np.float32)
    def pack(flat):
        mask = flat.reshape(EVAL_SIZE, EVAL_SIZE)
        x, y, w, h = cv2.boundingRect(mask)
        crop = mask[y:y+h, x:x+w]
        return (x, y, x+w, y+h), crop, int(np.count_nonzero(crop))

    ground = [pack(mask) for mask in gt]
    boxes = np.asarray([item[0] for item in ground])
    matrix = np.zeros((len(gt), len(pred)), dtype=np.float32)
    for i, mask in enumerate(pred):
        (a, b, c, d), crop, area = pack(mask)
        if not area:
            continue
        overlaps = np.where((boxes[:, 0] < c) & (boxes[:, 2] > a)
                            & (boxes[:, 1] < d) & (boxes[:, 3] > b))[0]
        for j in overlaps:
            (gx, gy, gr, gb), ref, ref_area = ground[j]
            x0, y0 = max(a, gx), max(b, gy)
            x1, y1 = min(c, gr), min(d, gb)
            inter = np.count_nonzero(crop[y0-b:y1-b, x0-a:x1-a]
                                     & ref[y0-gy:y1-gy, x0-gx:x1-gx])
            matrix[j, i] = inter / max(area + ref_area - inter, 1)
    return matrix


ev.iou_matrix = fast_iou_matrix


def fixed_eval(gt_masks: list[np.ndarray], preds: list[dict[str, Any]], shape: tuple[int, int]) -> dict[str, Any]:
    gm = ev.downsample_masks(gt_masks, EVAL_SIZE)
    pm = ev.downsample_masks([ev.global_mask(p, shape) for p in preds], EVAL_SIZE)
    scores = np.asarray([float(p["confidence"]) for p in preds], dtype=np.float32)
    return ev.evaluate_matrix(fast_iou_matrix(gm, pm), scores, 0.50)


def main(device_override: str | None = None) -> None:
    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    import torch

    device = device_override or ("0" if torch.cuda.is_available() else "cpu")
    print(f"Using torch={torch.__version__}, cuda={torch.cuda.is_available()}, device={device}", flush=True)

    predictor = SegmentationPredictor(str(MODEL_PATH), IMGSZ, device=device)
    cfg = PipelineConfig(
        dom_path=Path("dom3_validation_1024"),
        model_path=MODEL_PATH,
        output_dir=OUT_DIR,
        gsd=GSD,
        network_input_size=IMGSZ,
        overlap_ratio=0.20,
        scales=[
            ScaleConfig(ScaleLevel.COARSE, 10.24),
            ScaleConfig(ScaleLevel.MEDIUM, 5.12),
            ScaleConfig(ScaleLevel.FINE, 2.56),
        ],
        confidence_threshold=OP_CONF,
        nms_iou_threshold=NMS_IOU,
        max_detections_per_tile=MAX_DET,
        min_merge_mask_iou=0.30,
        fragment_containment_threshold=0.80,
        edge_bridge_overlap_iou=0.93,
        edge_bridge_containment=0.65,
        canonical_strategy="conditional_union",
        duplicate_match_mode="global_or_containment_edge",
        cross_scale_boundary_union=True,
        use_cascade=True,
    )

    gt_masks: dict[str, list[np.ndarray]] = {}
    gt_meta: dict[str, list[dict[str, Any]]] = {}
    shapes: dict[str, tuple[int, int]] = {}
    single_store: dict[str, list[dict[str, Any]]] = {}
    multi_store: dict[str, list[dict[str, Any]]] = {}
    fusion_stats: list[dict[str, Any]] = []

    for image_id in IMAGE_IDS:
        t0 = time.perf_counter()
        im_path = IMG_DIR / f"{image_id}.png"
        ann_path = ANN_DIR / f"{image_id}.json"
        image = np.asarray(Image.open(im_path).convert("RGB"))
        h, w = image.shape[:2]
        assert (h, w) == (1024, 1024), f"Expected 1024x1024, got {(h, w)}"
        shapes[image_id] = (h, w)
        gt_masks[image_id], gt_meta[image_id] = ev.load_gt(ann_path, h, w)
        print(f"[{image_id}] loaded 1024x1024, GT={len(gt_masks[image_id])}", flush=True)

        # Single-scale coarse tile (exact 10.24 m x 10.24 m, 1024x1024 -> 1024x1024)
        coarse_tile = TileMetadata(f"coarse_000000", "coarse", 0, 0, w, h, IMGSZ / max(w, h))
        coarse_preds = predictor.predict(image, confidence=OP_CONF, nms_iou=NMS_IOU, max_detections=MAX_DET)
        coarse_inst = predictions_to_instances(coarse_preds, coarse_tile)
        for j, x in enumerate(coarse_inst):
            x.instance_id = f"single_{j:06d}"
        ev.save_instances(OUT_DIR / "predictions" / "single_scale", image_id, coarse_inst)
        single_store[image_id] = [ev.instance_to_record(x) for x in coarse_inst]

        # Multi-scale formal_operating
        all_within: list[RockInstance] = []
        scale_info: dict[str, Any] = {}
        for scale in cfg.scales:
            if scale.level == ScaleLevel.COARSE:
                raw_scale = [
                    RockInstance(
                        instance_id=f"coarse_{j:06d}",
                        mask_local=x.mask_local.copy(),
                        bbox=x.bbox,
                        confidence=x.confidence,
                        scale_level="coarse",
                        tile_id=x.tile_id,
                        boundary_completeness=x.boundary_completeness,
                    )
                    for j, x in enumerate(coarse_inst)
                ]
                n_tiles = 1
            else:
                tiles = generate_tiles(w, h, scale, GSD, cfg.overlap_ratio)
                n_tiles = len(tiles)
                raw_scale = []
                for tile in tiles:
                    preds = predictor.predict(
                        ev.crop_to_network(image, tile, IMGSZ),
                        confidence=OP_CONF,
                        nms_iou=NMS_IOU,
                        max_detections=MAX_DET,
                    )
                    raw_scale.extend(predictions_to_instances(preds, tile))
                for j, x in enumerate(raw_scale):
                    x.instance_id = f"{scale.level.value}_{j:06d}"

            ev.save_instances(OUT_DIR / "predictions" / "multiscale_raw", f"{image_id}_{scale.level.value}", raw_scale)
            fused_scale = within_scale_fusion(raw_scale, cfg)
            for j, x in enumerate(fused_scale):
                x.instance_id = f"{scale.level.value}_within_{j:06d}"
            ev.save_instances(OUT_DIR / "predictions" / "within_scale_fused", f"{image_id}_{scale.level.value}", fused_scale)
            scale_info[scale.level.value] = {"tiles": n_tiles, "raw": len(raw_scale), "within": len(fused_scale)}
            all_within.extend(fused_scale)

        final_inst = cascade_deduplication(all_within, cfg)
        for j, x in enumerate(final_inst):
            x.instance_id = f"formal_op_{j:06d}"
        ev.save_instances(OUT_DIR / "predictions" / "final_fused_formal_operating", image_id, final_inst)
        multi_store[image_id] = [ev.instance_to_record(x) for x in final_inst]

        within_total = sum(v["within"] for v in scale_info.values())
        fusion_stats.append({
            "image_id": image_id,
            "scales": scale_info,
            "within_total": within_total,
            "final": len(final_inst),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        })
        print(
            f"  done in {time.perf_counter() - t0:.1f}s | single={len(coarse_inst)}, "
            f"within={within_total}, final={len(final_inst)}",
            flush=True,
        )

    # Evaluate overall & per-crop at fixed IoU=0.50 operating point (conf >= 0.25)
    overall_rows = []
    crop_rows = []
    for name, store in [
        ("Single-scale YOLO11-seg (conf≥0.25)", single_store),
        ("Formal physical-scale multi-scale + cascade (conf≥0.25 before fusion)", multi_store),
    ]:
        per = {}
        for image_id in IMAGE_IDS:
            r = fixed_eval(gt_masks[image_id], store[image_id], shapes[image_id])
            per[image_id] = r
            crop_rows.append({"image_id": image_id, "method": name, "gt": len(gt_masks[image_id]), "pred": len(store[image_id]), **r})
        gt_tot = sum(len(gt_masks[i]) for i in IMAGE_IDS)
        pred_tot = sum(len(store[i]) for i in IMAGE_IDS)
        tp_tot = sum(per[i]["tp"] for i in IMAGE_IDS)
        fn_tot = gt_tot - tp_tot
        rec = tp_tot / max(gt_tot, 1)
        overall_rows.append({
            "method": name,
            "gt": gt_tot,
            "pred": pred_tot,
            "tp": tp_tot,
            "fn": fn_tot,
            "recall": rec,
        })

    ev.write_csv(OUT_DIR / "metrics" / "overall_metrics_1024.csv", overall_rows)
    ev.write_csv(OUT_DIR / "metrics" / "crop_metrics_1024.csv", crop_rows)

    paired = ev.paired_rows(gt_masks, gt_meta, single_store, multi_store, shapes)
    ev.write_csv(OUT_DIR / "paired_analysis" / "paired_instance_analysis_1024.csv", paired)

    # Paired IoU summary overall and per subarea
    both = [r for r in paired if r["recovery_type"] == "A_both"]
    rec_b = sum(1 for r in paired if r["recovery_type"] == "B_multi_recovered")
    lost_c = sum(1 for r in paired if r["recovery_type"] == "C_single_lost")
    miss_d = sum(1 for r in paired if r["recovery_type"] == "D_both_missed")

    s_ious = np.array([r["single_iou"] for r in both], dtype=float)
    m_ious = np.array([r["multi_iou"] for r in both], dtype=float)
    per_subarea_iou = []
    for image_id in IMAGE_IDS:
        idx = ev.IMAGE_IDS.index(image_id) + 1
        sub = [r for r in both if r["image_id"] == image_id]
        si = np.array([r["single_iou"] for r in sub], dtype=float)
        mi = np.array([r["multi_iou"] for r in sub], dtype=float)
        per_subarea_iou.append({
            "subarea": f"Subarea {idx}",
            "image_id": image_id,
            "n_both": len(sub),
            "single_mean_iou": float(si.mean()),
            "multi_mean_iou": float(mi.mean()),
            "delta_iou": float((mi - si).mean()),
            "pct_improved": float(100.0 * np.mean(mi > si)),
        })

    fed_groups = []
    for g in ["<0.15 m", "0.15–0.25 m", "0.25–0.50 m", "≥0.50 m"]:
        rr = [x for x in paired if x["fed_group"] == g]
        n = len(rr)
        ts = sum(bool(x["single_detected"]) for x in rr)
        tm = sum(bool(x["multi_detected"]) for x in rr)
        fed_groups.append({
            "fed_group": g,
            "gt": n,
            "tp_single": ts,
            "recall_single": ts / max(n, 1),
            "tp_multi": tm,
            "recall_multi": tm / max(n, 1),
            "delta_recall": (tm - ts) / max(n, 1),
        })
    ev.write_csv(OUT_DIR / "metrics" / "fed_group_metrics_1024.csv", fed_groups)

    summary = {
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        "evaluation_grid_px": [EVAL_SIZE, EVAL_SIZE],
        "overall": overall_rows,
        "paired_summary": {
            "A_both": len(both),
            "B_multi_recovered": rec_b,
            "C_single_lost": lost_c,
            "D_both_missed": miss_d,
            "single_mean_iou": float(s_ious.mean()),
            "multi_mean_iou": float(m_ious.mean()),
            "delta_mean_iou": float((m_ious - s_ious).mean()),
            "single_median_iou": float(np.median(s_ious)),
            "multi_median_iou": float(np.median(m_ious)),
            "pct_improved": float(100.0 * np.mean(m_ious > s_ious)),
            "per_subarea": per_subarea_iou,
        },
        "fed_groups": fed_groups,
        "fusion_stats": fusion_stats,
    }
    (OUT_DIR / "summary_1024.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY 1024 ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-id", action="append", choices=IMAGE_IDS,
                        help="Evaluate one or more recorded windows; default: all three.")
    parser.add_argument("--out", type=Path, default=OUT_DIR,
                        help="New directory for predictions and metrics.")
    parser.add_argument("--device", default=None,
                        help="Inference device, for example cpu or 0; default: automatic.")
    args = parser.parse_args()
    IMAGE_IDS = args.image_id or IMAGE_IDS
    if len(IMAGE_IDS) != len(set(IMAGE_IDS)):
        parser.error("Each image ID may be selected only once.")
    OUT_DIR = args.out
    main(args.device)
