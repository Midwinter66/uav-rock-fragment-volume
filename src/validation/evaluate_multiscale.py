"""Paired single-scale vs physical-scale multi-scale validation on 888 GT rocks.

This is an independent validation harness.  It does not modify production
results, model weights, or manuscript files.  The segmentation and fusion
operations are imported from ``rockseg`` so that the evaluation does not
silently implement a second algorithm.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MODEL = ROOT / "models" / "segmentation_checkpoint.pt"
# The archived material folder stores these as slice01/02/03, whereas the
# byte-identical, ID-named source crops and JSONs remain in the original
# validation archive.  Use the ID-named files to avoid an implicit slice map.
IMG_DIR = ROOT / "data" / "reference_annotation" / "crops"
ANN_DIR = ROOT / "data" / "reference_annotation" / "annotations"
OUT = ROOT / "outputs" / "reference_annotation_evaluation"

IMAGE_IDS = [
    "far_scale_id81_x819_y8190_crop1024",
    "far_scale_id91_x2457_y9009_crop1024",
    "far_scale_id188_x3276_y18837_crop1024",
]
GSD = 0.01
IMGSZ = 1024
CONF_FLOOR = 0.001       # retained for complete confidence ranking/AP
OP_CONF = 0.25           # frozen production operating point
NMS_IOU = 0.70
MAX_DET = 1000
EVAL_SIZE = 480
IOU_THRS = np.arange(0.50, 0.951, 0.05)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def polygon_mask(points: list[list[float]], h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    p = np.asarray(points, dtype=np.float32)
    if p.ndim != 2 or len(p) < 3:
        return m
    cv2.fillPoly(m, [np.rint(p).astype(np.int32)], 1)
    return m


def load_gt(path: Path, h: int, w: int) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    aw, ah = int(d.get("imageWidth", w)), int(d.get("imageHeight", h))
    masks: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    for idx, shape in enumerate(d.get("shapes", [])):
        pts = np.asarray(shape.get("points", []), dtype=np.float32)
        if aw != w:
            pts[:, 0] *= w / aw
        if ah != h:
            pts[:, 1] *= h / ah
        m = polygon_mask(pts.tolist(), h, w)
        masks.append(m)
        area_m2 = float(m.sum()) * GSD * GSD
        fed = float(2.0 * np.sqrt(area_m2 / np.pi)) if area_m2 > 0 else 0.0
        meta.append({"gt_id": idx, "area_px": int(m.sum()), "fed_m": fed})
    return masks, meta


def gt_quality(path: Path, h: int, w: int) -> list[dict[str, Any]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    shapes = d.get("shapes", [])
    masks: list[np.ndarray] = []
    for idx, shape in enumerate(shapes):
        pts = np.asarray(shape.get("points", []), dtype=np.float32)
        in_bounds = bool(len(pts) and np.all(pts[:, 0] >= 0) and np.all(pts[:, 0] <= w)
                         and np.all(pts[:, 1] >= 0) and np.all(pts[:, 1] <= h))
        mask = polygon_mask(pts.tolist(), h, w)
        masks.append(mask)
        area = int(mask.sum())
        area_m2 = area * GSD * GSD
        rows.append({
            "image_id": path.stem, "gt_id": idx,
            "label": shape.get("label", ""),
            "shape_type": shape.get("shape_type", ""),
            "n_vertices": len(pts), "out_of_bounds": not in_bounds,
            "empty_mask": area == 0, "area_px": area,
            "fed_m": float(2 * np.sqrt(area_m2 / np.pi)) if area_m2 > 0 else 0.0,
        })
    # Exact duplicate masks are flagged, not removed.
    seen: dict[bytes, int] = {}
    for row, mask in zip(rows, masks):
        key = mask.tobytes()
        row["duplicate_mask"] = key in seen
        if key not in seen:
            seen[key] = int(row["gt_id"])
    return rows


def resize_rgb(image: np.ndarray, size: int) -> np.ndarray:
    if image.shape[0] == size and image.shape[1] == size:
        return image
    return np.asarray(Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR))


def crop_to_network(image: np.ndarray, tile: Any, size: int) -> np.ndarray:
    tile_img = image[tile.y_start:tile.y_end, tile.x_start:tile.x_end]
    return resize_rgb(tile_img, size)


def save_instances(stage_dir: Path, image_id: str, instances: list[Any]) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    arrays: dict[str, np.ndarray] = {}
    for i, inst in enumerate(instances):
        key = f"i_{i:06d}"
        arrays[key] = inst.mask_local.astype(np.uint8)
        rows.append({
            "index": i, "instance_id": inst.instance_id,
            "bbox": list(map(int, inst.bbox)), "confidence": float(inst.confidence),
            "scale_level": str(inst.scale_level), "tile_id": str(inst.tile_id),
            "boundary_completeness": float(inst.boundary_completeness),
            "area_px": int(inst.area), "mask_key": key,
        })
    np.savez_compressed(stage_dir / f"{image_id}.npz", **arrays)
    (stage_dir / f"{image_id}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def load_instances(stage_dir: Path, image_id: str) -> list[dict[str, Any]]:
    rows = json.loads((stage_dir / f"{image_id}.json").read_text(encoding="utf-8"))
    arr = np.load(stage_dir / f"{image_id}.npz")
    for row in rows:
        row["mask_local"] = arr[row["mask_key"]].astype(np.uint8)
    return rows


def instance_to_record(inst: Any) -> dict[str, Any]:
    return {"bbox": tuple(map(int, inst.bbox)), "confidence": float(inst.confidence),
            "scale_level": str(inst.scale_level), "tile_id": str(inst.tile_id),
            "boundary_completeness": float(inst.boundary_completeness),
            "mask_local": inst.mask_local.astype(np.uint8)}


def global_mask(row: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    m = np.zeros((h, w), dtype=np.uint8)
    x0, y0, x1, y1 = row["bbox"]
    m[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)] = row["mask_local"][
        max(0, -y0):max(0, -y0) + min(y1, h) - max(y0, 0),
        max(0, -x0):max(0, -x0) + min(x1, w) - max(x0, 0)]
    return m


def downsample_masks(masks: list[np.ndarray], size: int) -> np.ndarray:
    if not masks:
        return np.zeros((0, size * size), dtype=np.uint8)
    return np.stack([(cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8).ravel()
                     for m in masks])


def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    if not len(gt) or not len(pred):
        return np.zeros((len(gt), len(pred)), dtype=np.float32)
    inter = gt.astype(np.uint32) @ pred.astype(np.uint32).T
    ag = gt.sum(1, dtype=np.uint32)[:, None]
    ap = pred.sum(1, dtype=np.uint32)[None, :]
    union = ag + ap - inter
    return np.divide(inter, np.maximum(union, 1), dtype=np.float32)


def ap_from_curve(recall: np.ndarray, precision: np.ndarray) -> float:
    if len(recall) == 0:
        return 0.0
    mrec = np.r_[0.0, recall, 1.0]
    mpre = np.r_[0.0, precision, 0.0]
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    return float(np.mean(mpre[np.searchsorted(mrec, np.linspace(0, 1, 101), side="left")]))


def evaluate_matrix(mat: np.ndarray, scores: np.ndarray, iou_thr: float) -> dict[str, Any]:
    n_gt, n_pred = mat.shape
    if n_pred == 0:
        return {"ap": 0.0, "tp": 0, "fp": 0, "fn": int(n_gt), "precision": 0.0, "recall": 0.0, "f1": 0.0}
    order = np.argsort(-scores, kind="stable")
    matched = np.zeros(n_gt, dtype=bool)
    tp = np.zeros(n_pred, dtype=np.int32)
    fp = np.zeros(n_pred, dtype=np.int32)
    for k, pi in enumerate(order):
        if n_gt:
            vals = mat[:, pi].copy()
            vals[matched] = -1
            j = int(np.argmax(vals))
            if vals[j] >= iou_thr:
                matched[j] = True
                tp[k] = 1
            else:
                fp[k] = 1
        else:
            fp[k] = 1
    tc, fc = np.cumsum(tp), np.cumsum(fp)
    rec = tc / max(n_gt, 1)
    prec = tc / np.maximum(tc + fc, 1)
    ap = ap_from_curve(rec, prec)
    tpi, fpi = int(tc[-1]), int(fc[-1])
    fn = int(n_gt - tpi)
    p = tpi / max(tpi + fpi, 1)
    r = tpi / max(n_gt, 1)
    return {"ap": ap, "tp": tpi, "fp": fpi, "fn": fn, "precision": p, "recall": r,
            "f1": 2 * p * r / max(p + r, 1e-12)}


def pooled_ap(per_image: list[tuple[np.ndarray, np.ndarray, np.ndarray]], thr: float) -> float:
    total_gt = sum(m.shape[0] for m, _, _ in per_image)
    if total_gt == 0:
        return 0.0
    records: list[tuple[float, int, int]] = []
    matched = [np.zeros(m.shape[0], dtype=bool) for m, _, _ in per_image]
    for ii, (_, scores, _) in enumerate(per_image):
        records.extend((float(s), ii, pi) for pi, s in enumerate(scores))
    records.sort(key=lambda z: -z[0])
    tp: list[int] = []
    fp: list[int] = []
    for _, ii, pi in records:
        mat = per_image[ii][0]
        vals = mat[:, pi].copy() if mat.shape[0] else np.zeros(0)
        vals[matched[ii]] = -1
        if len(vals) and float(vals.max()) >= thr:
            matched[ii][int(np.argmax(vals))] = True
            tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    tc, fc = np.cumsum(tp), np.cumsum(fp)
    return ap_from_curve(tc / total_gt, tc / np.maximum(tc + fc, 1))


def evaluate_dataset(gt_masks_by_image: dict[str, list[np.ndarray]], pred_rows_by_image: dict[str, list[dict[str, Any]]],
                     image_shapes: dict[str, tuple[int, int]], confidence: float | None) -> tuple[dict[str, Any], dict[str, Any]]:
    per: dict[str, Any] = {}
    pooled_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for image_id in IMAGE_IDS:
        preds = pred_rows_by_image[image_id]
        if confidence is not None:
            preds = [p for p in preds if float(p["confidence"]) >= confidence]
        p_masks = [global_mask(p, image_shapes[image_id]) for p in preds]
        g = downsample_masks(gt_masks_by_image[image_id], EVAL_SIZE)
        p = downsample_masks(p_masks, EVAL_SIZE)
        scores = np.asarray([float(x["confidence"]) for x in preds], dtype=np.float32)
        mat = iou_matrix(g, p)
        fixed = evaluate_matrix(mat, scores, 0.50)
        per[image_id] = {"gt": len(g), "pred": len(p), **fixed,
                         "ap50": evaluate_matrix(mat, scores, 0.50)["ap"],
                         "ap75": evaluate_matrix(mat, scores, 0.75)["ap"],
                         "ap5095": float(np.mean([evaluate_matrix(mat, scores, float(t))["ap"] for t in IOU_THRS]))}
        pooled_parts.append((mat, scores, p))
    # For the fixed operating point, pool counts (not AP arithmetic mean).
    gt_total = sum(v["gt"] for v in per.values())
    pred_total = sum(v["pred"] for v in per.values())
    tp_total = sum(v["tp"] for v in per.values())
    fp_total = sum(v["fp"] for v in per.values())
    fn_total = gt_total - tp_total
    P = tp_total / max(tp_total + fp_total, 1)
    R = tp_total / max(gt_total, 1)
    summary = {"gt": gt_total, "pred": pred_total, "tp": tp_total, "fp": fp_total, "fn": fn_total,
               "precision": P, "recall": R, "f1": 2 * P * R / max(P + R, 1e-12),
               "ap50": pooled_ap(pooled_parts, 0.50), "ap75": pooled_ap(pooled_parts, 0.75),
               "ap5095": float(np.mean([pooled_ap(pooled_parts, float(t)) for t in IOU_THRS]))}
    return summary, per


def fed_group(fed: float) -> str:
    # Chosen from GT distribution before looking at predictions; 0.10–0.15 m
    # is retained as a sparse bin so the boundary is transparent.
    if fed < 0.15:
        return "<0.15 m"
    if fed < 0.25:
        return "0.15–0.25 m"
    if fed < 0.50:
        return "0.25–0.50 m"
    return "≥0.50 m"


def paired_rows(gt_masks_by_image: dict[str, list[np.ndarray]], gt_meta: dict[str, list[dict[str, Any]]], single: dict[str, list[dict[str, Any]]], multi: dict[str, list[dict[str, Any]]], shapes: dict[str, tuple[int, int]]) -> list[dict[str, Any]]:
    rows = []
    for image_id in IMAGE_IDS:
        gm = downsample_masks(gt_masks_by_image[image_id], EVAL_SIZE)
        for method_name, pred_store in [("single", single), ("multi", multi)]:
            preds = pred_store[image_id]
            pm = downsample_masks([global_mask(x, shapes[image_id]) for x in preds if x["confidence"] >= OP_CONF], EVAL_SIZE)
            scores = np.asarray([x["confidence"] for x in preds if x["confidence"] >= OP_CONF], dtype=np.float32)
            mat = iou_matrix(gm, pm)
            # Greedy prediction order, with one-to-one assignment.
            matched = np.zeros(len(gm), dtype=bool)
            best = {}
            for pi in np.argsort(-scores, kind="stable"):
                vals = mat[:, pi].copy(); vals[matched] = -1
                if len(vals) and vals.max() >= 0.5:
                    gi = int(np.argmax(vals)); matched[gi] = True
                    best[gi] = (float(vals[gi]), float(scores[pi]))
            if method_name == "single":
                sm = best
            else:
                mm = best
        for m in gt_meta[image_id]:
            gid = int(m["gt_id"]); s = sm.get(gid); u = mm.get(gid)
            rows.append({"image_id": image_id, "gt_id": gid, "fed_m": m["fed_m"], "fed_group": fed_group(m["fed_m"]),
                         "single_detected": bool(s), "multi_detected": bool(u),
                         "single_iou": s[0] if s else None, "multi_iou": u[0] if u else None,
                         "single_confidence": s[1] if s else None, "multi_confidence": u[1] if u else None,
                         "recovery_type": ("A_both" if s and u else "B_multi_recovered" if u and not s else
                                            "C_single_lost" if s and not u else "D_both_missed")})
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8"); return
    keys = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main() -> None:
    from rockseg.config import PipelineConfig, ScaleConfig, ScaleLevel
    from rockseg.fusion import cross_scale_fusion, within_scale_fusion
    from rockseg.models import RockInstance, TileMetadata
    from rockseg.segmentation import SegmentationPredictor, predictions_to_instances

    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ["manifest", "predictions/single_scale", "predictions/multiscale_raw",
                "predictions/within_scale_fused", "predictions/final_fused", "metrics",
                "paired_analysis", "figures", "tables", "paper_text", "logs"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    if not MODEL.exists():
        raise FileNotFoundError(MODEL)

    import torch
    predictor = SegmentationPredictor(str(MODEL), IMGSZ, device="")
    # Formal config is copied exactly from rockseg/config.py; this instance is
    # only used for the existing fusion functions.
    cfg = PipelineConfig(dom_path=Path("validation_crop"), model_path=MODEL, output_dir=OUT,
                         gsd=GSD, network_input_size=IMGSZ, overlap_ratio=0.20,
                         scales=[ScaleConfig(ScaleLevel.COARSE, 10.24), ScaleConfig(ScaleLevel.MEDIUM, 5.12), ScaleConfig(ScaleLevel.FINE, 2.56)],
                         confidence_threshold=OP_CONF, nms_iou_threshold=NMS_IOU,
                         max_detections_per_tile=MAX_DET)

    gt_masks: dict[str, list[np.ndarray]] = {}; gt_meta: dict[str, list[dict[str, Any]]] = {}; shapes = {}
    quality_rows: list[dict[str, Any]] = []
    for image_id in IMAGE_IDS:
        ip = IMG_DIR / f"{image_id}.png"; ap = ANN_DIR / f"{image_id}.json"
        if not ip.exists() or not ap.exists():
            raise FileNotFoundError(f"missing {ip} or {ap}")
        image = np.asarray(Image.open(ip).convert("RGB")); shapes[image_id] = image.shape[:2]
        gt_masks[image_id], gt_meta[image_id] = load_gt(ap, *image.shape[:2])
        quality_rows.extend(gt_quality(ap, *image.shape[:2]))
    write_csv(OUT / "metrics" / "gt_quality_report.csv", quality_rows)
    if sum(len(x) for x in gt_masks.values()) != 888:
        raise RuntimeError("GT count is not 888")

    manifest = {
        "experiment_id": "VAL-888-SINGLE-VS-PHYSICAL-MULTISCALE-20261023",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "images": [{"image_id": i, "path": str(IMG_DIR / f"{i}.png"), "annotation_path": str(ANN_DIR / f"{i}.json"),
                    "shape": list(shapes[i]), "gt_count": len(gt_masks[i]),
                    "image_sha256": sha256(IMG_DIR / f"{i}.png"), "annotation_sha256": sha256(ANN_DIR / f"{i}.json")}
                   for i in IMAGE_IDS],
        "model": {"path": str(MODEL), "sha256": sha256(MODEL), "class": "rock"},
        "gsd_m_per_px": GSD, "network_input": IMGSZ, "confidence_floor_for_AP": CONF_FLOOR,
        "operating_confidence": OP_CONF, "nms_iou": NMS_IOU, "max_det": MAX_DET,
        "scales": [{"level": "coarse", "physical_width_m": 10.24, "dom_tile_px": 1024},
                   {"level": "medium", "physical_width_m": 5.12, "dom_tile_px": 512},
                   {"level": "fine", "physical_width_m": 2.56, "dom_tile_px": 256}],
        "overlap_ratio": 0.20, "fusion": {"within_scale_threshold": cfg.within_scale_threshold,
                   "cross_scale_threshold": cfg.cross_scale_threshold, "duplicate_match_mode": cfg.duplicate_match_mode,
                   "canonical_strategy": cfg.canonical_strategy},
        "evaluation": {"mask_iou_threshold": 0.50, "AP_iou_thresholds": IOU_THRS.tolist(), "eval_size": EVAL_SIZE,
                        "note": "The supplied LabelMe images are 960x960; network input remains 1024. The coarse crop is treated as one complete image tile, while medium/fine use the formal 20% tiling rule."},
        "software": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                     "cuda_available": bool(torch.cuda.is_available())},
    }
    (OUT / "manifest" / "experiment_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    single: dict[str, list[dict[str, Any]]] = {}; multi: dict[str, list[dict[str, Any]]] = {}
    fusion_rows: list[dict[str, Any]] = []; runtime_rows: list[dict[str, Any]] = []
    for image_id in IMAGE_IDS:
        image = np.asarray(Image.open(IMG_DIR / f"{image_id}.png").convert("RGB")); h, w = image.shape[:2]
        # Checkpoint reuse: a completed independent run can be post-processed
        # without re-running the expensive YOLO inference.
        single_json = OUT / "predictions" / "single_scale" / f"{image_id}.json"
        final_json = OUT / "predictions" / "final_fused" / f"{image_id}.json"
        within_files = [OUT / "predictions" / "within_scale_fused" / f"{image_id}_{s}.json" for s in ("coarse", "medium", "fine")]
        raw_files = [OUT / "predictions" / "multiscale_raw" / f"{image_id}_{s}.json" for s in ("coarse", "medium", "fine")]
        if single_json.exists() and final_json.exists() and all(p.exists() for p in within_files + raw_files):
            single[image_id] = load_instances(OUT / "predictions" / "single_scale", image_id)
            multi[image_id] = load_instances(OUT / "predictions" / "final_fused", image_id)
            counts = {}
            for s, rp, wp in zip(("coarse", "medium", "fine"), raw_files, within_files):
                counts[s] = {"tiles": 1 if s == "coarse" else (9 if s == "medium" else 25),
                             "raw": len(json.loads(rp.read_text(encoding="utf-8"))),
                             "within": len(json.loads(wp.read_text(encoding="utf-8")))}
            within_total = sum(v["within"] for v in counts.values())
            fusion_rows.append({"image_id": image_id, "scale_counts": json.dumps(counts, ensure_ascii=False),
                                "total_within_input": within_total, "final_cross_scale": len(multi[image_id]),
                                "cross_scale_removed": within_total - len(multi[image_id])})
            runtime_rows.append({"image_id": image_id, "method": "single_scale", "seconds": None,
                                 "tiles": 1, "raw_predictions": len(single[image_id])})
            runtime_rows.append({"image_id": image_id, "method": "multi_scale_fused", "seconds": None,
                                 "tiles": sum(v["tiles"] for v in counts.values()),
                                 "raw_predictions": sum(v["raw"] for v in counts.values()),
                                 "final_predictions": len(multi[image_id])})
            continue
        # Single-scale: complete crop, same model and preprocessing.
        t0 = time.perf_counter()
        tile = TileMetadata(f"single_{image_id}", "single", 0, 0, w, h, IMGSZ / max(w, h))
        raw = predictor.predict(resize_rgb(image, IMGSZ), confidence=CONF_FLOOR, nms_iou=NMS_IOU, max_detections=MAX_DET)
        inst = predictions_to_instances(raw, tile)
        for j, x in enumerate(inst): x.instance_id = f"single_{j:06d}"
        single[image_id] = [instance_to_record(x) for x in inst]
        save_instances(OUT / "predictions" / "single_scale", image_id, inst)
        runtime_rows.append({"image_id": image_id, "method": "single_scale", "seconds": time.perf_counter() - t0,
                             "tiles": 1, "raw_predictions": len(inst)})

        # Multi-scale: one complete coarse crop; formal 20% tiles for medium/fine.
        t0 = time.perf_counter(); all_raw: list[RockInstance] = []
        scale_counts = {}
        for scale in cfg.scales:
            if scale.level == ScaleLevel.COARSE:
                tiles = [TileMetadata(f"coarse_000000", "coarse", 0, 0, w, h, IMGSZ / max(w, h))]
            else:
                from rockseg.tiling import generate_tiles
                tiles = generate_tiles(w, h, scale, GSD, cfg.overlap_ratio)
            raw_scale: list[RockInstance] = []
            for tile in tiles:
                preds = predictor.predict(crop_to_network(image, tile, IMGSZ), confidence=CONF_FLOOR,
                                           nms_iou=NMS_IOU, max_detections=MAX_DET)
                raw_scale.extend(predictions_to_instances(preds, tile))
            for j, x in enumerate(raw_scale): x.instance_id = f"{scale.level.value}_{j:06d}"
            save_instances(OUT / "predictions" / "multiscale_raw", f"{image_id}_{scale.level.value}", raw_scale)
            fused_scale = within_scale_fusion(raw_scale, cfg)
            for j, x in enumerate(fused_scale): x.instance_id = f"{scale.level.value}_within_{j:06d}"
            save_instances(OUT / "predictions" / "within_scale_fused", f"{image_id}_{scale.level.value}", fused_scale)
            scale_counts[scale.level.value] = {"tiles": len(tiles), "raw": len(raw_scale), "within": len(fused_scale)}
            all_raw.extend(fused_scale)
        final = cross_scale_fusion(all_raw, cfg)
        for j, x in enumerate(final): x.instance_id = f"multi_{j:06d}"
        multi[image_id] = [instance_to_record(x) for x in final]
        save_instances(OUT / "predictions" / "final_fused", image_id, final)
        fusion_rows.append({"image_id": image_id, "scale_counts": json.dumps(scale_counts, ensure_ascii=False),
                            "total_within_input": sum(x["within"] for x in scale_counts.values()),
                            "final_cross_scale": len(final), "cross_scale_removed": sum(x["within"] for x in scale_counts.values()) - len(final)})
        runtime_rows.append({"image_id": image_id, "method": "multi_scale_fused", "seconds": time.perf_counter() - t0,
                             "tiles": sum(x["tiles"] for x in scale_counts.values()), "raw_predictions": sum(x["raw"] for x in scale_counts.values()),
                             "final_predictions": len(final)})

    write_csv(OUT / "metrics" / "runtime_statistics.csv", runtime_rows)
    write_csv(OUT / "metrics" / "fusion_statistics.csv", fusion_rows)

    overall_rows = []; crop_rows = []
    for method, store in [("Single-scale YOLO11-seg", single), ("Physical-scale multi-scale + fusion", multi)]:
        # AP on complete confidence ranking; operational counts at conf >= 0.25.
        ap_summary, ap_per = evaluate_dataset(gt_masks, store, shapes, confidence=None)
        op_summary, op_per = evaluate_dataset(gt_masks, store, shapes, confidence=OP_CONF)
        row = {"method": method, **{f"{k}_AP": v for k, v in ap_summary.items() if k in ("ap50", "ap75", "ap5095")},
               "pred_at_conf_0_25": op_summary["pred"], "tp": op_summary["tp"], "fp": op_summary["fp"], "fn": op_summary["fn"],
               "precision": op_summary["precision"], "recall": op_summary["recall"], "f1": op_summary["f1"]}
        overall_rows.append(row)
        for image_id in IMAGE_IDS:
            r = op_per[image_id]; a = ap_per[image_id]
            crop_rows.append({"image_id": image_id, "method": method, "gt": r["gt"], "pred": r["pred"], "tp": r["tp"], "fp": r["fp"], "fn": r["fn"],
                              "precision": r["precision"], "recall": r["recall"], "f1": r["f1"], "ap50": a["ap50"], "ap75": a["ap75"], "ap5095": a["ap5095"]})
    write_csv(OUT / "metrics" / "overall_metrics.csv", overall_rows)
    write_csv(OUT / "metrics" / "crop_metrics.csv", crop_rows)

    paired = paired_rows(gt_masks, gt_meta, single, multi, shapes)
    write_csv(OUT / "paired_analysis" / "paired_instance_analysis.csv", paired)
    # FED-stratified recall on the same GT-level paired assignment.
    group_rows = []
    for g in ["<0.15 m", "0.15–0.25 m", "0.25–0.50 m", "≥0.50 m"]:
        rr = [x for x in paired if x["fed_group"] == g]; n = len(rr)
        ts = sum(x["single_detected"] for x in rr); tm = sum(x["multi_detected"] for x in rr)
        group_rows.append({"fed_group": g, "gt": n, "tp_single": ts, "recall_single": ts / max(n, 1),
                           "tp_multi": tm, "recall_multi": tm / max(n, 1), "delta_recall": (tm - ts) / max(n, 1)})
    write_csv(OUT / "metrics" / "fed_group_metrics.csv", group_rows)

    report = {"experiment_id": manifest["experiment_id"], "gt_total": 888, "overall_metrics": overall_rows,
              "fed_groups": group_rows, "fusion_statistics": fusion_rows,
              "notes": ["This is a paired validation of three spatially non-overlapping crops from one target DOM; it is not independent cross-mine validation.",
                         "The supplied LabelMe checked flag remains a provenance limitation; no model output was used to edit GT.",
                         "S1C and 3D/volume results are outside this experiment."]}
    (OUT / "experiment_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "gt": 888, "overall": overall_rows, "fed": group_rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
