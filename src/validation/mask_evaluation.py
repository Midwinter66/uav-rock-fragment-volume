"""Mask matching and paired evaluation for single-scale and multiscale segmentation.

For the paper use evaluate_segmentation.py, which sets EVAL_SIZE to 1024 and uses
the final fixed-operating-point comparison; this standalone legacy harness
is not the reference run.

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
    for image_id in gt_masks_by_image:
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


if __name__ == "__main__":
    raise SystemExit("Use python src/validation/evaluate_segmentation.py for Section 3.1.")
