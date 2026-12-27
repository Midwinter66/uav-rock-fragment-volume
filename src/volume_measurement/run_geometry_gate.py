"""Recompute the frozen DOM2 inventory with mask-constrained heights and local ground.

This downstream-only analysis leaves the saved 2D detections and cross-scale fusion
untouched. All detected masks are retained in the candidate inventory. Candidates
with FED < 0.2 m bypass the hard 3D gate; larger candidates are rejected only when
both mask-interior height indicators are ground-like. A robust local plane is fitted
to unmasked points in a 0.05--0.50 m exterior annulus and is reused for volume
integration.

The 10 mm vertical and 5 mm horizontal uncertainty inputs are explicit Type B
scenarios, not independently verified sensor accuracies. The resulting budget is
conditional on the local-plane and mask assumptions and does not quantify missed
or false 2D detections.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rockseg.validation_3d import PointCloudGridIndex  # noqa: E402
from volume_measurement.shape_features import (  # noqa: E402
    FEATURE_NAMES,
    compute_surface_descriptors,
    extract_features,
)

LOG = logging.getLogger("local_mask_ground_gate")

SOURCE_DIR = ROOT / "data/study_site/frozen_2d_inventory"
DOM_PATH = ROOT / "data/study_site/DOM.tif"
LAZ_PATHS = [
    ROOT / "data/study_site/point_cloud/BlockB.laz",
    ROOT / "data/study_site/point_cloud/BlockY.laz",
]
MODEL_PATH = ROOT / "repro_data/calibration/lightgbm_4feat_model.txt"
MODEL_TEST_PATH = ROOT / "results/ct_test_predictions.csv"
OLD_GATE_DIR = ROOT / "data/study_site/legacy_gate"
LEGACY_METRICS_PATH: Path | None = None
DEFAULT_OUT = ROOT / "outputs/site_volume_measurement"

GSD_M = 0.01
FED_GATE_M = 0.20
RING_INNER_M = 0.05
RING_OUTER_M = 0.50
GROUND_BIN_M = 0.10
GATE_P90_M = 0.12
ELEVATED_HEIGHT_M = 0.08
GATE_ELEVATED_RATIO = 0.20
MIN_GATE_MASK_POINTS = 30
MIN_GROUND_CELLS = 12
MIN_GROUND_QUADRANTS = 3
MIN_GROUND_CELLS_PER_QUADRANT = 2
MIN_SURFACE_COVERAGE = 0.50
MIN_SURFACE_POINTS = 3
GRID_RESOLUTION_M = GSD_M
SIGMA_Z_TYPE_B_M = 0.010
SIGMA_XY_TYPE_B_M = 0.005
K_COVERAGE = 2.0
CHUNK_SIZE = 5_000_000
POINT_INDEX_CELL_M = 0.10

CSV_FIELDS = [
    "instance_id",
    "scale_level",
    "confidence",
    "area_px",
    "FED_m",
    "legacy_bbox_gate",
    "gate_status",
    "gate_applied",
    "mask_point_count",
    "mask_pixel_coverage",
    "ground_point_count",
    "ground_cell_count",
    "ground_quadrant_count",
    "ground_plane_rmse_m",
    "ground_prediction_u_m",
    "p50_relative_height_m",
    "p90_relative_height_m",
    "elevated_ratio",
    "volume_status",
    "V_2_5D_m3",
    "correction_ratio",
    "V_est_m3",
    "footprint_area_m2",
    "perimeter_m",
    "height_mean_m",
    "height_max_m",
    "surface_u_ground_m3",
    "surface_u_vertical_m3",
    "surface_u_boundary_m3",
]


def _instances_path() -> Path:
    plain = SOURCE_DIR / "rock_instances.json"
    compressed = SOURCE_DIR / "rock_instances.json.gz"
    return plain if plain.is_file() or not compressed.is_file() else compressed


def _open_text(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def _load_instances() -> list[dict[str, Any]]:
    with _open_text(_instances_path()) as stream:
        return json.load(stream)


def _validate_inputs() -> None:
    required = [
        _instances_path(),
        SOURCE_DIR / "rock_masks.npz",
        DOM_PATH,
        MODEL_PATH,
        MODEL_TEST_PATH,
        *LAZ_PATHS,
    ]
    if LEGACY_METRICS_PATH is not None:
        required.append(LEGACY_METRICS_PATH)
    else:
        required.extend([
            OLD_GATE_DIR / "accepted_bbox.json",
            OLD_GATE_DIR / "rejected_bbox.json",
        ])
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)


def _mask_union(
    instances: list[dict[str, Any]],
    masks_data: Any,
    height: int,
    width: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Count mask overlaps so ambiguous pixels are not assigned to multiple rocks."""
    mask_count = np.zeros((height, width), dtype=np.uint8)
    mask_keys = set(masks_data.files)
    missing: list[str] = []
    area_mismatch: list[str] = []
    outside = 0
    overlap_pixels = 0
    total_mask_pixels = 0

    for i, inst in enumerate(instances):
        key = f"{inst['instance_id']}_mask"
        if key not in mask_keys:
            missing.append(inst["instance_id"])
            continue
        mask = np.asarray(masks_data[key], dtype=bool)
        x0, y0, x1, y1 = map(int, inst["bbox"])
        if mask.shape != (y1 - y0, x1 - x0):
            raise ValueError(
                f"Mask/bbox dimension mismatch for {inst['instance_id']}: "
                f"{mask.shape} vs {(y1-y0, x1-x0)}"
            )
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
            outside += 1
            raise ValueError(f"Mask outside DOM for {inst['instance_id']}: {inst['bbox']}")
        pixels = int(mask.sum())
        total_mask_pixels += pixels
        if pixels != int(inst["area"]):
            area_mismatch.append(inst["instance_id"])
        roi = mask_count[y0:y1, x0:x1]
        overlap_pixels += int(np.count_nonzero(mask & (roi > 0)))
        current = roi[mask].astype(np.uint16) + 1
        roi[mask] = np.minimum(current, 255).astype(np.uint8)
        if (i + 1) % 20_000 == 0:
            LOG.info("Built overlap mask %d/%d", i + 1, len(instances))

    if missing:
        raise ValueError(f"{len(missing)} masks are missing; first IDs: {missing[:5]}")
    if area_mismatch:
        raise ValueError(
            f"{len(area_mismatch)} mask areas disagree with instance metadata; "
            f"first IDs: {area_mismatch[:5]}"
        )
    if int(mask_count.max()) == 255:
        raise ValueError("Mask overlap count saturated at 255; inspect source masks")
    return mask_count, {
        "mask_count": len(instances) - len(missing),
        "total_mask_pixels_with_overlap": total_mask_pixels,
        "pixels_covered_by_multiple_masks": overlap_pixels,
        "masks_outside_dom": outside,
        "area_mismatches": len(area_mismatch),
    }


def _load_points_chunked(paths: list[Path]) -> np.ndarray:
    """Load LAZ coordinates directly into one preallocated float64 array."""
    import laspy

    point_count = 0
    for path in paths:
        with laspy.open(str(path)) as reader:
            point_count += int(reader.header.point_count)
    points = np.empty((point_count, 3), dtype=np.float64)
    cursor = 0
    for path in paths:
        LOG.info("Reading %s", path.name)
        with laspy.open(str(path)) as reader:
            for chunk in reader.chunk_iterator(CHUNK_SIZE):
                n = len(chunk)
                points[cursor:cursor + n, 0] = np.asarray(chunk.x, dtype=np.float64)
                points[cursor:cursor + n, 1] = np.asarray(chunk.y, dtype=np.float64)
                points[cursor:cursor + n, 2] = np.asarray(chunk.z, dtype=np.float64)
                cursor += n
                if cursor % 20_000_000 < n:
                    LOG.info("Loaded %d/%d point-cloud points", cursor, point_count)
    if cursor != point_count:
        raise ValueError(f"Read {cursor} points, expected {point_count}")
    return points


def _pixel_coordinates(points: np.ndarray, inv_transform) -> tuple[np.ndarray, np.ndarray]:
    u = inv_transform.a * points[:, 0] + inv_transform.b * points[:, 1] + inv_transform.c
    v = inv_transform.d * points[:, 0] + inv_transform.e * points[:, 1] + inv_transform.f
    return np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)


def _query_points(
    index: PointCloudGridIndex,
    transform,
    bbox: tuple[int, int, int, int],
    pad_px: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = bbox
    corners = [
        transform * (x0 - pad_px, y0 - pad_px),
        transform * (x1 + pad_px, y0 - pad_px),
        transform * (x0 - pad_px, y1 + pad_px),
        transform * (x1 + pad_px, y1 + pad_px),
    ]
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    ids = index.query_bbox(min(xs), min(ys), max(xs), max(ys))
    if len(ids) == 0:
        return ids, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    points = index.points[ids]
    u, v = _pixel_coordinates(points, ~transform)
    return ids, u, v


def _representative_ground_cells(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    dom_width: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Use P10 elevations in 0.10 m cells to limit point-density weighting."""
    bin_px = max(1, int(round(GROUND_BIN_M / GSD_M)))
    nbin_x = int(math.ceil(dom_width / bin_px))
    bx = np.floor(u / bin_px).astype(np.int64)
    by = np.floor(v / bin_px).astype(np.int64)
    keys = by * nbin_x + bx
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_keys)) + 1]
    ends = np.r_[starts[1:], len(order)]
    rep_u = np.empty(len(starts), dtype=np.float64)
    rep_v = np.empty(len(starts), dtype=np.float64)
    rep_z = np.empty(len(starts), dtype=np.float64)
    counts = np.empty(len(starts), dtype=np.int32)
    keep = np.zeros(len(starts), dtype=bool)
    for j, (start, end) in enumerate(zip(starts, ends)):
        n = int(end - start)
        counts[j] = n
        if n < 3:
            continue
        loc = order[start:end]
        rep_u[j] = float(np.median(u[loc]))
        rep_v[j] = float(np.median(v[loc]))
        rep_z[j] = float(np.percentile(z[loc], 10))
        keep[j] = True
    return rep_u[keep], rep_v[keep], rep_z[keep], counts[keep]


def _fit_local_plane(
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    center_u: float,
    center_v: float,
) -> dict[str, Any] | None:
    if len(z) < MIN_GROUND_CELLS:
        return None
    du = (u - center_u) * GSD_M
    dv = (v - center_v) * GSD_M
    xmat = np.column_stack((np.ones(len(z)), du, dv))

    quadrant = (u >= center_u).astype(np.int8) + 2 * (v >= center_v).astype(np.int8)
    qcounts = np.bincount(quadrant, minlength=4)
    q_nonzero = int(np.count_nonzero(qcounts))
    if q_nonzero < MIN_GROUND_QUADRANTS:
        return None
    if int(np.count_nonzero(qcounts >= MIN_GROUND_CELLS_PER_QUADRANT)) < MIN_GROUND_QUADRANTS:
        return None

    beta = np.linalg.lstsq(xmat, z, rcond=None)[0]
    weights = np.ones(len(z), dtype=np.float64)
    for _ in range(5):
        residual = z - xmat @ beta
        center = float(np.median(residual))
        scale = max(1.4826 * float(np.median(np.abs(residual - center))), 0.001)
        cutoff = 1.345 * scale
        abs_residual = np.abs(residual - center)
        weights = np.ones_like(abs_residual)
        high = abs_residual > cutoff
        weights[high] = cutoff / abs_residual[high]
        wx = xmat * np.sqrt(weights[:, None])
        wz = z * np.sqrt(weights)
        beta = np.linalg.lstsq(wx, wz, rcond=None)[0]

    residual = z - xmat @ beta
    weighted_rmse = float(np.sqrt(np.average(residual**2, weights=weights)))
    dof = max(float(weights.sum()) - 3.0, 1.0)
    sigma2 = max(float(np.sum(weights * residual**2) / dof), 1e-6)
    xtwx = xmat.T @ (weights[:, None] * xmat)
    try:
        covariance = sigma2 * np.linalg.inv(xtwx)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(covariance).all() or np.linalg.cond(xtwx) > 1e8:
        return None
    return {
        "beta": beta,
        "covariance": covariance,
        "rmse_m": weighted_rmse,
        "cell_count": int(len(z)),
        "quadrants": q_nonzero,
        "point_count": int(np.sum(np.maximum(qcounts, 0))),
    }


def _plane_height(beta: np.ndarray, u: np.ndarray, v: np.ndarray,
                  center_u: float, center_v: float) -> np.ndarray:
    du = (u - center_u) * GSD_M
    dv = (v - center_v) * GSD_M
    return beta[0] + beta[1] * du + beta[2] * dv


def _mask_perimeter(mask: np.ndarray) -> float:
    padded = np.pad(np.asarray(mask, dtype=bool), 1, constant_values=False)
    core = padded[1:-1, 1:-1]
    exposed_edges = (
        np.count_nonzero(core & ~padded[:-2, 1:-1])
        + np.count_nonzero(core & ~padded[2:, 1:-1])
        + np.count_nonzero(core & ~padded[1:-1, :-2])
        + np.count_nonzero(core & ~padded[1:-1, 2:])
    )
    return float(exposed_edges * GSD_M)


def _local_ground(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    mask_count: np.ndarray,
    points: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    dom_height: int,
    dom_width: int,
) -> tuple[dict[str, Any] | None, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a robust local ground plane using only unmasked exterior-ring points."""
    x0, y0, x1, y1 = bbox
    outer_px = int(round(RING_OUTER_M / GSD_M))
    inner_px = int(round(RING_INNER_M / GSD_M))
    padded = np.pad(mask, outer_px, constant_values=False)
    distance = ndimage.distance_transform_edt(~padded)
    px = np.floor(u).astype(np.int32)
    py = np.floor(v).astype(np.int32)
    in_dom = (px >= 0) & (px < dom_width) & (py >= 0) & (py < dom_height)
    lx = px - x0 + outer_px
    ly = py - y0 + outer_px
    in_crop = (
        in_dom
        & (lx >= 0) & (lx < distance.shape[1])
        & (ly >= 0) & (ly < distance.shape[0])
    )
    ring = np.zeros(len(u), dtype=bool)
    if in_crop.any():
        ids = np.flatnonzero(in_crop)
        dist = distance[ly[ids], lx[ids]]
        ground_pixel = mask_count[py[ids], px[ids]] == 0
        ring[ids] = ground_pixel & (dist >= inner_px) & (dist <= outer_px)
    ring_ids = np.flatnonzero(ring)
    if len(ring_ids) == 0:
        return None, ring_ids, px, py

    rep_u, rep_v, rep_z, _ = _representative_ground_cells(
        u[ring_ids], v[ring_ids], points[ring_ids, 2], dom_width
    )
    if len(rep_z) < MIN_GROUND_CELLS:
        return None, ring_ids, px, py
    ys, xs = np.where(mask)
    center_u = x0 + float(xs.mean()) + 0.5
    center_v = y0 + float(ys.mean()) + 0.5
    fit = _fit_local_plane(rep_u, rep_v, rep_z, center_u, center_v)
    if fit is not None:
        fit["center_u"] = center_u
        fit["center_v"] = center_v
        fit["ring_points"] = int(len(ring_ids))
    return fit, ring_ids, px, py


def _integrated_ground_u(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    fit: dict[str, Any],
) -> float:
    x0, y0, _, _ = bbox
    yy, xx = np.where(mask)
    n = len(xx)
    center_u = float(fit["center_u"])
    center_v = float(fit["center_v"])
    sum_x = float(np.sum((xx + x0 + 0.5 - center_u) * GSD_M))
    sum_y = float(np.sum((yy + y0 + 0.5 - center_v) * GSD_M))
    area = GSD_M * GSD_M
    sensitivity = np.asarray([n, sum_x, sum_y], dtype=np.float64) * area
    variance = float(sensitivity @ fit["covariance"] @ sensitivity)
    return math.sqrt(max(variance, 0.0))


def _surface_from_mask_points(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    fit: dict[str, Any],
    points: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    unique_inside: np.ndarray,
) -> dict[str, Any] | None:
    """Build the DOM-GSD top surface; fill only small point-sampling gaps by nearest data."""
    x0, y0, _, _ = bbox
    height, width = mask.shape
    area_px = int(mask.sum())
    if area_px == 0 or int(unique_inside.sum()) < MIN_SURFACE_POINTS:
        return None

    inside_ids = np.flatnonzero(unique_inside)
    px = np.floor(u[inside_ids]).astype(np.int32)
    py = np.floor(v[inside_ids]).astype(np.int32)
    local_x = px - x0
    local_y = py - y0
    # The caller has already verified these indices lie inside this mask.
    flat = local_y * width + local_x
    top = np.full(height * width, -np.inf, dtype=np.float32)
    np.maximum.at(top, flat, points[inside_ids, 2].astype(np.float32))
    top = top.reshape(height, width)
    valid_surface = np.isfinite(top) & mask
    coverage = float(valid_surface.sum() / area_px)
    if coverage < MIN_SURFACE_COVERAGE:
        return {
            "coverage": coverage,
            "n_surface_pixels": int(valid_surface.sum()),
            "status": "insufficient_mask_point_coverage",
        }

    nearest = ndimage.distance_transform_edt(~valid_surface, return_distances=False,
                                             return_indices=True)
    filled_top = top.copy()
    missing = mask & ~valid_surface
    filled_top[missing] = top[tuple(axis[missing] for axis in nearest)]

    yy, xx = np.indices(mask.shape, dtype=np.float64)
    abs_u = xx + x0 + 0.5
    abs_v = yy + y0 + 0.5
    base = _plane_height(
        fit["beta"], abs_u, abs_v, fit["center_u"], fit["center_v"]
    )
    heights = np.zeros(mask.shape, dtype=np.float64)
    heights[mask] = np.maximum(filled_top[mask].astype(np.float64) - base[mask], 0.0)
    descriptors = compute_surface_descriptors(heights, mask, GRID_RESOLUTION_M)
    if descriptors is None or descriptors["V_2_5d"] <= 0:
        return {
            "coverage": coverage,
            "n_surface_pixels": int(valid_surface.sum()),
            "status": "no_positive_relief",
        }
    return {
        "coverage": coverage,
        "n_surface_pixels": int(valid_surface.sum()),
        "status": "estimable",
        "height_map": heights,
        "descriptors": descriptors,
    }


def _model_test_uncertainty(path: Path) -> dict[str, float | int]:
    import pandas as pd

    test = pd.read_csv(path)
    residual = (
        (test["V_pred_lgbm"].to_numpy(dtype=np.float64)
         - test["V_true"].to_numpy(dtype=np.float64))
        / test["V_true"].to_numpy(dtype=np.float64)
    )
    return {
        "n": int(len(residual)),
        "mean_relative_residual": float(np.mean(residual)),
        "sd_relative_residual": float(np.std(residual, ddof=1)),
        "rmse_relative_residual": float(np.sqrt(np.mean(residual**2))),
    }


def _write_batch(
    writer: csv.DictWriter,
    rows: list[dict[str, Any]],
    feature_vectors: list[np.ndarray | None],
    model: Any,
    summary: dict[str, Any],
) -> None:
    valid_positions = [i for i, feat in enumerate(feature_vectors) if feat is not None]
    if valid_positions:
        x = np.vstack([feature_vectors[i] for i in valid_positions])
        predictions = np.asarray(model.predict(x), dtype=np.float64)
        if not np.isfinite(predictions).all() or np.any(predictions <= 0):
            raise ValueError("LightGBM returned non-finite or non-positive corrections")
        for pos, prediction in zip(valid_positions, predictions):
            row = rows[pos]
            raw = float(row["V_2_5D_m3"])
            corrected = raw * float(prediction)
            row["correction_ratio"] = float(prediction)
            row["V_est_m3"] = corrected
            row["volume_status"] = "estimable"
            for field in (
                "surface_u_ground_m3",
                "surface_u_vertical_m3",
                "surface_u_boundary_m3",
            ):
                row[field] *= float(prediction)
            fed = float(row["FED_m"])
            size_bin = _size_bin(fed)
            summary["volume_by_size_bin"][size_bin]["n"] += 1
            summary["volume_by_size_bin"][size_bin]["V_2_5D_m3"] += raw
            summary["volume_by_size_bin"][size_bin]["V_est_m3"] += corrected
            summary["uncertainty_terms"]["V_est_m3"].append(corrected)
            summary["uncertainty_terms"]["area_m2"].append(float(row["footprint_area_m2"]))
            summary["uncertainty_terms"]["perimeter_m"].append(float(row["perimeter_m"]))
            summary["uncertainty_terms"]["height_mean_m"].append(float(row["height_mean_m"]))
            summary["uncertainty_terms"]["u_ground_m3"].append(
                float(row["surface_u_ground_m3"])
            )
            summary["uncertainty_terms"]["u_vertical_10mm_m3"].append(
                float(row["surface_u_vertical_m3"])
            )
            summary["uncertainty_terms"]["u_boundary_m3"].append(
                float(row["surface_u_boundary_m3"])
            )

    for row in rows:
        writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})
        summary["gate_status_counts"][str(row["gate_status"])] += 1
        summary["legacy_transition"][f"{row['legacy_bbox_gate']}->{row['gate_status']}"] += 1
        summary["by_size_bin"][str(row["FED_bin"])]["n"] += 1
        summary["by_size_bin"][str(row["FED_bin"])][str(row["gate_status"])] += 1
        if row["volume_status"] == "estimable":
            summary["n_volume_estimable"] += 1
            summary["V_2_5D_total_m3"] += float(row["V_2_5D_m3"])
            summary["V_est_total_m3"] += float(row["V_est_m3"])
        else:
            summary["volume_status_counts"][str(row["volume_status"])] += 1
def _size_bin(fed: float) -> str:
    for label, edge in [
        ("FED<0.1m", 0.1),
        ("0.1-0.2m", 0.2),
        ("0.2-0.5m", 0.5),
        ("0.5-1.0m", 1.0),
    ]:
        if fed < edge:
            return label
    return "FED>=1.0m"


def _old_gate_sets() -> tuple[set[str], set[str]]:
    if LEGACY_METRICS_PATH is not None:
        with _open_text(LEGACY_METRICS_PATH) as stream:
            rows = list(csv.DictReader(stream))
        accepted = {str(row["instance_id"]) for row in rows if row.get("legacy_bbox_gate") == "accepted"}
        rejected = {str(row["instance_id"]) for row in rows if row.get("legacy_bbox_gate") == "rejected"}
        if len(accepted) + len(rejected) != len(rows):
            raise ValueError("Legacy metrics contains missing or invalid legacy_bbox_gate values")
        return accepted, rejected
    accepted = json.loads((OLD_GATE_DIR / "accepted_bbox.json").read_text(encoding="utf-8"))
    rejected = json.loads((OLD_GATE_DIR / "rejected_bbox.json").read_text(encoding="utf-8"))
    return (
        {str(x["instance_id"]) for x in accepted},
        {str(x["instance_id"]) for x in rejected},
    )


def _relative_name(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _digest(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {
        "path": _relative_name(path),
        "size_bytes": int(st.st_size),
        "modified_local": __import__("datetime").datetime.fromtimestamp(st.st_mtime).isoformat(),
    }


def run(output_dir: Path) -> None:
    _validate_inputs()
    if output_dir.exists():
        if any(output_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty output: {output_dir}")
    else:
        output_dir.mkdir(parents=True)

    instances = _load_instances()
    if not instances:
        raise ValueError("Empty 2D instance list")
    ids = [str(x["instance_id"]) for x in instances]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate instance IDs in 2D list")

    with rasterio.open(DOM_PATH) as dom:
        transform = dom.transform
        dom_width, dom_height = dom.width, dom.height
        dom_crs = str(dom.crs)
        if not math.isclose(abs(transform.a), GSD_M, abs_tol=1e-9) or not math.isclose(
            abs(transform.e), GSD_M, abs_tol=1e-9
        ):
            raise ValueError(f"Unexpected DOM resolution: {transform}")

    import lightgbm as lgb

    model = lgb.Booster(model_file=str(MODEL_PATH))
    expected_features = ["H_std_norm", "fill_ratio", "solidity", "compactness"]
    if list(model.feature_name()) != expected_features:
        raise ValueError(
            f"LightGBM feature mismatch: {model.feature_name()} vs {expected_features}"
        )
    test_uncertainty = _model_test_uncertainty(MODEL_TEST_PATH)

    masks_data = np.load(SOURCE_DIR / "rock_masks.npz", allow_pickle=False)
    LOG.info("Building global mask-overlap map for %d instances", len(instances))
    mask_count, mask_audit = _mask_union(
        instances, masks_data, dom_height, dom_width
    )
    old_accepted, old_rejected = _old_gate_sets()
    if old_accepted | old_rejected != set(ids):
        raise ValueError("Legacy gate IDs do not exactly match the frozen 2D inventory")

    LOG.info("Loading aligned point clouds")
    points = _load_points_chunked(LAZ_PATHS)
    if not np.isfinite(points).all():
        raise ValueError("Non-finite point-cloud coordinates detected")
    point_count = len(points)
    LOG.info("Loaded %d points; building %.2f m XY index", point_count, POINT_INDEX_CELL_M)
    pc_index = PointCloudGridIndex(points, cell_size=POINT_INDEX_CELL_M)
    del points

    summary: dict[str, Any] = {
        "method": "mask-interior surface + robust local plane from unmasked exterior points",
        "source_inventory": {
            "n_2d_instances": len(instances),
            "frozen_2d_directory": _relative_name(SOURCE_DIR),
            "dom_crs": dom_crs,
            "dom_width": dom_width,
            "dom_height": dom_height,
            "dom_gsd_m": GSD_M,
            "point_count": point_count,
            "point_cloud_files": [_digest(p) for p in LAZ_PATHS],
            "instances_file": _digest(_instances_path()),
            "masks_file": _digest(SOURCE_DIR / "rock_masks.npz"),
            "dom_file": _digest(DOM_PATH),
            "model_file": _digest(MODEL_PATH),
        },
        "mask_audit": mask_audit,
        "parameters": {
            "FED_gate_boundary_m": FED_GATE_M,
            "small_FED_policy": "retain 2D candidate; do not apply hard 3D gate",
            "large_FED_policy": (
                "reject only if mask-interior P90(relative height) < 0.12 m "
                "AND fraction with relative height >= 0.08 m < 0.20"
            ),
            "mask_height_points": "unique pixel ownership only; points inside final mask",
            "ground_points": (
                "outside the union of all final masks, 0.05--0.50 m from target mask"
            ),
            "ground_surface_model": (
                "P10 elevation per 0.10 m horizontal cell, robust Huber plane fit"
            ),
            "minimum_mask_points_for_large_gate": MIN_GATE_MASK_POINTS,
            "minimum_ground_cells": MIN_GROUND_CELLS,
            "minimum_ground_quadrants": MIN_GROUND_QUADRANTS,
            "minimum_ground_cells_per_quadrant": MIN_GROUND_CELLS_PER_QUADRANT,
            "volume_grid_resolution_m": GRID_RESOLUTION_M,
            "minimum_mask_point_coverage_for_volume": MIN_SURFACE_COVERAGE,
            "missing_surface_cells": "nearest observed mask-interior cell",
            "volume_model": "LightGBM_4feat (scale-recalibrated 10 mm training grid)",
            "volume_model_features": expected_features,
            "excluded_3d_constraint": "no point-count or Z-range hard rejection",
        },
        "uncertainty_model_validation": test_uncertainty,
        "uncertainty_assumptions": {
            "sigma_z_type_b_m": SIGMA_Z_TYPE_B_M,
            "sigma_z_note": (
                "Scenario inherited from the prior budget; not independently confirmed "
                "as OSGB vertical accuracy. Sensitivity at 5, 10, and 20 mm is reported."
            ),
            "sigma_xy_type_b_m": SIGMA_XY_TYPE_B_M,
            "sigma_xy_note": "Assumed half-pixel horizontal standard uncertainty.",
            "local_ground": (
                "Type A-style fit covariance from robust local-plane residuals; "
                "conditional on a planar local-ground model."
            ),
            "model_correction": (
                "External held-out residual from the 69-object test set; common model "
                "uncertainty retained at aggregate level."
            ),
            "not_included": [
                "uncertainty from false-positive or missed 2D detections",
                "unobserved terrain relief beneath each rock",
                "interpolation error for masked surface cells beyond the coverage screen",
                "uncalibrated domain-transfer bias",
            ],
            "coverage_factor": K_COVERAGE,
            "coverage_level": "approximately 95% under a normal approximation",
        },
        "gate_status_counts": Counter(),
        "volume_status_counts": Counter(),
        "legacy_transition": Counter(),
        "by_size_bin": defaultdict(Counter),
        "volume_by_size_bin": defaultdict(lambda: {"n": 0, "V_2_5D_m3": 0.0, "V_est_m3": 0.0}),
        "n_volume_estimable": 0,
        "V_2_5D_total_m3": 0.0,
        "V_est_total_m3": 0.0,
        "uncertainty_terms": {
            "V_est_m3": [],
            "area_m2": [],
            "perimeter_m": [],
            "height_mean_m": [],
            "u_ground_m3": [],
            "u_vertical_10mm_m3": [],
            "u_boundary_m3": [],
        },
    }

    inner_px = int(round(RING_INNER_M / GSD_M))
    outer_px = int(round(RING_OUTER_M / GSD_M))
    writer_path = output_dir / "instance_metrics.csv"
    with writer_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        rows_batch: list[dict[str, Any]] = []
        features_batch: list[np.ndarray | None] = []

        for i, inst in enumerate(instances):
            instance_id = str(inst["instance_id"])
            bbox = tuple(map(int, inst["bbox"]))
            x0, y0, x1, y1 = bbox
            mask = np.asarray(masks_data[f"{instance_id}_mask"], dtype=bool)
            area_px = int(mask.sum())
            fed = 2.0 * math.sqrt(area_px * GSD_M**2 / math.pi)
            legacy = "accepted" if instance_id in old_accepted else "rejected"
            query_ids, u, v = _query_points(
                pc_index, transform, bbox, outer_px
            )
            query_points = pc_index.points[query_ids]
            px = np.floor(u).astype(np.int32)
            py = np.floor(v).astype(np.int32)
            in_dom = (
                (px >= 0) & (px < dom_width) & (py >= 0) & (py < dom_height)
            )
            in_bbox = (
                in_dom & (px >= x0) & (px < x1) & (py >= y0) & (py < y1)
            )
            own_mask = np.zeros(len(query_ids), dtype=bool)
            candidate = np.flatnonzero(in_bbox)
            if len(candidate):
                own_mask[candidate] = mask[
                    py[candidate] - y0, px[candidate] - x0
                ]
            unambiguous = np.zeros(len(query_ids), dtype=bool)
            candidate = np.flatnonzero(in_dom)
            if len(candidate):
                unambiguous[candidate] = (
                    mask_count[py[candidate], px[candidate]] == 1
                )
            inside = own_mask & unambiguous
            n_mask_points = int(inside.sum())
            unique_pixel_count = (
                int(np.unique((py[inside] - y0) * (x1 - x0) + (px[inside] - x0)).size)
                if n_mask_points else 0
            )
            pixel_coverage = unique_pixel_count / max(area_px, 1)

            fit, ring_ids, _, _ = _local_ground(
                mask,
                bbox,
                mask_count,
                query_points,
                u,
                v,
                dom_height,
                dom_width,
            )
            p50 = p90 = elevated_ratio = math.nan
            ground_rmse = ground_u_raw = math.nan
            n_ground_points = int(len(ring_ids))
            n_ground_cells = 0
            ground_quadrants = 0
            gate_applied = fed >= FED_GATE_M
            if fit is not None:
                n_ground_cells = int(fit["cell_count"])
                ground_quadrants = int(fit["quadrants"])
                ground_rmse = float(fit["rmse_m"])
                if n_mask_points:
                    heights = query_points[inside, 2] - _plane_height(
                        fit["beta"], u[inside], v[inside],
                        fit["center_u"], fit["center_v"]
                    )
                    positive = np.maximum(heights, 0.0)
                    p50 = float(np.percentile(positive, 50))
                    p90 = float(np.percentile(positive, 90))
                    elevated_ratio = float(np.mean(heights >= ELEVATED_HEIGHT_M))
                ground_u_raw = _integrated_ground_u(mask, bbox, fit)

            if not gate_applied:
                gate_status = "small_retained_not_gated"
            elif fit is None or n_mask_points < MIN_GATE_MASK_POINTS:
                gate_status = "large_retained_unresolved"
            elif p90 < GATE_P90_M and elevated_ratio < GATE_ELEVATED_RATIO:
                gate_status = "large_rejected_ground_like"
            else:
                gate_status = "large_retained_3d_supported"

            row: dict[str, Any] = {
                "instance_id": instance_id,
                "scale_level": inst.get("scale_level", ""),
                "confidence": float(inst.get("confidence", math.nan)),
                "area_px": area_px,
                "FED_m": fed,
                "FED_bin": _size_bin(fed),
                "legacy_bbox_gate": legacy,
                "gate_status": gate_status,
                "gate_applied": bool(gate_applied),
                "mask_point_count": n_mask_points,
                "mask_pixel_coverage": pixel_coverage,
                "ground_point_count": n_ground_points,
                "ground_cell_count": n_ground_cells,
                "ground_quadrant_count": ground_quadrants,
                "ground_plane_rmse_m": ground_rmse,
                "ground_prediction_u_m": (
                    ground_u_raw / max(area_px * GSD_M**2, 1e-12)
                    if np.isfinite(ground_u_raw) else math.nan
                ),
                "p50_relative_height_m": p50,
                "p90_relative_height_m": p90,
                "elevated_ratio": elevated_ratio,
                "volume_status": "not_processed",
                "V_2_5D_m3": math.nan,
                "correction_ratio": math.nan,
                "V_est_m3": math.nan,
                "footprint_area_m2": area_px * GSD_M**2,
                "perimeter_m": _mask_perimeter(mask) if area_px else 0.0,
                "height_mean_m": math.nan,
                "height_max_m": math.nan,
                "surface_u_ground_m3": math.nan,
                "surface_u_vertical_m3": math.nan,
                "surface_u_boundary_m3": math.nan,
            }
            feature_vector = None

            if gate_status == "large_rejected_ground_like":
                row["volume_status"] = "excluded_by_ground_gate"
            elif fit is None:
                row["volume_status"] = "no_valid_local_ground"
            else:
                unique_inside = inside
                surface = _surface_from_mask_points(
                    mask, bbox, fit, query_points, u, v, unique_inside
                )
                if surface is None:
                    row["volume_status"] = "insufficient_mask_surface_points"
                elif surface["status"] != "estimable":
                    row["volume_status"] = str(surface["status"])
                else:
                    desc = surface["descriptors"]
                    if not np.isfinite(desc["V_2_5d"]) or desc["V_2_5d"] <= 0:
                        row["volume_status"] = "no_positive_relief"
                    else:
                        feats_all = extract_features(desc)
                        feature_map = dict(zip(FEATURE_NAMES, feats_all.tolist()))
                        feature_vector = np.asarray(
                            [feature_map[name] for name in expected_features],
                            dtype=np.float64,
                        )
                        raw_volume = float(desc["V_2_5d"])
                        area_m2 = float(desc["A"])
                        mean_h = float(desc["H_mean"])
                        # Use the physical four-connected mask-edge perimeter for
                        # uncertainty; the descriptor perimeter intentionally keeps
                        # the training pipeline's boundary-cell convention.
                        perimeter = float(_mask_perimeter(mask))
                        row["volume_status"] = "pending_model"
                        row["V_2_5D_m3"] = raw_volume
                        row["footprint_area_m2"] = area_m2
                        row["height_mean_m"] = mean_h
                        row["height_max_m"] = float(desc["H"])
                        row["perimeter_m"] = perimeter
                        row["surface_u_ground_m3"] = (
                            ground_u_raw if np.isfinite(ground_u_raw) else 0.0
                        )
                        row["surface_u_vertical_m3"] = area_m2 * SIGMA_Z_TYPE_B_M
                        row["surface_u_boundary_m3"] = (
                            mean_h * perimeter * SIGMA_XY_TYPE_B_M
                        )

            rows_batch.append(row)
            features_batch.append(feature_vector)
            if len(rows_batch) >= 2000 or i == len(instances) - 1:
                _write_batch(writer, rows_batch, features_batch, model, summary)
                rows_batch.clear()
                features_batch.clear()
                stream.flush()
            if (i + 1) % 1000 == 0 or i == len(instances) - 1:
                LOG.info("Processed %d/%d instances", i + 1, len(instances))

    summary["gate_status_counts"] = dict(summary["gate_status_counts"])
    summary["volume_status_counts"] = dict(summary["volume_status_counts"])
    summary["legacy_transition"] = dict(summary["legacy_transition"])
    summary["by_size_bin"] = {
        key: dict(value) for key, value in summary["by_size_bin"].items()
    }
    summary["volume_by_size_bin"] = {
        key: value for key, value in summary["volume_by_size_bin"].items()
    }
    terms = summary.pop("uncertainty_terms")
    v = np.asarray(terms["V_est_m3"], dtype=np.float64)
    u_ground = np.asarray(terms["u_ground_m3"], dtype=np.float64)
    u_vertical_10 = np.asarray(terms["u_vertical_10mm_m3"], dtype=np.float64)
    u_boundary = np.asarray(terms["u_boundary_m3"], dtype=np.float64)
    total_v = float(v.sum()) if len(v) else 0.0
    model_sd = float(test_uncertainty["sd_relative_residual"])
    model_rmse = float(test_uncertainty["rmse_relative_residual"])
    # Per-record correction ratios are already applied to the geometric components
    # in the CSV. Convert the saved 10 mm term to the requested sensitivity levels.
    u_vertical_10_total_ind = float(np.sqrt(np.sum(u_vertical_10**2)))
    u_vertical_10_total_corr = float(np.sum(u_vertical_10))
    u_ground_ind = float(np.sqrt(np.sum(u_ground**2)))
    u_ground_corr = float(np.sum(u_ground))
    u_boundary_ind = float(np.sqrt(np.sum(u_boundary**2)))
    u_boundary_corr = float(np.sum(u_boundary))
    u_model_total_rmse = model_rmse * total_v

    uncertainty_scenarios: dict[str, Any] = {}
    for sigma_z in (0.005, SIGMA_Z_TYPE_B_M, 0.020):
        multiplier = sigma_z / SIGMA_Z_TYPE_B_M
        uz_ind = u_vertical_10_total_ind * multiplier
        uz_corr = u_vertical_10_total_corr * multiplier
        uc_ind = math.sqrt(
            uz_ind**2 + u_ground_ind**2 + u_boundary_ind**2 + u_model_total_rmse**2
        )
        uc_corr = math.sqrt(
            uz_corr**2 + u_ground_corr**2 + u_boundary_corr**2 + u_model_total_rmse**2
        )
        label = f"sigma_z_{int(round(sigma_z*1000))}mm"
        uncertainty_scenarios[label] = {
            "sigma_z_type_b_m": sigma_z,
            "model_residual_sd_relative": model_sd,
            "model_residual_rmse_relative": model_rmse,
            "components_independent_between_objects_m3": {
                "vertical_type_b": uz_ind,
                "local_ground_fit": u_ground_ind,
                "mask_boundary_type_b": u_boundary_ind,
                "shape_model_external_test": u_model_total_rmse,
            },
            "components_fully_correlated_between_objects_m3": {
                "vertical_type_b": uz_corr,
                "local_ground_fit": u_ground_corr,
                "mask_boundary_type_b": u_boundary_corr,
                "shape_model_external_test": u_model_total_rmse,
            },
            "independent_scenario": {
                "u_c_m3": uc_ind,
                "u_c_relative": uc_ind / total_v if total_v else None,
                "U_k2_m3": K_COVERAGE * uc_ind,
                "U_k2_relative": K_COVERAGE * uc_ind / total_v if total_v else None,
            },
            "fully_correlated_geometry_scenario": {
                "u_c_m3": uc_corr,
                "u_c_relative": uc_corr / total_v if total_v else None,
                "U_k2_m3": K_COVERAGE * uc_corr,
                "U_k2_relative": K_COVERAGE * uc_corr / total_v if total_v else None,
            },
        }
    summary["uncertainty"] = {
        "primary_sigma_z_scenario": "sigma_z_10mm",
        "scenarios": uncertainty_scenarios,
        "interpretation": (
            "Conditional uncertainty for volume-estimable retained candidates; "
            "independent and fully correlated between-object geometry scenarios "
            "are both shown because spatial covariance is not measured."
        ),
    }
    summary["overall"] = {
        "n_2d_candidates": len(instances),
        "n_small_FED_exempt": int(sum(
            1 for x in instances
            if 2.0 * math.sqrt(max(int(x["area"]), 1) * GSD_M**2 / math.pi) < FED_GATE_M
        )),
        "n_large_FED_gated": int(sum(
            1 for x in instances
            if 2.0 * math.sqrt(max(int(x["area"]), 1) * GSD_M**2 / math.pi) >= FED_GATE_M
        )),
        "n_volume_estimable": int(summary["n_volume_estimable"]),
        "volume_completion_rate_of_2d_candidates": (
            float(summary["n_volume_estimable"] / len(instances)) if instances else 0.0
        ),
        "sum_V_2_5D_m3": float(summary["V_2_5D_total_m3"]),
        "sum_V_est_m3": float(summary["V_est_total_m3"]),
    }
    summary.pop("n_volume_estimable", None)
    summary.pop("V_2_5D_total_m3", None)
    summary.pop("V_est_total_m3", None)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    LOG.info("Saved %s", output_dir)
    LOG.info("Overall: %s", json.dumps(summary["overall"], ensure_ascii=False))


def main() -> None:
    global SOURCE_DIR, MODEL_PATH, MODEL_TEST_PATH, LEGACY_METRICS_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory-dir",
        type=Path,
        default=SOURCE_DIR,
        help="Directory containing rock_instances.json[.gz] and rock_masks.npz.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="Four-feature LightGBM model. Defaults to the bundled baseline model.",
    )
    parser.add_argument(
        "--model-test",
        type=Path,
        default=MODEL_TEST_PATH,
        help="Matching held-out prediction CSV used for the conditional uncertainty term.",
    )
    parser.add_argument(
        "--legacy-metrics",
        type=Path,
        default=None,
        help="CSV or CSV.GZ with instance_id and legacy_bbox_gate, used to recover the comparison labels.",
    )
    args = parser.parse_args()
    SOURCE_DIR = args.inventory_dir.resolve()
    MODEL_PATH = args.model.resolve()
    MODEL_TEST_PATH = args.model_test.resolve()
    LEGACY_METRICS_PATH = args.legacy_metrics.resolve() if args.legacy_metrics else None
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    run(args.output_dir.resolve())


if __name__ == "__main__":
    main()
