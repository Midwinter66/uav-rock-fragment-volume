"""Apply a newly calibrated 4-feature LightGBM model to saved mine features.

This reuses the frozen 2D inventory, 3D gate, 2.5D surfaces, and feature rows.
Only the correction model prediction is replaced; no point-cloud or mask
processing is repeated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


FEATURES = ["H_std_norm", "fill_ratio", "solidity", "compactness"]
BIN_EDGES = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, math.inf)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def weighted_quantile(diameter: np.ndarray, volume: np.ndarray, q: float) -> float:
    order = np.argsort(diameter, kind="mergesort")
    d = np.asarray(diameter, dtype=np.float64)[order]
    v = np.asarray(volume, dtype=np.float64)[order]
    return float(d[np.searchsorted(np.cumsum(v), q * v.sum(), side="left")])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gate-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scale-factor", type=float, required=True)
    args = parser.parse_args()

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    for path in (args.source_csv, args.model, args.gate_summary):
        if not path.is_file():
            raise FileNotFoundError(path)

    df = pd.read_csv(args.source_csv)
    required = {"rock_id", "stratum", "equivalent_diameter_m", "status", "V_2_5D_m3", *FEATURES}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df["rock_id"].duplicated().any():
        raise ValueError("Input census contains duplicate rock IDs")

    model = lgb.Booster(model_file=str(args.model))
    if list(model.feature_name()) != FEATURES:
        raise ValueError(f"Model feature order mismatch: {model.feature_name()}")

    passed = df["status"].eq("PASS")
    x = df.loc[passed, FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite feature detected in a successful census row")
    y_pred = model.predict(x)
    if not np.isfinite(y_pred).all() or np.any(y_pred <= 0):
        raise ValueError("The new model produced non-finite or non-positive correction ratios")
    df.loc[passed, "y_pred_lgbm4"] = y_pred
    df.loc[passed, "V_pred_lgbm4_m3"] = df.loc[passed, "V_2_5D_m3"].to_numpy() * y_pred

    # Numerical identities and fixed-inventory checks.
    if not np.allclose(
        df.loc[passed, "V_pred_lgbm4_m3"].to_numpy(),
        df.loc[passed, "V_2_5D_m3"].to_numpy() * df.loc[passed, "y_pred_lgbm4"].to_numpy(),
        rtol=1e-12,
        atol=1e-15,
    ):
        raise ValueError("Corrected-volume identity failed")

    gate = json.loads(args.gate_summary.read_text(encoding="utf-8"))
    ok = df.loc[passed].copy()
    diameter = ok["equivalent_diameter_m"].to_numpy(dtype=np.float64)
    volume = ok["V_pred_lgbm4_m3"].to_numpy(dtype=np.float64)
    raw_25d = ok["V_2_5D_m3"].to_numpy(dtype=np.float64)
    if len(ok) == 0 or not np.isfinite(volume).all() or np.any(volume <= 0):
        raise ValueError("No valid positive-volume census records")

    total_volume = float(volume.sum())
    total_25d = float(raw_25d.sum())
    strata = []
    for stratum, group in df.groupby("stratum", sort=True):
        success = group.loc[group["status"].eq("PASS")]
        strata.append({
            "stratum": str(stratum),
            "population": int(len(group)),
            "success": int(len(success)),
            "completion_rate": float(len(success) / len(group)),
            "sum_V_pred_m3": float(success["V_pred_lgbm4_m3"].sum()),
        })

    bins = []
    for low, high in BIN_EDGES:
        mask = df["equivalent_diameter_m"].ge(low) & df["status"].eq("PASS")
        if math.isfinite(high):
            mask &= df["equivalent_diameter_m"].lt(high)
            label = f"[{low},{high})"
        else:
            label = ">=2.0"
        part = df.loc[mask]
        bin_volume = float(part["V_pred_lgbm4_m3"].sum())
        bins.append({
            "interval_m": label,
            "records": int(len(part)),
            "sum_V_pred_m3": bin_volume,
            "volume_fraction": bin_volume / total_volume,
        })

    gate_total = int(gate["total"])
    n_accepted = int(gate["accepted"])
    n_rejected = int(gate["rejected"])
    if len(df) != n_accepted or n_accepted + n_rejected != gate_total:
        raise ValueError("Volume census does not balance with the frozen 3D-gate summary")

    all_diameters = np.sort(df["equivalent_diameter_m"].to_numpy(dtype=np.float64))
    stratum_edges = [
        float(all_diameters[int(round((len(all_diameters) - 1) * q))])
        for q in (0.10, 0.25, 0.50, 0.75, 0.90)
    ]
    summary = {
        "model": "LightGBM_4feat",
        "iou_floor": 0.30,
        "gate_pointset": "bbox",
        "scale_factor": args.scale_factor,
        "overall": {
            "n_2d": gate_total,
            "n_accepted_3d": n_accepted,
            "n_rejected_3d": n_rejected,
            "acceptance_rate": n_accepted / max(gate_total, 1),
            "n_volume_ok": int(passed.sum()),
            "n_volume_fail": int((~passed).sum()),
            "completion_rate": float(passed.mean()),
            "sum_V_2_5D_m3": total_25d,
            "sum_V_pred_m3": total_volume,
            "aggregate_ratio": total_volume / total_25d,
        },
        "strata": strata,
        "bins": bins,
        "diameter_distribution": {
            "count_weighted_P50_m": float(np.percentile(diameter, 50)),
            "count_weighted_P80_m": float(np.percentile(diameter, 80)),
            "volume_weighted_P50_m": weighted_quantile(diameter, volume, 0.5),
            "volume_weighted_P80_m": weighted_quantile(diameter, volume, 0.8),
            "median_FED_m": float(np.median(diameter)),
        },
        "stratum_edges_m": stratum_edges,
        "recalibration": {
            "source_volume_csv": str(args.source_csv),
            "new_model": str(args.model),
            "features_reused_without_recomputation": FEATURES,
            "gate_and_surface_records_reused": True,
            "source_volume_csv_sha256": sha256(args.source_csv),
            "model_sha256": sha256(args.model),
            "gate_summary_sha256": sha256(args.gate_summary),
        },
    }

    args.output_dir.mkdir(parents=True)
    df.to_csv(args.output_dir / "results.csv", index=False, encoding="utf-8-sig")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"] | summary["diameter_distribution"], indent=2))


if __name__ == "__main__":
    main()
