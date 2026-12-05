"""Check the compact result snapshot shipped with the release candidate.

This is an evidence check, not a full DOM/point-cloud rerun. It uses only the
standard library so that a reviewer can inspect the released summaries before
installing the scientific-computing stack.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_json(relative: str) -> dict:
    with (ROOT / relative).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def check(label: str, actual, expected) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")
    print(f"OK  {label}: {actual}")


def main() -> None:
    dom = load_json("results/site_volume_results.json")
    ct = load_json("results/ct_correction_metrics.json")

    check("final 2D candidates", dom["overall"]["n_2d_candidates"], 113082)
    check("volume-estimable objects", dom["overall"]["n_volume_estimable"], 69433)
    check("raw 2.5D volume", round(dom["overall"]["sum_V_2_5D_m3"], 2), 1512.12)
    check("corrected conditional volume", round(dom["overall"]["sum_V_est_m3"], 2), 1035.90)
    check("external CT test count", ct["split_counts"]["test"], 69)
    check(
        "LightGBM held-out MAPE",
        round(ct["results"]["LightGBM_4feat"]["ratio_metrics"]["mape"], 2),
        6.08,
    )
    check(
        "fully correlated k=2 uncertainty",
        round(dom["uncertainty"]["scenarios"]["sigma_z_10mm"]["fully_correlated_geometry_scenario"]["U_k2_m3"], 2),
        210.52,
    )

    overall_path = ROOT / "results/reference_annotation_evaluation/overall_metrics_formal_operating_fixed.csv"
    with overall_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check("888 evaluation rows", len(rows), 2)
    check("single-scale prediction count", int(rows[0]["pred"]), 1459)
    check("multiscale prediction count", int(rows[1]["pred"]), 3978)
    check("multiscale recall", round(float(rows[1]["recall"]), 3), 0.968)

    print("\nSnapshot verification passed.")
    print("This check does not prove that restricted raw inputs or model weights are publicly rerunnable.")


if __name__ == "__main__":
    main()
