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
    check("single-scale prediction count", int(rows[0]["pred"]), 1472)
    check("multiscale prediction count", int(rows[1]["pred"]), 4427)
    check("multiscale recall", round(float(rows[1]["recall"]), 3), 0.970)

    def read_csv(path):
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    paired = read_csv(overall_path.parent / "paired_instance_analysis_formal_operating.csv")
    check("references",len(paired),888)
    common = [r for r in paired if r["recovery_type"]=="A_both"]
    check("common matches",len(common),841)
    for i,(key,n,mean) in enumerate([("single",855,.806),("multi",861,.843)]):
        check(key+" hits",sum(r[key+"_detected"]=="True" for r in paired),n)
        check(key+" recall",round(float(rows[i]["recall"]),6),round(n/888,6))
        check(key+" IoU",round(sum(float(r[key+"_iou"]) for r in common)/841,3),mean)

    folder = ROOT / "results/calibration_sensitivity"
    site = read_csv(folder/"site_scenarios.csv")
    check("Table 2", [(r["scheme"],int(r["n"]),round(float(r["m3"]),2),
                       round(float(r["P50_m"]),4),round(float(r["P80_m"]),4)) for r in site],
          [("raw",69433,1512.12,.9431,1.4916),("baseline",69433,1035.90,.9452,1.4916),
           ("perturbed",69433,1580.49,.9468,1.4964)])
    check("S4 perturbed MAPE",[round(float(r["perturbed_MAPE_pct"]),2)
          for r in read_csv(folder/"ct_sensitivity.csv")],[18.19,9.45,7.78,7.56,9.0,11.84])
    check("S5 coverage",[round(100*int(r["n"])/69433,2)
          for r in read_csv(folder/"shift_coverage.csv") if r["feature"]=="all"],[24.74,43.51])
    bins=read_csv(folder/"fed_bins.csv")
    check("S6 count",sum(int(b["n"]) for b in bins),69433)
    for key,expected in [("old_m3",1035.90),("new_m3",1580.49)]:
        check("S6 "+key,round(sum(float(b[key]) for b in bins),2),expected)
    check("CDF gaps (pp)",[round(float(r["max_gap_pp"]),3)
          for r in read_csv(folder/"cdf_gaps.csv")],[.149,.336,.438])
    check("S7 baseline reduction",sorted(round(float(r["drop_pct"]),2)
          for r in read_csv(folder/"overlap_summary.csv") if r["model"]=="original"
          and r["policy"] in ("confidence","equal")),[1.61,1.77])

    print("\nSnapshot verification passed.")
    print("This check does not prove that restricted raw inputs or model weights are publicly rerunnable.")


if __name__ == "__main__":
    main()
