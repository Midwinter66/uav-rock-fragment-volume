"""Check the compact result snapshot shipped with the release candidate.

This is an evidence check, not a full DOM/point-cloud rerun. It uses only the
standard library so that a reviewer can inspect the released summaries before
installing the scientific-computing stack.
"""

from __future__ import annotations

import csv
from collections import Counter
import hashlib
import json
import math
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
    check("evaluation configurations", len(rows), 2)
    check("single-scale prediction count", int(rows[0]["pred"]), 1472)
    check("multiscale prediction count", int(rows[1]["pred"]), 4427)
    check("multiscale recall", round(float(rows[1]["recall"]), 3), 0.968)

    def read_csv(path):
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    paired = read_csv(overall_path.parent / "paired_instance_analysis_formal_operating.csv")
    check("references",len(paired),888)
    common = [r for r in paired if r["recovery_type"]=="A_both"]
    check("common matches",len(common),839)
    check("unique reference identifiers", len({(r["image_id"], r["gt_id"]) for r in paired}), 888)
    check("paired categories", dict(Counter(r["recovery_type"] for r in paired)),
          {"A_both":839, "B_multi_recovered":21, "C_single_lost":15, "D_both_missed":13})
    summary = load_json("results/reference_annotation_evaluation/experiment_report_formal_operating.json")
    check("native evaluation grid", summary["evaluation_grid_px"], [1024, 1024])
    for r in paired:
        s = r["single_detected"] == "True"
        m = r["multi_detected"] == "True"
        expected = {(True, True):"A_both", (False, True):"B_multi_recovered",
                    (True, False):"C_single_lost", (False, False):"D_both_missed"}[(s, m)]
        if r["recovery_type"] != expected:
            raise AssertionError("inconsistent paired detection category")
    for key in ("single", "multi"):
        val = sum(float(r[key+"_iou"]) for r in common)/len(common)
        check(key+" exact common IoU", math.isclose(val,summary["paired_summary"][key+"_mean_iou"],abs_tol=1e-12), True)
    for g in read_csv(overall_path.parent / "fed_group_metrics_formal_operating.csv"):
        group = [r for r in paired if r["fed_group"]==g["fed_group"]]
        check("FED group "+g["fed_group"], [len(group),sum(r["single_detected"]=="True" for r in group),sum(r["multi_detected"]=="True" for r in group)],
              [int(g["gt"]),int(g["tp_single"]),int(g["tp_multi"])])
    for index, region in enumerate(summary["paired_summary"]["per_subarea"],1):
        subset=[r for r in paired if r["image_id"]==region["image_id"] and r["recovery_type"]=="A_both"]
        check("subarea "+str(index)+" common count",len(subset),region["n_both"])
        for key in ("single","multi"):
            val=sum(float(r[key+"_iou"]) for r in subset)/len(subset)
            check("subarea "+str(index)+" "+key+" mean IoU",math.isclose(val,region[key+"_mean_iou"],abs_tol=1e-12),True)
    manifest=ROOT/"repro_data/SHA256SUMS.txt"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            expected, path=line.split("  ",1)
            check("input checksum "+path,hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),expected)
    inventory = ROOT / "repro_data/site_inventory"
    for line in (inventory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, path = line.split("  ", 1)
        check("inventory checksum " + path, hashlib.sha256((inventory / path).read_bytes()).hexdigest(), expected)
    for i,(key,n,mean) in enumerate([("single",854,.805),("multi",860,.842)]):
        check(key+" hits",sum(r[key+"_detected"]=="True" for r in paired),n)
        check(key+" recall",round(float(rows[i]["recall"]),6),round(n/888,6))
        check(key+" IoU",round(sum(float(r[key+"_iou"]) for r in common)/839,3),mean)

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
    print("This snapshot check does not repeat network inference or raw surface reconstruction. Run calibration replay separately for the bundled derived inputs.")


if __name__ == "__main__":
    main()
