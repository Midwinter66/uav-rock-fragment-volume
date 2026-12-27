"""Export the unshifted CT features and the recorded rock-level split."""
from pathlib import Path
import argparse
import json

import pandas as pd


def export_training_records(planes: Path, out: Path) -> None:
    records = pd.read_csv(planes, float_precision="round_trip")
    baseline = records.loc[records.pct == 0].copy()
    assert len(baseline) == baseline.sample_id.nunique() == 465
    expected = {"train": 326, "validation": 70, "test": 69}
    assert baseline.groupby("split").sample_id.nunique().to_dict() == expected
    baseline["dataset_id"] = baseline.sample_id.str[:3]
    assert set(baseline.dataset_id) == {"T01", "L01"}
    baseline = baseline.rename(columns={"target": "y_ratio", "true": "V_true", "raw": "V_2_5D"})
    split = {name: baseline.loc[baseline.split == name, "sample_id"].tolist() for name in expected}
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    baseline.to_csv(out / "samples.csv", index=False)
    (out / "splits.json").write_text(json.dumps(split, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--planes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export_training_records(args.planes, args.out)
