"""Replay the two CT reference-plane calibrations on the frozen site features."""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


FEATURES = ["H_std_norm", "fill_ratio", "solidity", "compactness"]
TRAINING_SHIFTS = [0, 10, 20, 30]
MODEL_PARAMS = {
    "objective": "regression",
    "metric": "mae",
    "num_leaves": 12,
    "learning_rate": 0.02,
    "verbosity": -1,
    "subsample": 0.9,
    "subsample_freq": 1,
    "bagging_freq": 1,
    "colsample_bytree": 0.9,
    "min_child_samples": 8,
    "reg_alpha": 0.2,
    "reg_lambda": 0.5,
    "min_gain_to_split": 0.0001,
    "seed": 42,
    "feature_fraction_seed": 42,
    "bagging_seed": 42,
    "data_random_seed": 42,
    "num_threads": 1,
}


def load_ct_records(path: Path) -> pd.DataFrame:
    records = pd.read_csv(path, float_precision="round_trip")
    # All shifted records for an individual rock must stay in its original split.
    assert records.groupby("sample_id").split.nunique().max() == 1
    assert not records.duplicated(["sample_id", "pct"]).any()
    expected = {"train": 326, "validation": 70, "test": 69}
    assert records.groupby("split").sample_id.nunique().to_dict() == expected
    np.testing.assert_allclose(records.target, records.true / records.raw)
    return records


def fit_shift_model(records: pd.DataFrame):
    train = records[(records.split == "train") & records.pct.isin(TRAINING_SHIFTS)]
    valid = records[(records.split == "validation") & records.pct.isin(TRAINING_SHIFTS)]
    assert len(train) == 1304 and len(valid) == 280

    train_set = lgb.Dataset(train[FEATURES], label=train.target)
    valid_set = lgb.Dataset(valid[FEATURES], label=valid.target, reference=train_set)
    model = lgb.train(
        MODEL_PARAMS,
        train_set,
        num_boost_round=500,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model, train[train.pct == 0].target.mean(), train.target.mean()


def ct_sensitivity(records, baseline, shifted, constant, shifted_constant):
    results = []
    for shift, test in records[records.split == "test"].groupby("pct"):
        assert len(test) == 69
        predictions = [
            ("constant", constant),
            ("perturbed_constant", shifted_constant),
            ("baseline", baseline.predict(test[FEATURES])),
            ("perturbed", shifted.predict(test[FEATURES])),
        ]
        row = {"shift_pct": int(shift)}
        for name, ratio in predictions:
            row[name + "_MAPE_pct"] = (100 * abs(ratio / test.target - 1)).mean()
            row[name + "_bias_pct"] = 100 * ((ratio * test.raw).sum() / test.true.sum() - 1)
        results.append(row)
    return pd.DataFrame(results)


def site_distributions(path: Path, baseline, shifted):
    site = pd.read_csv(path, float_precision="round_trip").sort_values("FED_m")
    assert len(site) == site.instance_id.nunique() == 69433
    site["raw"] = site.V_replay
    site["baseline"] = baseline.predict(site[FEATURES]) * site.raw
    site["perturbed"] = shifted.predict(site[FEATURES]) * site.raw
    np.testing.assert_allclose(site.baseline, site.V_est_m3, rtol=1e-8, atol=1e-10)

    volumes = site.groupby("FED_m")[["raw", "baseline", "perturbed"]].sum()
    cdf = volumes.cumsum() / volumes.sum()
    stats = []
    for scheme in volumes:
        p50, p80 = cdf.index[cdf[scheme].searchsorted([0.5, 0.8])]
        stats.append({
            "scheme": scheme,
            "n": len(site),
            "m3": volumes[scheme].sum(),
            "P50_m": p50,
            "P80_m": p80,
        })
    pairs = [("raw", "baseline"), ("baseline", "perturbed"), ("raw", "perturbed")]
    gaps = [
        {"first": first, "second": second, "max_gap_pp": 100 * (cdf[first] - cdf[second]).abs().max()}
        for first, second in pairs
    ]
    return pd.DataFrame(stats), pd.DataFrame(gaps)


def run(planes: Path, site: Path, baseline: Path, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}")
    records = load_ct_records(planes)
    shift_model, constant, shift_constant = fit_shift_model(records)
    base_model = lgb.Booster(model_file=str(baseline))
    assert base_model.feature_name() == shift_model.feature_name() == FEATURES

    results = ct_sensitivity(records, base_model, shift_model, constant, shift_constant)
    stats, gaps = site_distributions(site, base_model, shift_model)
    out.mkdir(parents=True, exist_ok=True)
    shift_model.save_model(str(out / "perturbed.txt"))
    results.to_csv(out / "ct_sensitivity.csv", index=False)
    stats.to_csv(out / "site_scenarios.csv", index=False)
    gaps.to_csv(out / "cdf_gaps.csv", index=False)

    print("Best iteration", shift_model.best_iteration)
    print(stats.to_string(index=False))
    print(gaps.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["planes", "site", "baseline", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
