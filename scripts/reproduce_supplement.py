"""Recalculate Tables S5-S6 and the duplicate cell count in S7 from deposited records."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.spatial import ConvexHull

def run(root: Path, shifted_model: Path, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    ref = root / 'results/calibration_sensitivity'
    features = ['H_std_norm','fill_ratio','solidity','compactness']
    site = pd.read_csv(root/'repro_data/calibration/site_features.csv.gz',float_precision='round_trip').sort_values('FED_m')
    ct = pd.read_csv(root/'repro_data/calibration/planes465.csv.gz',float_precision='round_trip')
    train = ct.query("split == 'train' and pct in [0,10,20,30]")
    assert len(site)==site.instance_id.nunique()==69433 and len(train)==1304
    models = {
        'original': lgb.Booster(model_file=str(root/'repro_data/calibration/lightgbm_4feat_model.txt')),
        'augmented': lgb.Booster(model_file=str(shifted_model))
    }
    x = site[features]
    cov = []
    for name,model in models.items():
        t = train.loc[train.pct==0,features] if name=='original' else train[features]
        site[name] = model.predict(x,num_threads=1)
        v = site[name+'_v'] = site[name]*site.V_replay
        inside = (x>=t.min()) & (x<=t.max())
        site[name+'_in'] = inside.all(axis=1)
        eq = ConvexHull(t.values).equations
        hull = np.concatenate([np.max(chunk @ eq[:,:4].T+eq[:,4],axis=1)<=1e-10 for chunk in np.array_split(x.values,200)])
        for feature,b in list(inside.items())+[('all',inside.all(axis=1)),('hull',hull)]:
            cov.append([name,feature,b.sum(),100*b.mean(),100*v[b].sum()/v.sum(),100*site.V_est_m3[b].sum()/site.V_est_m3.sum()])
    np.testing.assert_allclose(site.original_v,site.V_est_m3,rtol=1e-8,atol=1e-10)
    coverage=pd.DataFrame(cov,columns='model feature n pct volume_pct fixed_old_volume_pct'.split())
    thresholds=models['augmented'].trees_to_dataframe().groupby('split_feature').threshold.agg(['min','max']).loc[features]
    site['augmented_plateau']=((x<=thresholds['min'])|(x>thresholds['max'])).all(axis=1)
    u,w=site.original_v,site.augmented_v
    bins=[]
    for b,g in site.groupby(pd.cut(site.FED_m,[0,.2,.5,1,1.5,2,np.inf],right=False),observed=True):
        i,j=g.original_v.sum(),g.augmented_v.sum()
        bins.append([str(b),len(g),100*g.augmented_in.mean(),i,j,j-i,100*(j/i-1),100*i/u.sum(),100*j/w.sum(),100*(j-i)/(w.sum()-u.sum()),100*g.augmented_v[g.augmented_plateau].sum()/j])
    bins=pd.DataFrame(bins,columns='FED_m n coverage_pct old_m3 new_m3 delta_m3 growth_pct old_share new_share delta_share plateau_share'.split())
    def compare(df,name):
        expected=pd.read_csv(ref/name)
        assert list(df.columns)==list(expected.columns)
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(expected[c]):
                np.testing.assert_allclose(df[c],expected[c],rtol=1e-8,atol=1e-8)
            else:
                assert df[c].tolist()==expected[c].tolist(),c
        df.to_csv(out/name,index=False)
        print(name,'PASS',len(df),'rows',flush=True)
    compare(coverage,'shift_coverage.csv')
    compare(bins,'fed_bins.csv')
    # Only the duplicate count is computed here; S7 volume allocation
    # requires per-pixel volume contributions from the field surfaces.
    sys.path.insert(0, str(root / "src"))
    from volume_measurement import measure_fragments as measurement
    inventory = root / "repro_data/site_inventory"
    measurement.SOURCE_DIR = inventory
    eligible_ids = set(site.instance_id)
    eligible = [i for i in measurement._load_instances() if str(i["instance_id"]) in eligible_ids]
    with np.load(inventory / "rock_masks.npz", allow_pickle=False) as masks:
        _, audit = measurement._mask_union(eligible, masks, 21713, 8783)
    audit["duplicate_fraction_pct"] = (
        100 * audit["pixels_covered_by_multiple_masks"] / audit["total_mask_pixels_with_overlap"]
    )
    (out / "eligible_mask_overlap.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("S7 duplicate count:", audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recalculate supplementary coverage, size-bin volumes and duplicate-cell count.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--shifted-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.repo, args.shifted_model, args.out)
