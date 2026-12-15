"""Reproduce CT sensitivity and site summaries using authorized derived inputs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

names = ["H_std_norm", "fill_ratio", "solidity", "compactness"]

def run(planes, site, baseline, out):
    a = pd.read_csv(planes, float_precision="round_trip")
    assert a.groupby("sample_id").split.nunique().max() == 1
    assert not a.duplicated(["sample_id","pct"]).any()
    assert a.groupby("split").sample_id.nunique().to_dict() == {"train":326,"validation":70,"test":69}
    np.testing.assert_allclose(a.target, a.true/a.raw)
    levels=[0,10,20,30]
    train=a[(a.split=='train')&a.pct.isin(levels)]
    val=a[(a.split=='validation')&a.pct.isin(levels)]
    assert len(train)==1304 and len(val)==280
    pars={'objective':'regression','metric':'mae','num_leaves':12,'learning_rate':0.02,'verbosity':-1,
          'subsample':0.9,'subsample_freq':1,'bagging_freq':1,'colsample_bytree':0.9,
          'min_child_samples':8,'reg_alpha':0.2,'reg_lambda':0.5,'min_gain_to_split':0.0001,
          'seed':42,'feature_fraction_seed':42,'bagging_seed':42,'data_random_seed':42,'num_threads':1}
    tr=lgb.Dataset(train[names],label=train.target)
    va=lgb.Dataset(val[names],label=val.target,reference=tr)
    lm=lgb.train(pars,tr,num_boost_round=500,valid_sets=[va],callbacks=[lgb.early_stopping(100,verbose=False)])
    orig = lgb.Booster(model_file=str(baseline))
    assert orig.feature_name() == lm.feature_name() == names
    out.mkdir(parents=True, exist_ok=True)
    lm.save_model(str(out/"perturbed.txt"))
    results = []
    for shift, t in a[a.split=="test"].groupby("pct"):
        assert len(t) == 69
        row = {"shift_pct":int(shift)}
        for name, pred in [("constant",train[train.pct==0].target.mean()),
                           ("perturbed_constant",train.target.mean()),
                           ("baseline",orig.predict(t[names])),
                           ("perturbed",lm.predict(t[names]))]:
            row[name+"_MAPE_pct"] = (100*abs(pred/t.target-1)).mean()
            row[name+"_bias_pct"] = 100*((pred*t.raw).sum()/t.true.sum()-1)
        results.append(row)
    pd.DataFrame(results).to_csv(out/"ct_sensitivity.csv",index=False)
    s = pd.read_csv(site,float_precision="round_trip").sort_values("FED_m")
    assert len(s) == s.instance_id.nunique() == 69433
    s["raw"] = s.V_replay
    s["baseline"] = orig.predict(s[names])*s.raw
    s["perturbed"] = lm.predict(s[names])*s.raw
    np.testing.assert_allclose(s.baseline,s.V_est_m3,rtol=1e-8,atol=1e-10)
    volumes = s.groupby("FED_m")[["raw","baseline","perturbed"]].sum()
    cdf = volumes.cumsum()/volumes.sum()
    stats = []
    for name in volumes:
        p50,p80 = cdf.index[cdf[name].searchsorted([.5,.8])]
        stats.append(dict(scheme=name,n=len(s),m3=volumes[name].sum(),P50_m=p50,P80_m=p80))
    pd.DataFrame(stats).to_csv(out/"site_scenarios.csv",index=False)
    gaps = [dict(first=i,second=j,max_gap_pp=100*(cdf[i]-cdf[j]).abs().max())
            for i,j in [("raw","baseline"),("baseline","perturbed"),("raw","perturbed")]]
    pd.DataFrame(gaps).to_csv(out/"cdf_gaps.csv",index=False)
    print("Best iteration", lm.best_iteration)
    print(pd.DataFrame(stats))
    print(pd.DataFrame(gaps))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ["planes","site","baseline","out"]:
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
