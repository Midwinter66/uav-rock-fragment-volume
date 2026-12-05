from __future__ import annotations

import argparse
import csv, json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

DATA = Path('data/external_ct/current_dataset')
OUT = Path('outputs/volume_correction')
SEED = 42
FEATURES = ['H_std_norm','fill_ratio','solidity','compactness']

def metrics(y_true, pred):
    e = pred-y_true
    ae = np.abs(e)
    are = ae/(np.abs(y_true)+1e-12)
    ssres=float(np.sum(e*e)); sstot=float(np.sum((y_true-y_true.mean())**2))
    return {'mae':float(ae.mean()),'rmse':float(np.sqrt(np.mean(e*e))),
            'mape':float(are.mean()*100),'r2':float(1-ssres/sstot),'n_samples':int(len(y_true))}

def ratio_metrics(y_true,pred): return metrics(y_true,pred)

def paired(true, pred, const):
    are_m=np.abs(pred-true)/true; are_c=np.abs(const-true)/true
    t=ttest_rel(are_m,are_c)
    try: w=wilcoxon(are_m,are_c,alternative='two-sided',method='auto')
    except TypeError: w=wilcoxon(are_m,are_c,alternative='two-sided')
    diff=are_m-are_c
    # Positive d denotes lower ARE for the candidate model than for the
    # constant baseline.
    d=float((-diff).mean()/diff.std(ddof=1)) if diff.std(ddof=1)>0 else 0.0
    return {'paired_t_p':float(t.pvalue),'wilcoxon_p':float(w.pvalue),'cohens_d_paired':d,
            'improved_n':int(np.sum(are_m<are_c)),'n':int(len(are_m)),'improved_fraction':float(np.mean(are_m<are_c))}

def main():
    parser = argparse.ArgumentParser(
        description='Train the fixed-split four-feature external correction model.'
    )
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    out_dir = args.output_dir.resolve()
    if not (data_dir / 'samples.csv').is_file() or not (data_dir / 'splits.json').is_file():
        raise FileNotFoundError(f'Incomplete dataset directory: {data_dir}')
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'Refusing to overwrite non-empty output directory: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=False)

    df=pd.read_csv(data_dir/'samples.csv'); splits=json.loads((data_dir/'splits.json').read_text(encoding='utf8'))
    id_to_i={x:i for i,x in enumerate(df.sample_id)}
    idx={k:np.array([id_to_i[x] for x in splits[k]],dtype=int) for k in ('train','validation','test')}
    X=df[FEATURES].to_numpy(float); y=df.y_ratio.to_numpy(float); vt=df.V_true.to_numpy(float); v25=df.V_2_5D.to_numpy(float)
    k=float(y[idx['train']].mean())
    all_results={}; model_predictions={}
    # LightGBM uses the exact frozen hyperparameters from the 12-feature model.
    pars={'objective':'regression','metric':'mae','num_leaves':12,'learning_rate':0.02,'verbosity':-1,
          'subsample':0.9,'subsample_freq':1,'bagging_freq':1,'colsample_bytree':0.9,
          'min_child_samples':8,'reg_alpha':0.2,'reg_lambda':0.5,'min_gain_to_split':0.0001,
          'seed':SEED,'feature_fraction_seed':SEED,'bagging_seed':SEED,'data_random_seed':SEED}
    tr=lgb.Dataset(X[idx['train']],label=y[idx['train']],feature_name=FEATURES)
    va=lgb.Dataset(X[idx['validation']],label=y[idx['validation']],reference=tr)
    lm=lgb.train(pars,tr,num_boost_round=500,valid_sets=[va],valid_names=['validation'],callbacks=[lgb.early_stopping(100,verbose=False)])
    best=int(lm.best_iteration or 500)
    pred_l=lm.predict(X[idx['test']],num_iteration=best)
    true=y[idx['test']]; true_v=vt[idx['test']]; base=v25[idx['test']]; const=base*k
    for name,pred in [('LightGBM_4feat',pred_l)]:
        vp=base*pred
        all_results[name]={'ratio_metrics':ratio_metrics(true,pred),'volume_metrics':metrics(true_v,vp),
                           'paired_vs_constant':paired(true_v,vp,const),
                           'pred_summary':{'min':float(pred.min()),'mean':float(pred.mean()),'median':float(np.median(pred)),'max':float(pred.max())}}
        model_predictions[name]=pred
    # Baselines
    all_results['Raw_2.5D']={'volume_metrics':metrics(true_v,base)}
    all_results['Constant_correction']={'volume_metrics':metrics(true_v,const)}
    gain={f:float(v) for f,v in zip(FEATURES,lm.feature_importance('gain'))}; split={f:int(v) for f,v in zip(FEATURES,lm.feature_importance('split'))}
    # Save predictions and model.
    lm.save_model(str(out_dir/'lightgbm_4feat_model.txt'),num_iteration=best)
    with (out_dir/'test_predictions_4feat.csv').open('w',newline='',encoding='utf8') as h:
      w=csv.writer(h); w.writerow(['sample_id','dataset_id','y_ratio_true','V_true','V_2_5D','y_pred_lgbm','V_pred_lgbm','V_pred_constant'])
      for j,i in enumerate(idx['test']): w.writerow([df.sample_id[i],df.dataset_id[i],true[j],true_v[j],base[j],pred_l[j],base[j]*pred_l[j],const[j]])
    result={'created_at':datetime.now().isoformat(timespec='seconds'),'data_dir':str(data_dir),'features':FEATURES,'seed':SEED,'split_counts':{k:int(len(v)) for k,v in idx.items()},'constant_k_train_mean':k,'lgbm_best_iteration':best,'lgbm_params':pars,'results':all_results,'lgbm_gain':gain,'lgbm_split':split}
    (out_dir/'four_feature_results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    lines=['# Four-feature model comparison','',f'Features: {", ".join(FEATURES)}',f'Train/validation/test: {len(idx["train"])}/{len(idx["validation"])}/{len(idx["test"])}; seed={SEED}',f'k (train y_ratio mean) = {k:.12f}',f'LightGBM best iteration = {best}','', '| Method | MAE | RMSE | MAPE (%) | R2 volume | R2 ratio | paired t p | Wilcoxon p | d | improved |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['Raw_2.5D','Constant_correction','LightGBM_4feat']:
      q=all_results[name]; vm=q['volume_metrics']; rm=q.get('ratio_metrics',{}); pv=q.get('paired_vs_constant',{}); lines.append(f"| {name} | {vm['mae']:.8g} | {vm['rmse']:.8g} | {vm['mape']:.5f} | {vm['r2']:.6f} | {rm.get('r2','—')} | {pv.get('paired_t_p','—')} | {pv.get('wilcoxon_p','—')} | {pv.get('cohens_d_paired','—')} | {pv.get('improved_n','—')}/{pv.get('n','—')} |")
    lines += ['', '## LightGBM gain importance', '', '| Feature | Gain | Split |','|---|---:|---:|']+[f'| {f} | {gain[f]:.8g} | {split[f]} |' for f in FEATURES]
    (out_dir/'four_feature_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
