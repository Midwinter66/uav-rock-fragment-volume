"""Rebuild relative-height variants for each original mesh, preserving split IDs."""
from pathlib import Path
import numpy as np
import json
from volume_measurement import shape_features as sf
names = ["H_std_norm", "fill_ratio", "solidity", "compactness"]
from volume_measurement.ct_surface_calibration import load_obj_simple, compute_mesh_volume, simulate_2_5d_surface
from concurrent.futures import ProcessPoolExecutor
def one(k, meshes):
    v,f=load_obj_simple(meshes/k[:3]/(k+'.obj'))
    scale=19.696184871503984
    true=compute_mesh_volume(v,f)*scale**3
    s=simulate_2_5d_surface(v*scale,f,10.)
    z,m=s['height_map'],s['footprint_mask']
    H=z[m].max()
    rows=[]
    for pct in [0,10,15,20,25,30]:
        h=H*pct/100
        d=sf.compute_surface_descriptors(z,m,10.,ground_z=h)
        a=dict(zip(sf.FEATURE_NAMES,sf.extract_features(d)))
        rows.append(dict(sample_id=k,pct=pct,raise_mm=h,true=true,raw=d['V_2_5d'],zero_share=(z[m]<=h).mean(),**{n:a[n] for n in names}))
    return rows

if __name__=='__main__':
    import argparse
    import pandas as pd
    p=argparse.ArgumentParser()
    for key in ("meshes","dataset","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    ct,out=args.dataset,args.out
    out.mkdir(exist_ok=True,parents=True)
    spl=json.loads((ct/'splits.json').read_text())
    keys={k:j for j in ['train','validation','test'] for k in spl[j]}
    assert len(keys)==465 and [len(spl[j]) for j in ['train','validation','test']]==[326,70,69]
    with ProcessPoolExecutor(6) as pool:
        jobs=[pool.submit(one,k,args.meshes) for k in keys]
        rows=[]
        for i,job in enumerate(jobs):
            rows.extend(job.result())
            if i%50==49: print(i+1,flush=True)
    a=pd.DataFrame(rows)
    a['split']=a.sample_id.map(keys)
    a['target']=a.true/a.raw
    b=a.query('pct==0').set_index('sample_id')
    ref=pd.read_csv(ct/'samples.csv',float_precision='round_trip').set_index('sample_id').loc[b.index]
    np.testing.assert_allclose(b[names+['true','raw','target']],ref[names+['V_true','V_2_5D','y_ratio']],rtol=1e-9,atol=1e-10)
    a.to_csv(out/'planes465.csv',index=False)
