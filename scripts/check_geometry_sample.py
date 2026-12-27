"""Check field metadata and rerun eleven stratified fragment cases.

Select one estimable mask per FED class and one per excluded status. All
released LAZ points are decoded, but only points within selected query bounds
are retained. Use the complete frozen mask union and the original geometry
functions. The resulting totals are sample totals, not whole-site results.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
import laspy
import rasterio


def validate_field(repo: Path, out: Path):
    report={}
    for name in ['study_site','validation_site']:
        folder=repo/'data'/name
        path=folder/'DOM.tif'
        with rasterio.open(path) as ds:
            assert ds.crs is None
            assert abs(ds.transform.a-.01)<1e-9 and abs(ds.transform.e+.01)<1e-9
            assert abs(ds.transform.b)<1e-9 and abs(ds.transform.d)<1e-9
            assert max(abs(v) for v in ds.bounds)<10000
            tfw=np.loadtxt(folder/'DOM.tfw')
            # TFW coordinates refer to the first pixel centre.
            np.testing.assert_allclose(tfw,[ds.transform.a,ds.transform.d,ds.transform.b,ds.transform.e,* (ds.transform*(.5,.5))],atol=1e-8,rtol=0)
            tags={ns:ds.tags(ns=ns) for ns in ds.tag_namespaces()}
            tags['default']=ds.tags()
            bad=('gpslatitude','gpslongitude','gpsaltitude','projcs','geogcs','epsg','latitude','longitude','original_origin','original_offset')
            assert not any(x in json.dumps(tags).lower() for x in bad)
            report[name]={'width':ds.width,'height':ds.height,'gsd_m':abs(ds.transform.a),'crs':str(ds.crs),'worldfile_aligned':True,'tag_namespaces':list(tags)}
    count=0
    for name in ['BlockB.laz','BlockY.laz']:
        with laspy.open(repo/'data/study_site/point_cloud'/name) as f:
            h=f.header
            count+=h.point_count
            dims=list(h.point_format.dimension_names)
            vlrs=[(v.user_id,v.record_id) for v in h.vlrs]
            assert h.parse_crs() is None and 'gps_time' not in dims
            assert all(v.user_id.lower().startswith('laszip') for v in h.vlrs)
            assert np.max(np.abs(np.r_[h.mins,h.maxs,h.offsets]))<10000
            report[name]={'point_count':h.point_count,'dimensions':dims,'vlrs':vlrs,'scales':h.scales.tolist(),'coordinate_range_local':True}
    assert count==146721392
    (out/'field_metadata_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Field metadata and relative-frame checks passed.',flush=True)

def sample(repo: Path, out: Path):
    sys.path.insert(0, str(repo / "src"))
    from volume_measurement import measure_fragments as m
    inventory=repo/'repro_data/site_inventory'
    m.SOURCE_DIR=inventory
    m.LEGACY_METRICS_PATH=inventory/'site_geometry.csv.gz'
    geometry=pd.read_csv(m.LEGACY_METRICS_PATH)
    features=pd.read_csv(repo/'repro_data/calibration/site_features.csv.gz')
    eligible=geometry[geometry.volume_status=='estimable'].copy()
    eligible['sample_bin']=pd.cut(eligible.FED_m,[0,.2,.5,1,1.5,2,np.inf],right=False)
    def select(g):
        g=g.sort_values('instance_id')
        return g.iloc[[len(g)//2]]
    groups=[select(g) for _,g in eligible.groupby('sample_bin',observed=True)]
    groups += [select(g) for _,g in geometry[geometry.volume_status!='estimable'].groupby('volume_status',observed=True)]
    target=pd.concat(groups).sort_values('instance_id')
    assert len(target)==11 and target.instance_id.is_unique
    all_instances=m._load_instances()
    ids=set(target.instance_id)
    chosen=[x for x in all_instances if x['instance_id'] in ids]
    assert len(chosen)==11
    old_union,old_gate=m._mask_union,m._old_gate_sets
    m._load_instances=lambda:chosen
    m._mask_union=lambda _,masks,h,w:old_union(all_instances,masks,h,w)
    m._old_gate_sets=lambda:tuple(s & ids for s in old_gate())
    with rasterio.open(m.DOM_PATH) as ds:
        transform=ds.transform
    pad=round(m.RING_OUTER_M/m.GSD_M)
    rects=[]
    for inst in chosen:
        x0,y0,x1,y1=map(int,inst['bbox'])
        corners=[transform*(x,y) for x in (x0-pad,x1+pad) for y in (y0-pad,y1+pad)]
        rects.append((min(x for x,y in corners),min(y for x,y in corners),max(x for x,y in corners),max(y for x,y in corners)))
    def select_points(paths):
        parts=[];count=0
        for path in paths:
            n=0
            with laspy.open(path) as f:
                for chunk in f.chunk_iterator(1_000_000):
                    x=np.asarray(chunk.x);y=np.asarray(chunk.y)
                    keep=np.zeros(len(x),dtype=bool)
                    lo=(x.min(),y.min());hi=(x.max(),y.max())
                    for x0,y0,x1,y1 in rects:
                        if hi[0]<x0 or hi[1]<y0 or lo[0]>x1 or lo[1]>y1:continue
                        keep|=(x>=x0)&(x<=x1)&(y>=y0)&(y<=y1)
                    if keep.any():parts.append(np.column_stack((x[keep],y[keep],np.asarray(chunk.z)[keep])))
                    n+=len(x)
            count+=n
            print('Decoded',path.name,n,'points',flush=True)
        assert count==146721392
        points=np.concatenate(parts)
        print('Query point subset:',len(points),'out of',count,flush=True)
        return points
    m._load_points_chunked=select_points
    out = out / 'geometry'
    m.run(out)
    actual=pd.read_csv(out/'instance_metrics.csv')
    reference=target.merge(features[['instance_id','V_replay','V_est_m3']],on='instance_id',how='left')
    columns=['instance_id','gate_status','volume_status','mask_point_count','mask_pixel_coverage','V_replay','V_est_m3']
    comparison=actual.merge(reference[columns],on='instance_id',suffixes=('_run','_reference'),validate='one_to_one')
    comparison['gate_match']=comparison.gate_status_run==comparison.gate_status_reference
    comparison['volume_status_match']=comparison.volume_status_run==comparison.volume_status_reference
    comparison['point_count_diff']=comparison.mask_point_count_run-comparison.mask_point_count_reference
    comparison['raw_diff_m3']=comparison.V_2_5D_m3-comparison.V_replay
    comparison['corrected_diff_m3']=comparison.V_est_m3_run-comparison.V_est_m3_reference
    comparison.to_csv(out/'comparison.csv',index=False)
    valid=comparison[comparison.volume_status_reference=='estimable']
    summary={'sample_count':int(len(comparison)),'reference_estimable':int(len(valid)),
        'gate_status_matches':int(comparison.gate_match.sum()),'volume_status_matches':int(comparison.volume_status_match.sum()),
        'mask_point_count_max_abs_diff':int(comparison.point_count_diff.abs().max()),
        'max_abs_raw_m3':float(valid.raw_diff_m3.abs().max()),
        'max_abs_corrected_m3':float(valid.corrected_diff_m3.abs().max()),
        'aggregate_corrected_relative_diff_pct':float(100*valid.corrected_diff_m3.sum()/valid.V_est_m3_reference.sum()),
        'max_abs_corrected_relative_diff_pct':float(100*(valid.corrected_diff_m3/valid.V_est_m3_reference).abs().max())}
    (out/'comparison_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metadata-only", action="store_true",
                        help="Check the field data headers and world files without surface integration.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    repo = args.repo.resolve()
    validate_field(repo, args.out)
    if not args.metadata_only:
        sample(repo, args.out)


if __name__ == "__main__":
    main()
