"""Replay the 888-crop cache with the formal full-scene fusion manifest.

No model inference is performed.  This corrects the first post-processing
pass, which intentionally remains as an exploratory record because it used
the dataclass defaults rather than the runtime fusion settings recorded in
``output/dom2_cascade_maxdet1000_20261019/fusion_manifest.json``.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_multiscale as ev  # noqa: E402
from rockseg.config import PipelineConfig, ScaleConfig, ScaleLevel  # noqa: E402
from rockseg.fusion import cascade_deduplication, within_scale_fusion  # noqa: E402
from rockseg.models import RockInstance  # noqa: E402

OUT = ROOT / "outputs" / "reference_annotation_evaluation"

def as_instances(rows, stage):
    return [RockInstance(instance_id=f"{stage}_{i:06d}", mask_local=np.asarray(r["mask_local"], dtype=bool),
                         bbox=tuple(int(x) for x in r["bbox"]), confidence=float(r["confidence"]),
                         scale_level=str(r["scale_level"]), tile_id=str(r["tile_id"]),
                         boundary_completeness=float(r.get("boundary_completeness", 1.0))) for i, r in enumerate(rows)]

def run_variant(image_id, cfg, op_only):
    all_fused=[]; stats={}
    for scale in ("coarse","medium","fine"):
        rows=ev.load_instances(OUT/"predictions"/"multiscale_raw", f"{image_id}_{scale}")
        if op_only: rows=[r for r in rows if float(r["confidence"])>=ev.OP_CONF]
        raw=as_instances(rows, f"{scale}_{'op' if op_only else 'full'}")
        fused=within_scale_fusion(raw,cfg)
        stage="within_scale_fused_formal_operating" if op_only else "within_scale_fused_formal_full"
        ev.save_instances(OUT/"predictions"/stage, f"{image_id}_{scale}", fused)
        all_fused.extend(fused); stats[scale]={"raw":len(raw),"within":len(fused),"tiles":1 if scale=='coarse' else (9 if scale=='medium' else 25)}
    final=cascade_deduplication(all_fused,cfg)
    for i,x in enumerate(final): x.instance_id=f"formal_{'op' if op_only else 'full'}_{i:06d}"
    stage="final_fused_formal_operating" if op_only else "final_fused_formal_full"
    ev.save_instances(OUT/"predictions"/stage, image_id, final)
    return [ev.instance_to_record(x) for x in final], stats

def main():
    cfg=PipelineConfig(dom_path=Path("validation_crop"), model_path=ROOT/"models"/"best.pt", output_dir=OUT,
      gsd=ev.GSD, network_input_size=ev.IMGSZ, overlap_ratio=.20,
      scales=[ScaleConfig(ScaleLevel.COARSE,10.24),ScaleConfig(ScaleLevel.MEDIUM,5.12),ScaleConfig(ScaleLevel.FINE,2.56)],
      confidence_threshold=ev.OP_CONF,nms_iou_threshold=ev.NMS_IOU,max_detections_per_tile=ev.MAX_DET,
      min_merge_mask_iou=.30, fragment_containment_threshold=.80, edge_bridge_overlap_iou=.93,
      edge_bridge_containment=.65, canonical_strategy="conditional_union",
      duplicate_match_mode="global_or_containment_edge", cross_scale_boundary_union=True, use_cascade=True)
    gt_masks={}; gt_meta={}; shapes={}; single={}
    for image_id in ev.IMAGE_IDS:
        im=np.asarray(Image.open(ev.IMG_DIR/f"{image_id}.png").convert("RGB")); shapes[image_id]=im.shape[:2]
        gt_masks[image_id],gt_meta[image_id]=ev.load_gt(ev.ANN_DIR/f"{image_id}.json",*im.shape[:2])
        single[image_id]=ev.load_instances(OUT/"predictions"/"single_scale",image_id)
    formal_full={}; formal_op={}; stats=[]
    for image_id in ev.IMAGE_IDS:
        formal_full[image_id], st_full=run_variant(image_id,cfg,False)
        formal_op[image_id], st_op=run_variant(image_id,cfg,True)
        stats.append({"image_id":image_id,"variant":"full_confidence_floor","scales":json.dumps(st_full,ensure_ascii=False),"within_total":sum(x['within'] for x in st_full.values()),"final":len(formal_full[image_id])})
        stats.append({"image_id":image_id,"variant":"operating_confidence_0.25","scales":json.dumps(st_op,ensure_ascii=False),"within_total":sum(x['within'] for x in st_op.values()),"final":len(formal_op[image_id])})
    ev.write_csv(OUT/"metrics"/"fusion_statistics_formal.csv",stats)
    # Complete ranking and fixed operating-point evaluation are kept separate.
    full_summary,full_per=ev.evaluate_dataset(gt_masks,formal_full,shapes,confidence=None)
    op_summary,op_per=ev.evaluate_dataset(gt_masks,formal_op,shapes,confidence=None)
    single_op_summary,single_op_per=ev.evaluate_dataset(gt_masks,single,shapes,confidence=ev.OP_CONF)
    overall=[]
    for name,summary in [("Single-scale YOLO11-seg (conf≥0.25)",single_op_summary),("Formal physical-scale multi-scale + cascade (full confidence)",full_summary),("Formal physical-scale multi-scale + cascade (conf≥0.25 before fusion)",op_summary)]:
        overall.append({"method":name,**summary})
    ev.write_csv(OUT/"metrics"/"overall_metrics_formal.csv",overall)
    crop=[]
    for name,per in [("Single-scale YOLO11-seg (conf≥0.25)",single_op_per),("Formal physical-scale multi-scale + cascade (full confidence)",full_per),("Formal physical-scale multi-scale + cascade (conf≥0.25 before fusion)",op_per)]:
        for image_id,r in per.items(): crop.append({"image_id":image_id,"method":name,**r})
    ev.write_csv(OUT/"metrics"/"crop_metrics_formal.csv",crop)
    paired=ev.paired_rows(gt_masks,gt_meta,single,formal_op,shapes); ev.write_csv(OUT/"paired_analysis"/"paired_instance_analysis_formal_operating.csv",paired)
    groups=[]
    for g in ["<0.15 m","0.15–0.25 m","0.25–0.50 m","≥0.50 m"]:
        rr=[x for x in paired if x["fed_group"]==g]; n=len(rr); s=sum(bool(x["single_detected"]) for x in rr); m=sum(bool(x["multi_detected"]) for x in rr)
        groups.append({"fed_group":g,"gt":n,"tp_single":s,"recall_single":s/max(n,1),"tp_multi":m,"recall_multi":m/max(n,1),"delta_recall":(m-s)/max(n,1)})
    ev.write_csv(OUT/"metrics"/"fed_group_metrics_formal_operating.csv",groups)
    report={"fusion_config":{"min_global_mask_iou":.30,"fragment_containment_threshold":.80,"edge_bridge_overlap_iou":.93,"edge_bridge_containment":.65,"same_scale":"conditional_union","duplicate_match_mode":"global_or_containment_edge","cross_scale_boundary_union":True,"use_cascade":True},"overall":overall,"fed_groups":groups,"fusion_stats":stats,"note":"This is the formal-manifest replay from cached predictions; no YOLO inference was repeated."}
    (OUT/"experiment_report_formal.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
