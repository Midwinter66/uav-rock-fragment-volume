"""Run study-area inference using the settings recorded in the fusion manifest."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rockseg.config import PipelineConfig  # noqa: E402


def study_config(dom: Path, model: Path, output: Path) -> PipelineConfig:
    manifest = ROOT / "results/multiscale_fusion_manifest.json"
    recorded = json.loads(manifest.read_text(encoding="utf-8"))["config"]
    return PipelineConfig(
        dom_path=dom,
        model_path=model,
        output_dir=output,
        gsd=recorded["gsd_m_per_px"],
        overlap_ratio=recorded["tile_overlap_ratio"],
        confidence_threshold=recorded["confidence_threshold"],
        nms_iou_threshold=recorded["nms_iou_threshold"],
        max_detections_per_tile=recorded["max_detections_per_tile"],
        min_merge_mask_iou=recorded["min_global_mask_iou"],
        fragment_containment_threshold=recorded["fragment_containment_threshold"],
        edge_bridge_overlap_iou=recorded["edge_bridge_overlap_iou"],
        edge_bridge_containment=recorded["edge_bridge_containment"],
        canonical_strategy=recorded["same_scale"],
        duplicate_match_mode=recorded["duplicate_match_mode"],
        cross_scale_boundary_union=recorded["cross_scale_boundary_union"],
        use_cascade=recorded["use_cascade"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dom", type=Path, default=ROOT / "data/study_site/DOM.tif")
    parser.add_argument("--model", type=Path, default=ROOT / "models/segmentation_checkpoint.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/site_2d")
    parser.add_argument("--show-config", action="store_true", help="Print settings without running inference.")
    args = parser.parse_args()
    config = study_config(args.dom, args.model, args.output)
    if args.show_config:
        print(json.dumps(asdict(config), indent=2, default=str))
        return

    if not config.dom_path.is_file():
        raise FileNotFoundError(config.dom_path)
    if not config.model_path.is_file():
        raise FileNotFoundError(config.model_path)
    expected = (ROOT / "models/segmentation_checkpoint.sha256").read_text().strip().lower()
    if hashlib.sha256(config.model_path.read_bytes()).hexdigest() != expected:
        raise ValueError("The checkpoint does not match the recorded SHA-256 digest.")
    if config.output_dir.exists() and any(config.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {config.output_dir}")

    from rockseg.pipeline import MultiScaleRockDetectionPipeline

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    instances = MultiScaleRockDetectionPipeline(config).run()
    print(f"Consolidated candidates: {len(instances):,}")


if __name__ == "__main__":
    main()
