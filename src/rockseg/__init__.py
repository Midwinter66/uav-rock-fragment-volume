"""RockSeg: physical-scale-driven multi-scale rock detection and fusion.

Public API
-----------
``PipelineConfig``
    Main configuration dataclass.
``ScaleConfig``
    Per-scale physical-coverage definition.
``ScaleLevel``
    Enum: coarse / medium / fine.
``RockInstance``
    Detected rock with mask and metadata.
``TileMetadata``
    Tile provenance record.
``MultiScaleRockDetectionPipeline``
    End-to-end orchestrator.
``create_default_config``
    Convenience factory with 3-scale defaults.
"""

from __future__ import annotations

from .config import FusionWeights, PipelineConfig, ScaleConfig, ScaleLevel
from .models import RockInstance, TileMetadata

def __getattr__(name: str):
    """Load the optional 2D detection pipeline only when its public API is used.

    Point-cloud validation and volume inference do not require the image-model
    stack, so importing their submodules must not force OpenCV/Ultralytics.
    """
    if name in {"MultiScaleRockDetectionPipeline", "create_default_config"}:
        from .pipeline import MultiScaleRockDetectionPipeline, create_default_config
        return {
            "MultiScaleRockDetectionPipeline": MultiScaleRockDetectionPipeline,
            "create_default_config": create_default_config,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "FusionWeights",
    "PipelineConfig",
    "ScaleConfig",
    "ScaleLevel",
    "RockInstance",
    "TileMetadata",
    "MultiScaleRockDetectionPipeline",
    "create_default_config",
]
