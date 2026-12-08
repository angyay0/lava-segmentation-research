"""lava_pipeline: physics-guided graph cuts and learned models for active lava segmentation."""
__version__ = "0.2.0"

from .graphcut import SCENE_CLASSES, GraphCutParams, segment_lava, segment_scene  # noqa: E402

__all__ = ["GraphCutParams", "segment_lava", "segment_scene", "SCENE_CLASSES", "__version__"]
