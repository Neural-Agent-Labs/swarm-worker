"""Vision model registry with lazy loading."""
from .base import BaseVideoModel

MODEL_REGISTRY: dict[str, type[BaseVideoModel]] = {}


def _register_all() -> None:
    from .florence import FlorenceModel
    from .molmo import MolmoModel
    from .videomind import VideoMindModel

    MODEL_REGISTRY[MolmoModel.MODEL_ID] = MolmoModel
    MODEL_REGISTRY[VideoMindModel.MODEL_ID] = VideoMindModel
    MODEL_REGISTRY[FlorenceModel.MODEL_ID] = FlorenceModel


_register_all()

__all__ = ["BaseVideoModel", "MODEL_REGISTRY"]
