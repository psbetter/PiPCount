"""Public model module aliases for CountAnything."""

from .pipcount import PiPCountModel
from .counter_heads import PixelLevelDenseCounter

def build_pipcount_model(*args, **kwargs):
    from .model_builder import build_count_anything_model as _build

    return _build(*args, **kwargs)


def PiPCount(*args, **kwargs):
    from .inference import PiPCount as _PiPCount

    return _PiPCount(*args, **kwargs)


__all__ = ["PiPCountModel", "PixelLevelDenseCounter", "build_pipcount_model", "PiPCount"]
