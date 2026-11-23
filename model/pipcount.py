"""Public PiPCountModel model alias.

`Sam3Image` remains the underlying implementation class so upstream `sam3.pt`
checkpoint keys stay valid.
"""

from sam3.model.sam3_image import Sam3Image

PiPCountModel = Sam3Image

__all__ = ["PiPCountModel"]
