"""TopoSSMFormer: Face-voxel semantic segmentation of photogrammetric textured meshes."""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["TopoSSMFormer", "__version__"]


def __getattr__(name: str):
    if name == "TopoSSMFormer":
        from .models import TopoSSMFormer

        return TopoSSMFormer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
