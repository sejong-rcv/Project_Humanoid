"""Compatibility helpers across supported ViserUrdf API generations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def viser_urdf_with_rgba(
    viser_urdf_type: type,
    target: Any,
    urdf: Any,
    *,
    root_node_name: str,
    rgba: Sequence[float],
) -> Any:
    """Create a colored URDF using legacy RGB plus per-mesh opacity."""
    color = tuple(rgba)
    if len(color) != 4:
        raise ValueError("rgba must contain four values")
    value = viser_urdf_type(
        target,
        urdf,
        root_node_name=root_node_name,
        mesh_color_override=color[:3],
    )
    opacity = float(color[3])
    for mesh in value._meshes:
        mesh.opacity = opacity
    return value
