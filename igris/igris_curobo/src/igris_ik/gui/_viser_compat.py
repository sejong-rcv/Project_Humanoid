"""Compatibility helpers across supported ViserUrdf API generations."""

from __future__ import annotations

from collections.abc import Sequence
import socket
from typing import Any


def resolve_viser_port(value: int) -> int:
    """Return an explicit valid port or reserve an ephemeral local port."""

    port = int(value)
    if port == 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    return port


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
