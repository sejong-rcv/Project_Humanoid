"""Optional RCV-hand owner injection; no hand command is issued on construction."""
from __future__ import annotations

from rcv_hand import HandController


def open_remote_hand(host: str, **kwargs) -> HandController:
    """Return an explicit SSH hand controller owned by the caller."""
    return HandController.over_ssh(host=host, **kwargs)
