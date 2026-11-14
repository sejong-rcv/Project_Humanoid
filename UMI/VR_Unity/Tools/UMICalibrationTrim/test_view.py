from __future__ import annotations

from view import viewer_kind


def test_managed_viewer_is_selected_on_macos() -> None:
    assert viewer_kind("darwin") == "managed"


def test_passive_viewer_is_selected_off_macos() -> None:
    assert viewer_kind("linux") == "passive"
