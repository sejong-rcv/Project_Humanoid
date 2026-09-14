from pathlib import Path

from PIL import Image

from robot_agent_monitor.numbered_overlay import OverlayItem, render_numbered_overlay


def test_render_numbered_overlay_preserves_size_and_draws_annotations(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.jpg"
    output = tmp_path / "output.jpg"
    Image.new("RGB", (100, 80), "white").save(source)

    render_numbered_overlay(
        source,
        output,
        (
            OverlayItem("box-001", bbox_xyxy=(10, 10, 50, 50)),
            OverlayItem("slot-001", keypoint_xy=(75, 60)),
        ),
    )

    rendered = Image.open(output)
    assert rendered.size == (100, 80)
    assert rendered.getpixel((10, 10)) != (255, 255, 255)
    assert rendered.getpixel((75, 60)) != (255, 255, 255)
