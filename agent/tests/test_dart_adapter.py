import pytest

from robot_agent_monitor.dart_adapter import DartResultError, detections_from_dart


def test_dart_result_is_converted_to_frame_detector_contract() -> None:
    detections = detections_from_dart(
        {
            "boxes": [[10.25, 20.5, 110.75, 220.0], [300, 40, 450, 260]],
            "scores": [0.91, 0.73],
            "class_names": ["cardboard box", "cardboard box"],
            "masks": None,
        }
    )

    assert [item.bbox.to_list() for item in detections] == [
        [10.25, 20.5, 110.75, 220.0],
        [300.0, 40.0, 450.0, 260.0],
    ]
    assert [item.confidence for item in detections] == [0.91, 0.73]
    assert [item.label for item in detections] == ["cardboard box", "cardboard box"]


def test_dart_result_rejects_misaligned_detection_arrays() -> None:
    with pytest.raises(DartResultError, match="same length"):
        detections_from_dart(
            {
                "boxes": [[10, 20, 110, 220]],
                "scores": [0.91, 0.73],
                "class_names": ["cardboard box"],
            }
        )
