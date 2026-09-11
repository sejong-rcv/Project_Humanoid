from robot_agent_monitor.placement_candidates import (
    PlacementSupport,
    generate_top_surface_candidates,
)


def test_generator_keeps_only_exposed_box_tops_and_numbers_left_to_right() -> None:
    supports = (
        PlacementSupport("right-top", (530, 45, 960, 325)),
        PlacementSupport("right-under", (515, 270, 930, 505)),
        PlacementSupport("left-exposed", (145, 535, 475, 855)),
        PlacementSupport("left-under", (205, 810, 485, 1038)),
        PlacementSupport("center-exposed", (365, 520, 655, 810)),
        PlacementSupport("center-under", (430, 780, 680, 970)),
    )

    candidates = generate_top_surface_candidates(supports, image_size=(960, 1280))

    assert [(item.candidate_id, item.support_object_id) for item in candidates] == [
        ("slot-001", "left-exposed"),
        ("slot-002", "center-exposed"),
        ("slot-003", "right-top"),
    ]
    assert [item.keypoint_xy for item in candidates] == [
        (310, 535),
        (510, 520),
        (745, 45),
    ]
    assert candidates[2].quality_flags == (
        "RGB_ONLY_DEPTH_UNVERIFIED",
        "SUPPORT_EXTENT_UNVERIFIED",
        "HIGH_STACK",
    )


def test_candidate_ids_do_not_depend_on_detector_array_order() -> None:
    supports = (
        PlacementSupport("right", (600, 100, 800, 400)),
        PlacementSupport("left", (100, 200, 300, 500)),
    )

    forward = generate_top_surface_candidates(supports, (1000, 1000))
    reversed_input = generate_top_surface_candidates(tuple(reversed(supports)), (1000, 1000))

    assert forward == reversed_input
    assert [item.support_object_id for item in forward] == ["left", "right"]
