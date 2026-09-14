from __future__ import annotations

import json
import math

import numpy as np

from igris_pyroki.collision_editor import CollisionEnvelope, CollisionPrimitive


def test_collision_envelope_json_round_trip(tmp_path) -> None:
    source = {
        "torso": {
            "centers": [[0.0, 0.0, 0.1], [0.0, 0.0, 0.2]],
            "radii": [0.11, 0.12],
        },
        "l_upper_arm": {
            "centers": [[0.0, 0.0, -0.1]],
            "radii": [0.04],
        },
    }
    envelope = CollisionEnvelope.from_pyroki(source)
    output = tmp_path / "collision_spheres.json"

    envelope.save_json(output)
    loaded = CollisionEnvelope.load_json(output)

    assert loaded.to_pyroki() == source
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["format_version"] == 2
    assert payload["links"] == source
    assert [group["shape_kind"] for group in payload["groups"]] == [
        "Imported",
        "Imported",
    ]


def test_v1_json_remains_loadable(tmp_path) -> None:
    output = tmp_path / "legacy_collision_spheres.json"
    output.write_text(
        json.dumps(
            {
                "format_version": 1,
                "links": {
                    "pelvis": {
                        "centers": [[-0.03, 0.0, -0.04]],
                        "radii": [0.05],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = CollisionEnvelope.load_json(output)

    assert loaded.to_pyroki() == {
        "pelvis": {"centers": [[-0.03, 0.0, -0.04]], "radii": [0.05]}
    }
    assert loaded.group(loaded.group_ids()[0]).shape_kind == "Imported"


def test_capsule_tool_generates_overlapping_sphere_chain() -> None:
    envelope = CollisionEnvelope()

    sphere_ids = envelope.add_capsule(
        "l_upper_arm",
        center=[0.0, 0.0, -0.1],
        wxyz=[1.0, 0.0, 0.0, 0.0],
        length_m=0.1,
        radius_m=0.025,
        max_spacing_m=0.025,
    )

    spheres = [envelope.sphere(sphere_id) for sphere_id in sphere_ids]
    assert len(spheres) == 5
    np.testing.assert_allclose(
        [sphere.center for sphere in spheres],
        [
            [0.0, 0.0, -0.15],
            [0.0, 0.0, -0.125],
            [0.0, 0.0, -0.1],
            [0.0, 0.0, -0.075],
            [0.0, 0.0, -0.05],
        ],
        atol=1.0e-12,
    )
    expected_radius = math.sqrt(0.025**2 + (0.025 / 2.0) ** 2)
    np.testing.assert_allclose(
        [sphere.radius_m for sphere in spheres],
        expected_radius,
        atol=1.0e-12,
    )


def test_box_fill_covers_every_requested_corner() -> None:
    envelope = CollisionEnvelope()
    sphere_ids = envelope.add_box_fill(
        "torso",
        center=[0.0, 0.0, 0.2],
        wxyz=[1.0, 0.0, 0.0, 0.0],
        size_m=[0.1, 0.1, 0.1],
        radius_m=0.05,
    )
    spheres = [envelope.sphere(sphere_id) for sphere_id in sphere_ids]

    assert len(spheres) == 8
    for x in (-0.05, 0.05):
        for y in (-0.05, 0.05):
            for z in (0.15, 0.25):
                corner = np.asarray([x, y, z])
                assert min(
                    np.linalg.norm(corner - sphere.center) - sphere.radius_m
                    for sphere in spheres
                ) <= 1.0e-12


def test_edit_duplicate_mirror_and_delete_are_reflected_in_solver_mapping() -> None:
    envelope = CollisionEnvelope()
    original = envelope.add_sphere(
        "l_forearm", center=[0.01, 0.02, -0.1], radius_m=0.04
    )
    envelope.update_sphere(original, center=[0.02, 0.03, -0.11], radius_m=0.045)
    duplicate = envelope.duplicate_sphere(original)
    mirrored = envelope.mirror_sphere(original)
    envelope.delete_sphere(duplicate)

    assert envelope.sphere_ids("l_forearm") == (original,)
    assert envelope.sphere(mirrored).link_name == "r_forearm"
    assert envelope.sphere(mirrored).center == (0.02, 0.03, -0.11)
    assert envelope.to_pyroki() == {
        "l_forearm": {"centers": [[0.02, 0.03, -0.11]], "radii": [0.045]},
        "r_forearm": {"centers": [[0.02, 0.03, -0.11]], "radii": [0.045]},
    }


def test_primitive_preview_does_not_mutate_until_placed() -> None:
    envelope = CollisionEnvelope()
    original = envelope.add_sphere(
        "pelvis", center=[-0.03, 0.0, -0.04], radius_m=0.05
    )

    preview = CollisionPrimitive.capsule(
        "l_hip_frame",
        center=[0.0, 0.0, 0.0],
        wxyz=[1.0, 0.0, 0.0, 0.0],
        length_m=0.1,
        radius_m=0.025,
        max_spacing_m=0.025,
    )

    assert envelope.sphere_ids() == (original,)
    assert len(preview.centers) == 5
    group_id = envelope.place_primitive(preview)
    group = envelope.group(group_id)
    assert group.shape_kind == "Capsule"
    assert group.link_name == "l_hip_frame"
    assert len(group.sphere_ids) == 5
    assert envelope.sphere_ids() == (original, *group.sphere_ids)


def test_delete_group_removes_only_the_primitive_spheres() -> None:
    envelope = CollisionEnvelope()
    retained = envelope.add_sphere(
        "pelvis", center=[-0.03, 0.0, -0.04], radius_m=0.05
    )
    preview = CollisionPrimitive.box_fill(
        "r_hip_frame",
        center=[0.0, 0.0, 0.0],
        wxyz=[1.0, 0.0, 0.0, 0.0],
        size_m=[0.1, 0.1, 0.1],
        radius_m=0.05,
    )
    group_id = envelope.place_primitive(preview)
    removed = envelope.group(group_id).sphere_ids

    envelope.delete_group(group_id)

    assert envelope.sphere_ids() == (retained,)
    assert all(sphere_id not in envelope.sphere_ids() for sphere_id in removed)
    assert group_id not in envelope.group_ids()


def test_group_metadata_survives_json_round_trip(tmp_path) -> None:
    envelope = CollisionEnvelope()
    preview = CollisionPrimitive.capsule(
        "l_hip_bracket",
        center=[-0.01, 0.0, -0.02],
        wxyz=[1.0, 0.0, 0.0, 0.0],
        length_m=0.08,
        radius_m=0.03,
        max_spacing_m=0.03,
    )
    group_id = envelope.place_primitive(preview)
    output = tmp_path / "grouped_collision.json"

    envelope.save_json(output)
    loaded = CollisionEnvelope.load_json(output)

    loaded_group = loaded.group(loaded.group_ids()[0])
    assert loaded_group.shape_kind == "Capsule"
    assert loaded_group.link_name == "l_hip_bracket"
    assert len(loaded_group.sphere_ids) == len(envelope.group(group_id).sphere_ids)
    assert loaded.to_pyroki() == envelope.to_pyroki()
