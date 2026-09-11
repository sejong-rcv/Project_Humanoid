from pathlib import Path

from PIL import Image

from robot_agent_monitor.photo_baseline import build_photo_baseline


def test_build_photo_baseline_emits_numbered_images_and_rekep_ready_manifest(
    tmp_path: Path,
) -> None:
    rolltainer = tmp_path / "rolltainer.jpg"
    pallet = tmp_path / "pallet.jpg"
    Image.new("RGB", (960, 1280), "white").save(rolltainer)
    Image.new("RGB", (960, 1280), "white").save(pallet)

    manifest = build_photo_baseline(rolltainer, pallet, tmp_path / "out")

    assert (tmp_path / "out/rolltainer-numbered.jpg").is_file()
    assert (tmp_path / "out/pallet-numbered.jpg").is_file()
    assert (tmp_path / "out/baseline.json").is_file()
    assert len(manifest["source"]["objects"]) == 4
    assert len(manifest["destination"]["objects"]) == 11
    assert manifest["destination"]["placement_candidates"] == []
    assert manifest["destination"]["candidate_source"] == (
        "VLM_FREE_COORDINATE_PROPOSAL"
    )
    assert manifest["validity_boundary"] == "MANUAL_TWO_PHOTO_BASELINE_ONLY"
    assert manifest["vlm_requests"]["pick"]["decision_kind"] == "PICK"
    assert manifest["vlm_requests"]["pick"]["candidate_ids"] == [
        "box-001",
        "box-002",
        "box-003",
        "box-004",
    ]
    assert manifest["vlm_requests"]["place"]["decision_kind"] == "PLACE"
    assert "candidate_ids" not in manifest["vlm_requests"]["place"]
    assert len(manifest["vlm_requests"]["place"]["support_objects"]) == 11
    assert manifest["vlm_requests"]["place"]["max_proposals"] == 3
    assert manifest["vlm_requests"]["place"]["carried_object_id"] == "box-001"
