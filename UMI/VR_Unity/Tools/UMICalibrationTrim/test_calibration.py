from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pytest
from pydantic import ValidationError

from calibration import RESOURCE, Trim, TrimFile, load_hands


def test_legacy_and_canonical_trim_metadata_produce_identical_ee_poses(tmp_path: Path) -> None:
    current = TrimFile(
        schema_version=1,
        record_kind="umi_calibration_trim",
        base_resource="UMICalibrationTrim/umi_calibration_trim_base",
        RightUMI=Trim(translation_trim_m_xyz=(0.31, -0.02, 0.03), rotation_trim_deg_xyz=(93, 179, 8)),
        LeftUMI=Trim(translation_trim_m_xyz=(-0.04, 0.35, -0.06), rotation_trim_deg_xyz=(-133, 128, 0)),
    )
    canonical = tmp_path / "umi_calibration_trim.json"
    canonical.write_text(current.model_dump_json(by_alias=True), encoding="utf-8")
    legacy_data = current.model_dump(by_alias=True)
    legacy_data["record_kind"] = "umi_calibration1_pose_trim"
    legacy_data["base_resource"] = "Calibrations/joint_umi_calibration_clean_11-38_44-47_standard_ee_axes"
    legacy = tmp_path / "umi_calibration1_trim.json"
    legacy.write_text(json.dumps(legacy_data), encoding="utf-8")
    base = Path(__file__).resolve().parents[2] / "Assets/Resources" / (RESOURCE + ".json")

    current_hands = load_hands(base, canonical)
    legacy_hands = load_hands(base, legacy)

    assert tuple(hand.role for hand in current_hands) == ("RightUMI", "LeftUMI")
    for new, old in zip(current_hands, legacy_hands, strict=True):
        assert new.serial == old.serial
        np.testing.assert_allclose(new.trimmed, old.trimmed, rtol=0, atol=1e-12)
    assert not np.allclose(current_hands[0].base, current_hands[0].trimmed)
    assert not np.allclose(current_hands[1].base, current_hands[1].trimmed)


@pytest.mark.parametrize("field", ["record_kind", "base_resource"])
def test_unknown_trim_metadata_is_rejected(field: str) -> None:
    example = Path(__file__).with_name("umi_calibration_trim.example.json")
    data = json.loads(example.read_text(encoding="utf-8"))
    data[field] = "unknown"

    with pytest.raises(ValidationError):
        TrimFile.model_validate(data)


@pytest.mark.parametrize("angle", [-181.0, 181.0])
def test_rotation_outside_unity_range_is_rejected(angle: float) -> None:
    with pytest.raises(ValidationError):
        Trim(translation_trim_m_xyz=(0, 0, 0), rotation_trim_deg_xyz=(angle, 0, 0))
