import pytest
import torch
from torchvision.transforms import functional

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import ImageCropResizeProcessorStep


@pytest.mark.parametrize("image_keys", [None, [], ["observation.images.head_cam"]])
def test_selected_images_resize_and_round_trip_without_changing_other_inputs(image_keys):
    head = "observation.images.head_cam"
    tactile = "observation.images.tactile_left_heatmap"
    observation = {
        head: torch.rand(1, 3, 12, 16),
        tactile: torch.rand(1, 3, 4, 16),
        "observation.state": torch.rand(1, 31),
    }
    step = ImageCropResizeProcessorStep(resize_size=(6, 8), image_keys=image_keys)
    restored = ImageCropResizeProcessorStep(**step.get_config())
    assert restored.image_keys == image_keys
    assert ("image_keys" in step.get_config()) == (image_keys is not None)
    output = restored.observation(observation)
    features = {
        PipelineFeatureType.OBSERVATION: {
            key: PolicyFeature(type=FeatureType.VISUAL, shape=tuple(observation[key].shape[1:]))
            for key in (head, tactile)
        }
    }
    transformed = restored.transform_features(features)[PipelineFeatureType.OBSERVATION]
    for key in (head, tactile):
        selected = image_keys is None or key in image_keys
        if selected:
            torch.testing.assert_close(output[key], functional.resize(observation[key], (6, 8)))
            assert tuple(transformed[key].shape) == (3, 6, 8)
        else:
            assert output[key] is observation[key]
            assert tuple(transformed[key].shape) == tuple(observation[key].shape[1:])
    assert output["observation.state"] is observation["observation.state"]
