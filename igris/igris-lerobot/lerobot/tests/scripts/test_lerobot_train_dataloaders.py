import unittest
from types import SimpleNamespace

import torch

from lerobot.datasets.sampler import compute_sampler_state
from lerobot.scripts.lerobot_train import make_dataloaders


class _Dataset(torch.utils.data.Dataset):
    episodes = [0]
    absolute_to_relative_idx = None
    meta = SimpleNamespace(
        episodes={"dataset_from_index": [0], "dataset_to_index": [3]},
        has_language_columns=False,
    )

    def __len__(self):
        return 3

    def __getitem__(self, index):
        return {"index": index}


class MakeDataloadersTest(unittest.TestCase):
    def test_resume_state_accounts_for_dropped_last_batch(self):
        self.assertEqual(
            compute_sampler_state(5, 105, 10, 2, drop_last=True),
            {"epoch": 1, "start_index": 0},
        )

    def test_training_drops_incomplete_batch_but_eval_keeps_it(self):
        cfg = SimpleNamespace(
            trainable_config=SimpleNamespace(drop_n_last_frames=0),
            dataset=SimpleNamespace(streaming=False),
            num_workers=0,
            batch_size=2,
            seed=0,
            resume=False,
            max_eval_samples=0,
            prefetch_factor=4,
            persistent_workers=True,
            dataloader_multiprocessing_context=None,
        )
        dims = SimpleNamespace(device_type="cpu", dp_world_size=1)

        train_loader, eval_loader = make_dataloaders(cfg, _Dataset(), _Dataset(), 0, dims)

        self.assertEqual([len(batch["index"]) for batch in train_loader], [2])
        self.assertEqual([len(batch["index"]) for batch in eval_loader], [2, 1])


if __name__ == "__main__":
    unittest.main()
