"""GoalDataset goal sampling across DataLoader workers."""

import numpy as np
import torch

from stable_worldmodel.data.dataset import Dataset, GoalDataset


class _Steps(Dataset):
    """50 episodes of 200 steps whose pixels hold the step index."""

    def __init__(self):
        lengths = np.full(50, 200)
        super().__init__(
            lengths, np.arange(50) * 200, frameskip=1, num_steps=1
        )

    @property
    def column_names(self):
        return ['pixels', 'step']

    def _load_slice(self, ep, start, end):
        steps = torch.arange(start, end)
        return {'pixels': steps.float()[:, None], 'step': steps}


def _goal_dataset():
    return GoalDataset(
        _Steps(),
        goal_probabilities=(0.0, 1.0, 0.0, 0.0),
        gamma=0.9,
        seed=0,
        goal_keys={'pixels': 'goal_pixels'},
    )


def test_goal_dataset_workers_draw_different_goals():
    """Each worker gets a copy of the dataset; they must not all draw the same
    goal offsets."""
    loader = torch.utils.data.DataLoader(
        _goal_dataset(),
        batch_size=1,
        num_workers=2,
        generator=torch.Generator().manual_seed(0),
    )
    offsets = []
    for i, batch in enumerate(loader):
        offsets.append(int(batch['goal_pixels'].item() - batch['step'].item()))
        if i == 11:
            break
    # batches alternate between worker 0 and worker 1
    assert offsets[0::2] != offsets[1::2]


def test_goal_dataset_main_process_uses_seeded_rng():
    """Outside a DataLoader worker, goals come from ``rng`` (seeded by
    ``seed``), so single-process sampling is reproducible."""
    first, second = _goal_dataset(), _goal_dataset()
    assert first._goal_rng() is first.rng
    assert [first[i]['goal_pixels'].item() for i in range(10)] == [
        second[i]['goal_pixels'].item() for i in range(10)
    ]
