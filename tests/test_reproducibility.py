"""Focused RNG regressions; no training data or GPU required."""

import random
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from utils.reproducibility import seed_everything, dataloader_seed_kwargs
from utils.sampling import sample_k_shot


class RandomViews(Dataset):
    def __len__(self):
        return 24

    def __getitem__(self, index):
        return index, random.random(), float(np.random.random()), torch.rand(())


def collect(seed, workers, extra_model_draws=0):
    seed_everything(seed)
    loader = DataLoader(RandomViews(), batch_size=4, shuffle=True,
                        num_workers=workers, persistent_workers=workers > 0,
                        **dataloader_seed_kwargs(seed))
    torch.rand(extra_model_draws)
    epochs = []
    for _ in range(2):
        batches = list(loader)
        epochs.append([torch.cat([batch[i] for batch in batches]) for i in range(4)])
    return epochs


class ReproducibilityTests(unittest.TestCase):
    def test_all_rngs_and_weight_initialization_repeat(self):
        def run():
            seed_everything(42)
            return random.random(), np.random.random(), nn.Linear(4, 3).weight.detach().clone()
        first, second = run(), run()
        self.assertEqual(first[:2], second[:2])
        self.assertTrue(torch.equal(first[2], second[2]))

    def test_workers_and_augmentations_repeat_without_repeating_epochs(self):
        for workers in (0, 2):
            with self.subTest(workers=workers):
                first, second = collect(42, workers), collect(42, workers)
                for epoch_a, epoch_b in zip(first, second):
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(epoch_a, epoch_b)))
                self.assertFalse(torch.equal(first[0][0], first[1][0]))
                self.assertFalse(torch.equal(first[0][2], first[1][2]))
                self.assertFalse(torch.equal(first[0][0], collect(100, workers)[0][0]))

    def test_shuffle_is_independent_of_model_rng_consumption(self):
        first, second = collect(42, 0), collect(42, 0, extra_model_draws=1000)
        for epoch_a, epoch_b in zip(first, second):
            self.assertTrue(torch.equal(epoch_a[0], epoch_b[0]))

    def test_k_shot_is_independent_of_global_rng_and_architecture(self):
        x = torch.arange(100).reshape(100, 1)
        y = torch.arange(5).repeat_interleave(20)
        seed_everything(42)
        first = sample_k_shot(x, y, 3, seed=42)
        seed_everything(999)
        nn.Linear(8, 32)
        second = sample_k_shot(x, y, 3, seed=42)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, second)))


if __name__ == "__main__":
    unittest.main()
