"""End-to-end checks with generated frames and no pretrained weights."""

import unittest
from importlib.util import find_spec

import numpy as np

from sparsechestct import DSDLinear, crop_grid, estimate, mask_frames, plan


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.random.default_rng(45).normal(size=(57, 12, 15))
        self.model = DSDLinear(
            mean=[[0.2]], scale=[[0.8]], gate_weight=[[0.3]], gate_bias=[0.4],
            response_weight=[[-1.1]], response_bias=[0.25], intercepts=[0.5],
        )
        self.a = np.arange(1, 10)

    def test_exact_crop_indices(self):
        grid = crop_grid(self.frames)
        self.assertEqual(grid.shape, (57, 3, 3, 4, 5))
        np.testing.assert_array_equal(grid[5, 1, 2], self.frames[5, 4:8, 10:15])

    def test_pre_encoding_selection(self):
        for design in ("systematic", "chain"):
            for cap in (9, 64, 128, 9 * len(self.frames)):
                counts = []
                reads = []

                def reader(indices):
                    reads.append(indices)
                    return self.frames[indices]

                def encode(crops):
                    counts.append(len(crops))
                    return crops.mean(axis=(1, 2))[:, None]

                result = estimate(
                    len(self.frames), reader, encode, self.model, self.a,
                    np.random.default_rng(6), budget=cap, design=design, batch_size=13,
                )
                q, t, c, w = plan(
                    len(self.frames), cap, self.a, np.random.default_rng(6), design=design
                )
                np.testing.assert_array_equal(q, result.quotas)
                self.assertEqual(len(reads), 1)
                np.testing.assert_array_equal(reads[0], np.unique(t))
                self.assertEqual(result.frames_read, len(np.unique(t)))
                self.assertEqual(result.crops_scored, cap)
                self.assertEqual(sum(counts), cap)
                self.assertLessEqual(max(counts), 13)
                full = crop_grid(self.frames).mean(axis=(-2, -1)).reshape(-1, 1)
                v = self.model.crop_values(full).reshape(-1, 9)
                self.assertAlmostEqual(result.logit, self.model.intercept + w @ v[t, c])
                if cap == len(full):
                    self.assertAlmostEqual(result.logit, self.model.exhaustive_logit(full))

    def test_mask_and_invalid_shapes(self):
        data = np.ones((1, 384, 384))
        x = mask_frames(data)
        self.assertEqual(x[0, 191, 191], 1)
        self.assertEqual(x[0, 0, 0], 0)
        self.assertEqual(data.min(), 1)
        with self.assertRaises(ValueError):
            mask_frames(data * 2)
        with self.assertRaises(ValueError):
            crop_grid(np.ones((2, 12, 13)))
        with self.assertRaises(ValueError):
            estimate(57, lambda ids: self.frames[:1], None, self.model, self.a,
                     np.random.default_rng(7))

    @unittest.skipUnless(find_spec("torchvision") and find_spec("torch"), "optional vision stack")
    def test_resnet_adapter(self):
        import torch
        from torchvision.models import resnet50
        from sparsechestct.encoder import frozen_encoder

        torch.manual_seed(42)
        net = resnet50(weights=None)
        net.fc = torch.nn.Identity()
        encode = frozen_encoder(net)
        crops = np.random.default_rng(37).random((2, 128, 128), dtype=np.float32)
        x = torch.from_numpy(crops[:, None]).repeat(1, 3, 1, 1)
        for channel, (mu, sd) in enumerate(zip((.485, .456, .406), (.229, .224, .225))):
            x[:, channel] = (x[:, channel] - mu) / sd
        with torch.inference_mode():
            reference = net.eval()(x).half().float().numpy()
        np.testing.assert_allclose(encode(crops), reference, rtol=1e-5, atol=1e-6)
