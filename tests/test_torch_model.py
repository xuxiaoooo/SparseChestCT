"""Synthetic checks for optional training and NumPy export."""

import unittest

import numpy as np

from sparsechestct.scoring import embedding_stats, gate_loss

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None
else:
    from sparsechestct.torch_model import DSDHead, export_heads, fit_head


@unittest.skipIf(torch is None, "PyTorch is optional")
class TorchModelTests(unittest.TestCase):
    def test_initialization_and_penalties(self):
        head = DSDHead(torch.zeros(2), torch.ones(2))
        score, values, logits = head(torch.randn(9, 2))
        self.assertEqual(score.item(), 0)
        self.assertTrue((values == 0).all())
        self.assertTrue((logits == 1).all())
        with torch.no_grad():
            head.response.weight.fill_(0.5)
            head.gate.weight.fill_(0.25)
        for mask in [None, torch.arange(9) < 3, torch.ones(9, dtype=torch.bool)]:
            expected = gate_loss(logits.detach().numpy()[:, None], mask)[0]
            self.assertAlmostEqual(
                head.penalty(logits, mask).item(), 2.25 + expected, places=6
            )

    def test_train_and_export_two_heads(self):
        rng = np.random.default_rng(12)
        bags = [rng.normal(size=(n, 4)).astype("f") for n in (9, 18, 9, 27)]
        marks = [None, np.arange(18) < 5, None, None]
        heads = [
            fit_head(bags, [0, 1, 0, 0], marks, seed=seed, epochs=2)
            for seed in (2, 3)
        ]
        mean, scale = embedding_stats(bags)
        for head in heads:
            self.assertFalse(head.training)
            self.assertTrue(head.response.weight.detach().abs().sum() > 0)
            np.testing.assert_allclose(head.mean.numpy(), mean, atol=1e-6)
            np.testing.assert_allclose(head.scale.numpy(), scale, atol=1e-6)
        x = rng.normal(size=(18, 4)).astype("f")
        with torch.no_grad():
            results = [h(torch.from_numpy(x)) for h in heads]
        scores, values, gates = [torch.stack(t).numpy() for t in zip(*results)]
        model = export_heads(heads)
        np.testing.assert_allclose(model.gate_logits(x), gates.T, atol=1e-6)
        np.testing.assert_allclose(model.crop_values(x), values.mean(0), atol=1e-6)
        self.assertAlmostEqual(model.exhaustive_logit(x), scores.mean(), places=6)


if __name__ == "__main__":
    unittest.main()
