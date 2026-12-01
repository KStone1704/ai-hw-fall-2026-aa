"""Small deterministic checks for the study's attack and statistics."""

import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from attacks import attack
from run_study import fgsm_from_gradient, load_models, summarize


class StudyTests(unittest.TestCase):
    def test_pixel_bounds_and_budget(self):
        x = torch.tensor([[[[0., .02, .5, .99, 1.]]]])
        g = torch.tensor([[[[-1., 1., 0., 1., -1.]]]])
        adv = fgsm_from_gradient(x, g, .15)
        self.assertTrue(torch.allclose(adv, torch.tensor([[[[0., .17, .5, 1., .85]]]])))
        self.assertLessEqual(float((adv - x).abs().max()), .150001)

    def test_zero_epsilon(self):
        x = torch.rand(2, 1, 3, 3)
        self.assertTrue(torch.equal(fgsm_from_gradient(x, torch.randn_like(x), 0), x))

    def test_matches_original_fgsm(self):
        torch.manual_seed(9)
        net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 3)).double()
        x = torch.rand(3, 1, 2, 2, dtype=torch.float64).requires_grad_(True)
        y = torch.tensor([0, 1, 2])
        grad = torch.autograd.grad(F.cross_entropy(net(x), y), x)[0]
        expected = attack(net, x, y, "fgsm", .05)
        self.assertTrue(torch.equal(fgsm_from_gradient(x, grad, .05), expected))

    def test_directional_derivative(self):
        torch.manual_seed(11)
        net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 3)).double()
        x = torch.full((2, 1, 2, 2), .5, dtype=torch.float64, requires_grad=True)
        y = torch.tensor([0, 1])
        loss = F.cross_entropy(net(x), y, reduction="none")
        grad = torch.autograd.grad(loss.sum(), x)[0]
        adv = fgsm_from_gradient(x, grad, 1e-5)
        actual = F.cross_entropy(net(adv), y, reduction="none") - loss
        prediction = (grad * (adv - x)).flatten(1).sum(1)
        self.assertTrue(torch.allclose(actual, prediction, rtol=1e-4, atol=1e-9))

    def test_metric_denominators(self):
        p = np.array([1., -1., 1., 0.])
        a = np.array([2., -2., -1., 0.])
        error = np.array([True, False, True, False])
        src = np.array([True, True, False, False])
        r = summarize(p, a, error, src, np.ones(4))
        self.assertEqual(r["target_error_rate"], .5)
        self.assertEqual(r["conditional_target_error_given_source_error"], .5)
        self.assertEqual(r["sign_eligible_count"], 3)
        self.assertAlmostEqual(r["sign_agreement"], 2 / 3)

    def test_checkpoint_identity_and_eval(self):
        models, evidence = load_models(Path(__file__).parent / "checkpoints")
        self.assertEqual([evidence[n]["parameters"] for n in ("mlp", "cnn", "transformer")],
                         [100975, 101129, 100970])
        self.assertTrue(all(not m.training for m in models.values()))
        self.assertTrue(all(not p.requires_grad for m in models.values() for p in m.parameters()))


if __name__ == "__main__":
    unittest.main()

# This project was completed with assistance from OpenAI Codex.
