"""Core mathematical and API checks, all on CPU."""

import unittest
from unittest.mock import patch

import torch

from rbn import RBN, create_dataset


class RBNTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.x = torch.randn(13, 2)

    def test_shared_parameters_and_batch_shape(self):
        model = RBN([2, 8, 3], depth=2, embedding="sinusoidal", max_depth=2)
        before = [id(p) for p in model.parameters()]
        a = model(self.x)
        b = model(self.x, depth=7)
        self.assertEqual(a.shape, (13, 3))
        self.assertFalse(torch.allclose(a, b))
        self.assertEqual(before, [id(p) for p in model.parameters()])
        torch.testing.assert_close(model(self.x[:1]), a[:1])

    def test_depth_sampling_is_per_batch_and_training_only(self):
        model = RBN([2, 8, 1], train_depths=(2, 5), depth=3)
        with patch("rbn.model.random.randint", return_value=5) as draw:
            torch.testing.assert_close(model(self.x), model(self.x, depth=5))
            model.eval()
            torch.testing.assert_close(model(self.x), model(self.x, depth=3))
            draw.assert_called_once_with(2, 5)

    def test_sparse_composition_matches_explicit_contraction(self):
        for topk in (None, 1, 2, 4):
            with self.subTest(topk=topk):
                model = RBN([2, 6, 1], dictionary_size=4, topk=topk, embedding="none")
                layer = model.eval().cell.cell
                x = torch.rand(13, 6) - 0.5
                b = layer.b_splines(x)
                torch.testing.assert_close(b.sum(-1), torch.ones_like(x))
                p = layer.router(x)
                if topk:
                    weights, indices = p.topk(topk, dim=-1)
                    if topk > 1:
                        weights = weights / weights.sum(-1, keepdim=True)
                    p = torch.zeros_like(p).scatter(-1, indices, weights)
                expected = torch.einsum("bit,btk,oitk->bo", b, p, layer.spline_dictionary)
                torch.testing.assert_close(layer(x)[0], expected)

    def test_sparse_router_gets_gradients(self):
        model = RBN([2, 8, 1], topk=1, depth=2)
        model(self.x).square().mean().backward()
        grad = model.cell.cell.router.net[0].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_act_remainder_and_forced_stop(self):
        model = RBN([2, 8, 1], act=True, depth=6)
        with torch.no_grad():
            model.halting_layer[0].weight.zero_()
            model.halting_layer[0].bias.zero_()
        # Each step proposes p=0.5. The threshold is crossed on step two.
        result = model(self.x, return_info=True)
        torch.testing.assert_close(result.updates, torch.full((13,), 2.0))
        torch.testing.assert_close(result.halting_mass, torch.ones(13))
        self.assertAlmostEqual(result.ponder_cost.item(), 2.5)
        result.ponder_cost.backward()
        self.assertNotEqual(model.halting_layer[0].bias.grad.item(), 0)
        forced = model(self.x, depth=1, return_info=True)
        torch.testing.assert_close(forced.updates, torch.ones(13))
        torch.testing.assert_close(forced.halting_mass, torch.ones(13))

    def test_act_skips_halted_samples(self):
        model = RBN([2, 8, 1], act=True, depth=4)
        sizes = []
        handle = model.cell.register_forward_hook(lambda m, inp, out: sizes.append(len(inp[0])))

        # Halt the first sample immediately, leave all others active until the cap.
        def halt(x):
            probs = x.new_full((len(x), 1), 0.1)
            if len(x) == len(self.x):
                probs[0] = 1
            return probs

        with patch.object(model.halting_layer, "forward", side_effect=halt):
            result = model(self.x, return_info=True)
        handle.remove()
        self.assertEqual(sizes, [13, 12, 12, 12])
        self.assertEqual(result.updates.tolist(), [1] + [4] * 12)
        torch.testing.assert_close(result.halting_mass, torch.ones(13))

    def test_single_profile_and_fit(self):
        data = create_dataset(lambda x: x[:, 0] * x[:, 1], train_num=48, test_num=16)
        model = RBN([2, 8, 1], dictionary_size=1, depth=2)
        for opt in ("AdamW", "SGD", "LBFGS"):
            history = model.fit(data, steps=2, opt=opt, batch=24)
            self.assertEqual(len(history["test_rmse"]), 2)
            self.assertTrue(torch.isfinite(torch.tensor(history["train_rmse"])).all())
        self.assertEqual(model(data["test_input"]).shape, (16, 1))

    def test_plot_restores_training_mode_and_router_hooks(self):
        import matplotlib.pyplot as plt

        model = RBN([2, 6, 1], depth=3, dictionary_size=4)
        fig = model.plot(self.x)
        self.addCleanup(plt.close, fig)
        self.assertTrue(model.training)
        self.assertEqual(len(model.cell.cell.router._forward_hooks), 0)
        self.assertEqual(fig.axes[0].images[0].get_array().shape, (4, 3))

    def test_invalid_configuration(self):
        for kwargs in (
            {"depth": 0},
            {"topk": 9},
            {"train_depths": (3, 2)},
            {"train_depths": (1, 4), "act": True},
            {"halting_threshold": 1},
            {"width": [2, 5, 1], "embedding": "sinusoidal"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RBN(**kwargs)
        with self.assertRaisesRegex(ValueError, "embedding size"):
            RBN([2, 8, 1], depth=2, max_depth=2)(self.x, depth=3)
        with self.assertRaisesRegex(ValueError, "shape"):
            RBN([2, 8, 1])(torch.ones(3, 3))


if __name__ == "__main__":
    unittest.main()
