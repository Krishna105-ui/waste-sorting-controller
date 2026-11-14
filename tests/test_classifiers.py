"""Classifier networks, GPU augmentation, the trainer and paired bootstrap (CPU only, a few seconds)."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.data.augment import CropAugment, affine_matrices, eval_transform, to_unit_float, warp  # noqa: E402
from wsc.evaluation.classification import evaluate, paired_bootstrap_by_group  # noqa: E402
from wsc.models.classifiers import (GoogLeNet, ResNet18, WasteCNN, build_classifier, count_parameters,  # noqa: E402
                                    load_imagenet_weights)
from wsc.train.classifier import lr_factor, parameter_groups, predict_logits, train_classifier  # noqa: E402

PRETRAINED = REPO / "models" / "pretrained"


class ArchitectureTest(unittest.TestCase):
    def test_parameter_counts_match_the_design(self):
        """docs/DESIGN.md section 3.4, measured by the hardware probe for 8 classes."""
        self.assertEqual(count_parameters(build_classifier("wastecnn", 8)), 1_175_272)
        self.assertEqual(count_parameters(build_classifier("resnet18", 8)), 11_180_616)
        self.assertEqual(count_parameters(build_classifier("googlenet", 8)), 5_608_104)

    def test_output_shapes(self):
        for name, size in (("wastecnn", 64), ("resnet18", 128), ("googlenet", 128)):
            model = build_classifier(name, 8).eval()
            with torch.no_grad():
                self.assertEqual(tuple(model(torch.randn(2, 3, size, size)).shape), (2, 8), name)

    def test_wastecnn_switches(self):
        plain = WasteCNN(8, batch_norm=False, dropout=0.0)
        self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d) for m in plain.modules()))
        self.assertTrue(all(m.bias is not None for m in plain.modules() if isinstance(m, torch.nn.Conv2d)))
        maps = WasteCNN(8).eval().feature_maps(torch.randn(1, 3, 64, 64))
        self.assertEqual([tuple(m.shape[1:]) for m in maps], [(32, 32, 32), (64, 16, 16), (128, 8, 8), (256, 4, 4)])
        a, b = WasteCNN(8, init="he"), WasteCNN(8, init="xavier")
        self.assertNotAlmostEqual(float(a.stages[0][0].weight.std()), float(b.stages[0][0].weight.std()), places=3)
        with self.assertRaises(ValueError):
            WasteCNN(8, init="orthogonal")

    def test_googlenet_input_transform(self):
        """With transform_input the ImageNet normalisation becomes (x - 0.5) / 0.5."""
        net = GoogLeNet(8, transform_input=True)
        pixel = torch.rand(1, 3, 4, 4)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        torch.testing.assert_close(net._transform_input((pixel - mean) / std), (pixel - 0.5) / 0.5)

    @unittest.skipUnless((PRETRAINED / "resnet18-f37072fd.pth").exists(), "run tools/download_weights.py first")
    def test_imagenet_weights_load_into_every_layer(self):
        full = ResNet18(1000)
        report = load_imagenet_weights(full, PRETRAINED / "resnet18-f37072fd.pth", ignore_prefixes=())
        statistics = sum(b.numel() for n, b in full.named_buffers() if not n.endswith("num_batches_tracked"))
        self.assertEqual(statistics, 9_600)                       # running mean and variance of 4,800 channels
        self.assertEqual(report["parameter_values_copied"], 11_689_512)        # every parameter of ResNet-18
        self.assertEqual(report["values_copied"], 11_689_512 + statistics)     # this file has no step counters
        released = torch.load(PRETRAINED / "resnet18-f37072fd.pth", map_location="cpu", weights_only=True)
        torch.testing.assert_close(full.layer3[1].conv2.weight, released["layer3.1.conv2.weight"])
        eight = ResNet18(8)
        report = load_imagenet_weights(eight, PRETRAINED / "resnet18-f37072fd.pth")
        self.assertEqual(report["ignored"], ["fc"])
        google = GoogLeNet(1000, transform_input=True)
        report = load_imagenet_weights(google, PRETRAINED / "googlenet-1378be20.pth", ignore_prefixes=("aux1.", "aux2."))
        self.assertEqual(report["ignored"], ["aux1", "aux2"])
        # Every parameter of GoogLeNet without its auxiliary heads; this file also carries the 57
        # batch-norm step counters (one scalar per layer), which count as copied values.
        self.assertEqual(report["parameter_values_copied"], 6_624_904)
        self.assertEqual(report["values_copied"], 6_624_904 + sum(b.numel() for b in google.buffers()))
        with self.assertRaises(ValueError):
            load_imagenet_weights(WasteCNN(8), PRETRAINED / "resnet18-f37072fd.pth")


class AugmentTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.randint(0, 256, (3, 16, 16, 3), dtype=torch.uint8)

    def test_identity_warp_is_exact(self):
        img = to_unit_float(self.x)
        theta = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]).repeat(3, 1, 1)
        torch.testing.assert_close(warp(img, theta), img, atol=1e-5, rtol=0)

    def test_quarter_turn_equals_rot90(self):
        img = to_unit_float(self.x)
        theta = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]).repeat(3, 1, 1)
        torch.testing.assert_close(warp(img, theta), torch.rot90(img, 1, dims=(2, 3)), atol=1e-5, rtol=0)

    def test_random_matrices_respect_the_ranges(self):
        gen = torch.Generator().manual_seed(0)
        theta = affine_matrices(2000, gen, torch.device("cpu"))
        linear = theta[:, :, :2]
        side = torch.sqrt(torch.abs(torch.det(linear)))          # geometric mean of sx and sy
        self.assertTrue(bool((side <= 1.0 + 1e-6).all()) and bool((side >= 0.7 * math.sqrt(0.75) - 1e-6).all()))
        flips = (torch.det(linear) < 0).float().mean()
        self.assertAlmostEqual(float(flips), 0.5, delta=0.05)
        # The window centre moves at most 1 - (smallest window side) = 1 - 0.7 * sqrt(0.75).
        self.assertTrue(bool((theta[:, :, 2].abs() <= 1.0 - 0.7 * math.sqrt(0.75) + 1e-6).all()))

    def test_modes(self):
        gen = torch.Generator().manual_seed(1)
        none = CropAugment(8, "none")(self.x, gen)
        torch.testing.assert_close(none, eval_transform(self.x, 8))
        self.assertEqual(tuple(none.shape), (3, 3, 8, 8))
        full = CropAugment(16, "full")
        a = full(self.x, torch.Generator().manual_seed(5))
        b = full(self.x, torch.Generator().manual_seed(5))
        torch.testing.assert_close(a, b)
        self.assertFalse(torch.allclose(a, full(self.x, torch.Generator().manual_seed(6))))
        with self.assertRaises(ValueError):
            CropAugment(8, "heavy")

    def test_eval_transform_is_the_imagenet_normalisation(self):
        white = torch.full((1, 4, 4, 3), 255, dtype=torch.uint8)
        out = eval_transform(white, 2)
        expected = (1.0 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
        torch.testing.assert_close(out[0, :, 0, 0], expected)


class TrainerTest(unittest.TestCase):
    def test_learning_rate_schedule(self):
        self.assertAlmostEqual(lr_factor(0, 10, 100), 0.1)
        self.assertAlmostEqual(lr_factor(9, 10, 100), 1.0)
        self.assertAlmostEqual(lr_factor(10, 10, 100), 1.0)
        self.assertAlmostEqual(lr_factor(55, 10, 100), 0.5)
        self.assertAlmostEqual(lr_factor(100, 10, 100), 0.0)
        values = [lr_factor(s, 10, 100) for s in range(10, 100)]
        self.assertTrue(all(b <= a for a, b in zip(values, values[1:])))

    def test_no_weight_decay_on_biases_and_batch_norm(self):
        groups = parameter_groups(WasteCNN(8), 5e-4)
        self.assertTrue(all(p.ndim > 1 for p in groups[0]["params"]))
        self.assertTrue(all(p.ndim <= 1 for p in groups[1]["params"]))
        self.assertEqual(groups[1]["weight_decay"], 0.0)

    def synthetic(self, n, seed):
        """Crops whose class decides the colour: class 0 reddish, class 1 bluish."""
        rng = np.random.default_rng(seed)
        y = rng.integers(0, 2, n)
        x = rng.integers(0, 60, (n, 16, 16, 3)).astype(np.uint8)
        x[y == 0, :, :, 0] += 150
        x[y == 1, :, :, 2] += 150
        return x, y

    def run_once(self, tmp, name):
        torch.manual_seed(0)
        model = WasteCNN(2, widths=(8, 8, 8, 8), dropout=0.0)
        train, val = self.synthetic(192, 1), self.synthetic(64, 2)
        cfg = {"num_classes": 2, "input_size": 16, "epochs": 3, "batch_size": 32, "lr": 0.05, "momentum": 0.9,
               "nesterov": True, "weight_decay": 5e-4, "warmup_epochs": 1, "label_smoothing": 0.1,
               "class_weighting": "balanced", "augmentation": "full", "amp": False, "seed": 7}
        summary = train_classifier(model, {"train": train, "val": val, "probe": np.arange(64)}, cfg,
                                   Path(tmp) / name, Path(tmp) / f"{name}_ckpt", torch.device("cpu"), log=lambda m: None)
        return model, summary, val

    def test_trainer_learns_a_simple_task_and_repeats_with_the_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, first, val = self.run_once(tmp, "a")
            _, second, _ = self.run_once(tmp, "b")
            self.assertEqual(first["status"], "finished")
            self.assertGreater(first["best"]["val_macro_f1"], 0.95)
            self.assertEqual(first["last"]["val_loss"], second["last"]["val_loss"])
            self.assertTrue((Path(tmp) / "a_ckpt" / "best.pt").exists())
            self.assertFalse((Path(tmp) / "a_ckpt" / "last.pt").exists())
            self.assertTrue((Path(tmp) / "a" / "metrics.csv").exists())
            # Prediction keeps the requested order even for unsorted indices.
            logits = predict_logits(model, val[0], 16, torch.device("cpu"), indices=[5, 1, 3], amp=False)
            reference = predict_logits(model, val[0], 16, torch.device("cpu"), amp=False)
            np.testing.assert_allclose(logits, reference[[5, 1, 3]], atol=1e-5)


class PairedBootstrapTest(unittest.TestCase):
    def test_identical_models_differ_by_exactly_zero(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 3, 300)
        pred = np.where(rng.random(300) < 0.6, y, rng.integers(0, 3, 300))
        out = paired_bootstrap_by_group(y, pred, pred, np.arange(300) // 3, 3, n_boot=300, seed=1)
        self.assertEqual(out["macro_f1"]["ci"], [0.0, 0.0])
        self.assertEqual(out["macro_f1"]["share_not_better"], 1.0)

    def test_a_better_model_has_a_positive_difference(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 4, 800)
        good = np.where(rng.random(800) < 0.8, y, rng.integers(0, 4, 800))
        poor = np.where(rng.random(800) < 0.4, y, rng.integers(0, 4, 800))
        out = paired_bootstrap_by_group(y, good, poor, np.arange(800) // 4, 4, n_boot=500, seed=3)
        expected = evaluate(y, good, 4)["macro_f1"] - evaluate(y, poor, 4)["macro_f1"]
        self.assertAlmostEqual(out["macro_f1"]["difference"], expected)
        self.assertGreater(out["macro_f1"]["ci"][0], 0.0)
        self.assertLess(out["macro_f1"]["share_not_better"], 0.01)


if __name__ == "__main__":
    unittest.main()
