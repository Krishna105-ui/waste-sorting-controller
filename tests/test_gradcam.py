"""Grad-CAM (wsc/explain/gradcam.py) against what can be worked out by hand.

For a network that ends in "global average pooling -> linear layer", Grad-CAM on the last stage is
the class activation map divided by the number of positions, and the map before the ReLU adds up to
the class score minus its bias. Both are checked on the three architectures with random weights, so
no trained model is needed; the last test compares the trained classifiers with the predictions the
stage "classify" stored (skipped until that stage has run).
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.explain.gradcam import (GROUPS, Explainer, available_groups, enlarge, grad_cam, heat_overlay,  # noqa: E402
                                 stage_module, to_unit, top_fraction_mask)
from wsc.models.classifiers import build_classifier  # noqa: E402

ARCHS = ("wastecnn", "resnet18", "googlenet")
CROPS = REPO / "data" / "processed" / "sortwaste" / "crops" / "crops_test.npy"


def random_model(arch, seed=0):
    torch.manual_seed(seed)
    model = build_classifier(arch, 8)
    with torch.no_grad():                       # biases away from zero, so that "minus the bias" is tested
        model.fc.bias.copy_(torch.linspace(-0.5, 0.5, 8))
        model.fc.weight.mul_(20.0)              # the 0.01 initial scale would leave every score near zero
    return model.eval()


class TinyNet(nn.Module):
    """One convolution, global average pooling, a linear layer: small enough to follow by hand."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 2, 1, bias=False)
        self.fc = nn.Linear(2, 2)
        with torch.no_grad():
            self.conv.weight.copy_(torch.tensor([[[[1.0]]], [[[-1.0]]]]))      # map 0 = image, map 1 = -image
            self.fc.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 4.0]]))
            self.fc.bias.copy_(torch.tensor([0.5, -0.5]))

    def forward(self, x):
        return self.fc(self.conv(x).mean(dim=(2, 3)))


class GradCamByHandTest(unittest.TestCase):
    def test_tiny_network_by_hand(self):
        net = TinyNet().eval()
        x = torch.tensor([[[[1.0, 2.0], [3.0, -2.0]]]])
        # class 0: alpha = (2 / 4, 0) -> map = 0.5 * image; class 1: alpha = (0, 4 / 4) -> map = -image
        out0 = grad_cam(net, x, net.conv, classes=[0])
        np.testing.assert_allclose(out0["raw"][0].numpy(), [[0.5, 1.0], [1.5, -1.0]], atol=1e-6)
        out1 = grad_cam(net, x, net.conv, classes=[1])
        np.testing.assert_allclose(out1["raw"][0].numpy(), [[-1.0, -2.0], [-3.0, 2.0]], atol=1e-6)
        # scores: mean(image) = 1 -> y0 = 2 * 1 + 0.5, y1 = 4 * (-1) - 0.5
        np.testing.assert_allclose(out0["logits"][0].numpy(), [2.5, -4.5], atol=1e-6)
        self.assertEqual(int(grad_cam(net, x, net.conv)["classes"][0]), 0)      # None explains the prediction
        # after the ReLU and the scaling: class 0 keeps its positive positions, class 1 only the last one
        np.testing.assert_allclose(to_unit(out0["raw"].numpy())[0], [[1 / 3, 2 / 3], [1.0, 0.0]], atol=1e-6)
        np.testing.assert_allclose(to_unit(out1["raw"].numpy())[0], [[0.0, 0.0], [0.0, 1.0]], atol=1e-6)

    def test_map_adds_up_to_the_score_minus_the_bias(self):
        for arch in ARCHS:
            model = random_model(arch)
            x = torch.randn(3, 3, 128, 128, generator=torch.Generator().manual_seed(1))
            for classes in (None, [5, 0, 2]):
                out = grad_cam(model, x, stage_module(model, arch, "last"), classes)
                cls = out["classes"]
                score = out["logits"].gather(1, cls[:, None])[:, 0]
                expected = (score - model.fc.bias.detach()[cls]).numpy()
                self.assertGreater(float(np.abs(expected).max()), 0.05, arch)       # not a comparison of zeros
                np.testing.assert_allclose(out["raw"].sum(dim=(1, 2)).numpy(), expected, rtol=2e-4, atol=2e-4,
                                           err_msg=arch)

    def test_equals_the_class_activation_map(self):
        for arch in ARCHS:
            model = random_model(arch, seed=3)
            x = torch.randn(2, 3, 128, 128, generator=torch.Generator().manual_seed(2))
            module = stage_module(model, arch, "last")
            kept = {}
            handle = module.register_forward_hook(lambda _m, _i, o: kept.__setitem__("a", o.detach().clone()))
            with torch.no_grad():
                model(x)
            handle.remove()
            a = kept["a"]
            classes = [1, 6]
            cam = torch.einsum("nk,nkhw->nhw", model.fc.weight.detach()[classes], a) / (a.shape[2] * a.shape[3])
            out = grad_cam(model, x, module, classes)
            np.testing.assert_allclose(out["raw"].numpy(), cam.numpy(), rtol=2e-4, atol=2e-5, err_msg=arch)

    def test_resolution_of_the_two_stages(self):
        x = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(4))
        for arch, last, previous in (("resnet18", 4, 8), ("googlenet", 4, 8), ("wastecnn", 8, 16)):
            model = random_model(arch)
            self.assertEqual(tuple(grad_cam(model, x, stage_module(model, arch, "last"))["raw"].shape), (1, last, last))
            self.assertEqual(tuple(grad_cam(model, x, stage_module(model, arch, "previous"))["raw"].shape),
                             (1, previous, previous))

    def test_another_class_gives_another_map_and_weights_get_no_gradient(self):
        model = random_model("resnet18")
        x = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(5))
        module = stage_module(model, "resnet18", "last")
        a, b = grad_cam(model, x, module, [0])["raw"], grad_cam(model, x, module, [1])["raw"]
        self.assertGreater(float((a - b).abs().max()), 1e-4)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_refuses_training_mode_and_unknown_names(self):
        model = random_model("resnet18")
        with self.assertRaises(ValueError):
            stage_module(model, "resnet18", "first")
        with self.assertRaises(ValueError):
            stage_module(model, "vgg", "last")
        model.train()
        with self.assertRaises(RuntimeError):
            grad_cam(model, torch.zeros(1, 3, 128, 128), model.layer4)


class HeatmapHelpersTest(unittest.TestCase):
    def test_to_unit_scales_each_map_by_its_own_peak(self):
        raw = np.array([[[2.0, -1.0], [0.5, 4.0]], [[-1.0, -2.0], [-3.0, 0.0]]], dtype=np.float32)
        cam = to_unit(raw)
        np.testing.assert_allclose(cam[0], [[0.5, 0.0], [0.125, 1.0]])
        np.testing.assert_array_equal(cam[1], np.zeros((2, 2)))                 # no evidence for the class: all zero

    def test_enlarge_keeps_the_range_and_the_place_of_the_peak(self):
        cam = np.zeros((1, 4, 4), np.float32)
        cam[0, 0, 3] = 1.0                                                       # top right cell
        big = enlarge(cam, 128)
        self.assertEqual(big.shape, (1, 128, 128))
        self.assertTrue(0.0 <= big.min() and big.max() <= 1.0 + 1e-6)
        row, col = np.unravel_index(int(big[0].argmax()), big[0].shape)
        self.assertLess(row, 32)
        self.assertGreaterEqual(col, 96)

    def test_top_fraction_mask_marks_exactly_that_share(self):
        rng = np.random.default_rng(0)
        cam = rng.random((3, 20, 20)).astype(np.float32)
        for fraction in (0.0, 0.1, 0.25, 1.0):
            mask = top_fraction_mask(cam, fraction)
            self.assertTrue(np.all(mask.reshape(3, -1).sum(1) == round(fraction * 400)), fraction)
        mask = top_fraction_mask(cam, 0.1)
        self.assertGreaterEqual(cam[0][mask[0]].min(), cam[0][~mask[0]].max())   # the marked ones are the highest
        flat = top_fraction_mask(np.zeros((1, 4, 4), np.float32), 0.25)          # all equal: still exactly 4
        self.assertEqual(int(flat.sum()), 4)

    def test_overlay_leaves_unimportant_pixels_alone(self):
        rgb = np.full((8, 8, 3), 100, np.uint8)
        cam = np.zeros((8, 8), np.float32)
        cam[2, 3] = 1.0
        out = heat_overlay(rgb, cam)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.all(out[0, 0] == 100))
        self.assertTrue(np.any(out[2, 3] != 100))
        small = np.zeros((4, 4), np.float32)                                      # a map smaller than the crop is enlarged
        self.assertEqual(heat_overlay(rgb, small).shape, rgb.shape)


@unittest.skipUnless(available_groups() and CROPS.exists(),
                     "needs the trained classifiers and the prepared test crops: run 'train.bat classify'")
class TrainedClassifierTest(unittest.TestCase):
    def test_explainer_reproduces_the_stored_predictions(self):
        crops = np.load(CROPS, mmap_mode="r")
        idx = np.linspace(0, len(crops) - 1, 48).astype(int)
        for group in available_groups():
            stored = np.load(REPO / "reports" / "classify" / "data" / f"predictions_{group}.npz")["test"][idx]
            ex = Explainer(group, torch.device("cpu"))
            batch = np.asarray(crops[idx])
            p = ex.probabilities(batch)
            # the stage ran in float16 on the GPU, this runs in float32 on the CPU
            np.testing.assert_allclose(p, stored, atol=0.02, err_msg=group)
            out = ex.explain(batch[:6])
            np.testing.assert_allclose(out["probabilities"], p[:6], atol=1e-5, err_msg=group)
            np.testing.assert_array_equal(out["classes"], p[:6].argmax(1))
            self.assertEqual(out["cam"].shape, (6, 128, 128))
            self.assertIn(group, GROUPS)


if __name__ == "__main__":
    unittest.main()
