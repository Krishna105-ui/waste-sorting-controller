"""Segmentation pieces: metrics by hand, mask warping, mask AP, the multi-task loss (CPU, about 20 seconds)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.data.segmentation import SegmentationSet, warp_masks  # noqa: E402
from wsc.evaluation.detection import evaluate_detections  # noqa: E402
from wsc.evaluation.segmentation import area_purity, confusion, mask_iou, scores  # noqa: E402
from wsc.models.detection import WasteYOLO  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from wsc.train.detection_losses import SegmentationLoss, dice_loss, image_mask_loss  # noqa: E402

ZW = REPO / "data" / "processed" / "zerowaste_f"


class SemanticMetricsTest(unittest.TestCase):
    def test_confusion_and_scores_by_hand(self):
        target = np.array([[0, 0, 1, 1], [2, 2, 255, 1]])
        pred = np.array([[0, 1, 1, 1], [2, 0, 0, 2]])
        cm = confusion(pred, target, 3)
        np.testing.assert_array_equal(cm, [[1, 1, 0], [0, 2, 1], [1, 0, 1]])
        s = scores(cm)
        # IoU: background 1/(1+1+1), class 1: 2/(2+1+1), class 2: 1/(1+1+1)
        np.testing.assert_allclose(s["iou"], [1 / 3, 0.5, 1 / 3])
        np.testing.assert_allclose(s["dice"], [0.5, 2 / 3, 0.5])
        self.assertAlmostEqual(s["miou_classes"], (0.5 + 1 / 3) / 2)
        self.assertEqual(s["pixels"], 7)

    def test_mask_iou_and_area_purity(self):
        a = np.zeros((2, 4, 4), bool)
        a[0, :2, :2] = True
        a[1, :, :] = True
        b = np.zeros((1, 4, 4), bool)
        b[0, :2, :] = True
        np.testing.assert_allclose(mask_iou(a, b), [[0.5], [0.5]])
        self.assertEqual(mask_iou(np.zeros((0, 4, 4), bool), b).shape, (0, 1))
        self.assertAlmostEqual(area_purity(np.array([[0, 2, 2, 1], [255, 2, 0, 0]]), [2]), 3 / 4)
        self.assertTrue(np.isnan(area_purity(np.zeros((2, 2)), [1])))

    def test_dice_loss(self):
        target = torch.tensor([[[0, 1], [1, 255]]])
        perfect = torch.full((1, 2, 2, 2), -20.0)
        perfect[0, 0, 0, 0] = perfect[0, 1, 0, 1] = perfect[0, 1, 1, 0] = 20.0
        self.assertLess(float(dice_loss(perfect, target)), 1e-3)
        # all wrong: per class Dice = (0 + 1) / (3 + 1) with the smoothing constant 1, loss 1 - 0.25
        self.assertAlmostEqual(float(dice_loss(-perfect, target)), 0.75, places=5)


class MaskWarpTest(unittest.TestCase):
    def test_identity_flip_and_outside(self):
        m = torch.randint(0, 5, (2, 6, 8), dtype=torch.uint8)
        eye = torch.tensor([[1.0, 0, 0], [0, 1, 0]]).repeat(2, 1, 1)
        torch.testing.assert_close(warp_masks(m, eye), m)
        flip = torch.tensor([[-1.0, 0, 0], [0, 1, 0]]).repeat(2, 1, 1)
        torch.testing.assert_close(warp_masks(m, flip), torch.flip(m, dims=[2]))
        zoom_out = torch.tensor([[2.0, 0, 0], [0, 2, 0]]).repeat(2, 1, 1)     # shows twice the area
        out = warp_masks(m, zoom_out)
        self.assertTrue(bool((out[:, 0, :] == 255).all()))                     # the border came from outside
        self.assertTrue(bool((out[:, 2:4, 2:6] != 255).all()))


class MaskAveragePrecisionTest(unittest.TestCase):
    def test_precomputed_ious_replace_box_iou(self):
        gt = [{"boxes": np.array([[0, 0, 10, 10]], float), "classes": np.array([0])}]
        # the box matches perfectly, the mask overlaps only 0.4: mask AP@0.5 must be 0
        det = [{"boxes": np.array([[0, 0, 10, 10]], float), "scores": np.array([0.9]), "classes": np.array([0])}]
        self.assertEqual(evaluate_detections(det, gt, 1)["map50"], 1.0)
        self.assertEqual(evaluate_detections(det, gt, 1, ious=[np.array([[0.4]])])["map50"], 0.0)
        self.assertEqual(evaluate_detections(det, gt, 1, ious=[np.array([[0.8]])])["map50"], 1.0)


@unittest.skipUnless((ZW / "val.json").exists(), "no prepared ZeroWaste-f data: run 'train.bat prepare' first")
class SegmentationSetTest(unittest.TestCase):
    def test_polygon_masks_agree_with_the_semantic_masks(self):
        ds = SegmentationSet(ZW / "val.json", ZW / "images" / "val", ZW / "sem_seg" / "val", limit=12, seed=0)
        agree = total = 0
        for i in range(len(ds)):
            sem = ds.semantic(i, (ds.width, ds.height))
            inst = ds.instance_masks(i, (ds.width, ds.height))
            self.assertEqual(len(inst), len(ds.classes[i]))
            for m, c in zip(inst, ds.classes[i]):
                vals = sem[m > 0]
                if len(vals) > 20:
                    total += 1
                    agree += int(np.bincount(vals).argmax() == c + 1)
        self.assertGreater(total, 20)
        self.assertGreaterEqual(agree / total, 0.9)
        sem_small, inst_small = ds.read_extras(0)
        self.assertEqual(sem_small.shape, (90, 160))
        self.assertEqual(inst_small.shape[1:], (90, 160))


class SegmentationLossTest(unittest.TestCase):
    def test_multitask_model_overfits_one_batch(self):
        torch.manual_seed(0)
        model = WasteYOLO(3, instance_masks=True, semantic=True).train()
        x = torch.randn(2, 3, 64, 96)
        targets = torch.tensor([[[1.0, 8, 8, 40, 30]], [[2.0, 50, 20, 90, 60]]])
        mask = torch.ones(2, 1, dtype=torch.bool)
        inst = torch.zeros(2, 1, 16, 24, dtype=torch.uint8)
        inst[0, 0, 3:7, 3:9] = 1
        inst[1, 0, 6:14, 13:22] = 1
        sem = torch.zeros(2, 16, 24, dtype=torch.long)
        sem[0][inst[0, 0] > 0] = 2
        sem[1][inst[1, 0] > 0] = 3
        loss_fn = SegmentationLoss(3)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        first = None
        for _ in range(60):
            loss, parts = loss_fn(model(x), targets, mask, sem, inst)
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = first or (float(loss.detach()), parts)
        self.assertLess(float(loss.detach()), 0.3 * first[0])
        self.assertLess(parts["mask"], 0.5 * first[1]["mask"])
        self.assertLess(parts["semantic"], 0.5 * first[1]["semantic"])

    def test_per_image_mask_loss_equals_the_batched_formula(self):
        """The memory-saving per-image computation (checkpointed) must give the same loss and the
        same gradients as the direct batched formula over all positives of the batch."""
        g = torch.Generator().manual_seed(3)
        b, a, nm, h, w, m = 3, 50, 8, 12, 20, 4
        coef = torch.randn(b, a, nm, generator=g, dtype=torch.float64, requires_grad=True)
        proto = torch.randn(b, nm, h, w, generator=g, dtype=torch.float64, requires_grad=True)
        inst = (torch.rand(b, m, h, w, generator=g) > 0.6).to(torch.uint8)
        fg = torch.rand(b, a, generator=g) > 0.7
        fg[1] = False                                                     # an image without positives
        gt_idx = torch.randint(0, m, (b, a), generator=g)
        xy = torch.rand(b, a, 2, generator=g, dtype=torch.float64) * torch.tensor([w, h])
        box = torch.cat([xy, xy + torch.rand(b, a, 2, generator=g, dtype=torch.float64) * 8], -1)

        bi, ai = torch.nonzero(fg, as_tuple=True)                          # the formula used before
        logits = torch.einsum("nk,nkhw->nhw", coef[bi, ai], proto[bi])
        gt = inst[bi, gt_idx[bi, ai]].to(torch.float64)
        bx = box[bi, ai]
        xs = torch.arange(w, dtype=torch.float64)[None, None, :] + 0.5
        ys = torch.arange(h, dtype=torch.float64)[None, :, None] + 0.5
        inside = ((xs >= bx[:, 0, None, None]) & (xs <= bx[:, 2, None, None])
                  & (ys >= bx[:, 1, None, None]) & (ys <= bx[:, 3, None, None])).to(torch.float64)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, gt, reduction="none")
        reference = ((bce * inside).sum((1, 2)) / inside.sum((1, 2)).clamp(min=1.0)).mean()
        ref_grads = torch.autograd.grad(reference, (coef, proto))

        total = 0.0
        for j in range(b):
            if fg[j].any():
                total = total + checkpoint(image_mask_loss, coef[j][fg[j]], proto[j], inst[j], gt_idx[j][fg[j]],
                                           box[j][fg[j]], use_reentrant=False)
        per_image = total / int(fg.sum())
        grads = torch.autograd.grad(per_image, (coef, proto))
        self.assertAlmostEqual(float(per_image), float(reference), places=10)
        for got, want in zip(grads, ref_grads):
            self.assertTrue(torch.allclose(got, want, atol=1e-12))


if __name__ == "__main__":
    unittest.main()
