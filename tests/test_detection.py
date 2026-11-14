"""Detection building blocks against hand computations and brute force (CPU, about 20 seconds)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from wsc.data.detection import pack_targets, warp_with_boxes  # noqa: E402
from wsc.evaluation.detection import evaluate_detections, interpolated_ap, iou_matrix  # noqa: E402
from wsc.models.boxes import batched_nms, box_iou, complete_iou, nms  # noqa: E402
from wsc.models.classifiers import count_parameters  # noqa: E402
from wsc.models.detection import (RetinaNet, WasteYOLO, anchor_points, box_to_distance, decode_boxes,  # noqa: E402
                                  distance_to_box, distribution_to_distance, encode_boxes, retina_anchors)
from wsc.train.detection_losses import (RetinaLoss, YoloLoss, distribution_focal_loss, retina_assign,  # noqa: E402
                                        task_aligned_assign)


def random_boxes(n, seed, size=100.0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, size, (n, 2))
    wh = rng.uniform(5, size / 2, (n, 2))
    return np.concatenate([xy, xy + wh], 1)


class BoxGeometryTest(unittest.TestCase):
    def test_iou_torch_equals_numpy(self):
        a, b = random_boxes(30, 0), random_boxes(20, 1)
        np.testing.assert_allclose(box_iou(torch.tensor(a), torch.tensor(b)).numpy(), iou_matrix(a, b), atol=1e-12)

    def test_iou_by_hand(self):
        self.assertAlmostEqual(float(iou_matrix([[0, 0, 2, 2]], [[1, 1, 3, 3]])[0, 0]), 1 / 7)
        self.assertEqual(float(iou_matrix([[0, 0, 1, 1]], [[2, 2, 3, 3]])[0, 0]), 0.0)

    def test_complete_iou_by_hand(self):
        a, b = torch.tensor([[0.0, 0, 2, 2]]), torch.tensor([[1.0, 1, 3, 3]])
        # IoU 1/7, centre distance^2 = 2, enclosing diagonal^2 = 18, same aspect ratio: v = 0
        self.assertAlmostEqual(float(complete_iou(a, b)[0]), 1 / 7 - 2 / 18, places=5)
        self.assertAlmostEqual(float(complete_iou(a, a)[0]), 1.0, places=5)
        self.assertLess(float(complete_iou(torch.tensor([[0.0, 0, 1, 1]]), torch.tensor([[5.0, 5, 6, 6]]))[0]), 0.0)
        # aspect-ratio term: same centre, 2x1 against 1x2
        wide, tall = torch.tensor([[0.0, 0.5, 2, 1.5]]), torch.tensor([[0.5, 0.0, 1.5, 2]])
        iou = 1 / 3
        v = 4 / math.pi ** 2 * (math.atan(0.5) - math.atan(2.0)) ** 2
        self.assertAlmostEqual(float(complete_iou(wide, tall)[0]), iou - v * v / (v - iou + 1), places=5)

    def test_nms_equals_a_plain_greedy_loop(self):
        boxes, scores = random_boxes(60, 2), np.random.default_rng(3).random(60)
        expected, alive = [], list(np.argsort(-scores))
        while alive:
            i = alive.pop(0)
            expected.append(i)
            alive = [j for j in alive if iou_matrix(boxes[i:i + 1], boxes[j:j + 1])[0, 0] <= 0.5]
        got = nms(torch.tensor(boxes), torch.tensor(scores), 0.5).tolist()
        self.assertEqual(got, [int(i) for i in expected])

    def test_batched_nms_keeps_overlapping_boxes_of_different_classes(self):
        boxes = torch.tensor([[0.0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]])
        scores = torch.tensor([0.9, 0.8, 0.7])
        self.assertEqual(sorted(batched_nms(boxes, scores, torch.tensor([0, 0, 1]), 0.5).tolist()), [0, 2])


class AveragePrecisionTest(unittest.TestCase):
    def test_ap_by_hand(self):
        # two ground-truth boxes; detections: hit (0.9), miss (0.8), hit (0.7)
        ap, recall, precision = interpolated_ap([1, 0, 1], 2)
        np.testing.assert_allclose(recall, [0.5, 0.5, 1.0])
        np.testing.assert_allclose(precision, [1.0, 0.5, 2 / 3])
        self.assertAlmostEqual(ap, (51 * 1.0 + 50 * (2 / 3)) / 101)
        self.assertEqual(interpolated_ap([], 3)[0], 0.0)
        self.assertTrue(math.isnan(interpolated_ap([1], 0)[0]))

    def test_evaluator_end_to_end(self):
        gt = [{"boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float), "classes": np.array([0, 0])},
              {"boxes": np.array([[0, 0, 10, 10]], float), "classes": np.array([1])}]
        perfect = [{"boxes": g["boxes"], "scores": np.ones(len(g["classes"])), "classes": g["classes"]} for g in gt]
        r = evaluate_detections(perfect, gt, n_classes=3)
        self.assertEqual((r["map50"], r["map50_95"]), (1.0, 1.0))
        self.assertTrue(math.isnan(r["ap50_per_class"][2]))                # class 2 has no ground truth
        self.assertEqual(r["n_gt"], [2, 1, 0])
        # a duplicate of a found box is a false positive; wrong class finds nothing
        dup = [{"boxes": np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float), "scores": np.array([0.9, 0.8]),
                "classes": np.array([0, 0])}, {"boxes": np.array([[0, 0, 10, 10]], float), "scores": np.array([0.9]),
                                              "classes": np.array([0])}]
        r = evaluate_detections(dup, gt, n_classes=3)
        # class 0: hit (0.9), FP (0.9, other image), FP (0.8) -> recall 0.5 at precision 1
        self.assertAlmostEqual(r["ap50_per_class"][0], 51 / 101)
        self.assertEqual(r["ap50_per_class"][1], 0.0)

    def test_iou_thresholds(self):
        # one box found with IoU 0.6 exactly: counts at 0.50, 0.55, 0.60, not above
        gt = [{"boxes": np.array([[0, 0, 10, 10]], float), "classes": np.array([0])}]
        det = [{"boxes": np.array([[0, 0, 10, 6]], float), "scores": np.array([1.0]), "classes": np.array([0])}]
        r = evaluate_detections(det, gt, n_classes=1)
        self.assertAlmostEqual(r["map50"], 1.0)
        self.assertAlmostEqual(r["map50_95"], 0.3)


class AssignmentAndCodingTest(unittest.TestCase):
    def test_distance_coding_round_trip(self):
        points = torch.tensor([[5.0, 5.0], [20.0, 12.0]])
        boxes = torch.tensor([[1.0, 2.0, 9.0, 11.0], [15.0, 4.0, 30.0, 14.0]])
        np.testing.assert_allclose(distance_to_box(points, box_to_distance(points, boxes, 100)).numpy(), boxes.numpy())
        logits = torch.full((1, 1, 64), -30.0)
        for side, b in enumerate((3, 0, 7, 15)):
            logits[0, 0, side * 16 + b] = 30.0
        np.testing.assert_allclose(distribution_to_distance(logits, 16)[0, 0].numpy(), [3, 0, 7, 15], atol=1e-4)

    def test_anchor_points(self):
        pts, stride = anchor_points([(2, 3), (1, 2)], (8, 16), "cpu")
        self.assertEqual(pts[:3].tolist(), [[4.0, 4.0], [12.0, 4.0], [20.0, 4.0]])
        self.assertEqual(pts[-1].tolist(), [24.0, 8.0])
        self.assertEqual(stride.squeeze(1).tolist(), [8.0] * 6 + [16.0] * 2)

    def test_distribution_focal_loss(self):
        target = torch.tensor([[2.0, 2.0, 2.0, 2.0]])
        sharp = torch.full((1, 4, 16), -10.0)
        sharp[:, :, 2] = 10.0
        flat = torch.zeros(1, 4, 16)
        self.assertLess(float(distribution_focal_loss(sharp, target, 16)), 1e-6)
        self.assertAlmostEqual(float(distribution_focal_loss(flat, target, 16)), math.log(16), places=5)

    def test_task_aligned_assignment(self):
        points, _ = anchor_points([(4, 4)], (8,), "cpu")                   # 16 points in a 32x32 image
        gt = torch.tensor([[[0.0, 0.0, 16.0, 16.0]]])                       # covers the four top-left points
        pd_boxes = gt.expand(1, 16, 4).clone()
        pd_scores = torch.full((1, 16, 3), 0.5)
        tb, ts, fg = task_aligned_assign(pd_scores, pd_boxes, points, torch.tensor([[2]]), gt,
                                         torch.tensor([[True]]), topk=10)
        self.assertEqual(torch.nonzero(fg[0]).squeeze(1).tolist(), [0, 1, 4, 5])
        np.testing.assert_allclose(ts[0, fg[0]].numpy(), np.tile([0, 0, 1.0], (4, 1)), atol=1e-5)
        self.assertEqual(float(ts[0, ~fg[0]].abs().sum()), 0.0)
        np.testing.assert_allclose(tb[0, 0].numpy(), [0, 0, 16, 16])

    def test_retina_assignment_and_box_coding(self):
        anchors = torch.tensor([[0.0, 0, 10, 10], [50, 50, 60, 60], [0, 0, 10, 15], [0, 0, 20, 20]])
        gt = torch.tensor([[0.0, 0, 10, 10], [0, 0, 0, 0]])
        match = retina_assign(anchors, gt, torch.tensor([True, False]))
        # identical: positive; far: negative; IoU 0.667: positive; IoU 0.25: negative
        self.assertEqual(match.tolist(), [0, -1, 0, -1])
        match = retina_assign(torch.tensor([[0.0, 0, 10, 10], [0, 0, 10, 22]]), torch.tensor([[0.0, 0, 10, 23]]),
                              torch.tensor([True]))
        self.assertEqual(match.tolist(), [-2, 0])           # 0.43: ignored; the best anchor is kept
        boxes = torch.tensor([[3.0, 4.0, 13.0, 30.0], [50, 55, 70, 60]])
        anchors = torch.tensor([[0.0, 0, 10, 20], [52, 52, 64, 64]])
        np.testing.assert_allclose(decode_boxes(anchors, encode_boxes(anchors, boxes)).numpy(), boxes.numpy(), atol=1e-4)

    def test_retina_anchor_layout(self):
        a = retina_anchors([(1, 1)], strides=(8,))
        self.assertEqual(a.shape, (9, 4))
        widths, heights = a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
        np.testing.assert_allclose((widths * heights).numpy()[:3], [32 ** 2, 32 ** 2 * 2 ** (2 / 3), 32 ** 2 * 2 ** (4 / 3)],
                                   rtol=1e-5)
        np.testing.assert_allclose((heights / widths).numpy()[::3], [0.5, 1.0, 2.0], rtol=1e-5)


class AugmentationGeometryTest(unittest.TestCase):
    def test_identity_and_flip(self):
        x = torch.rand(2, 3, 32, 64)
        boxes = [np.array([[4.0, 6.0, 20.0, 18.0]]), np.zeros((0, 4))]
        one, zero = torch.ones(2), torch.zeros(2)
        out, kept, _ = warp_with_boxes(x, boxes, one, zero, zero, one, one)
        torch.testing.assert_close(out, x, atol=1e-5, rtol=0)
        np.testing.assert_allclose(kept[0].numpy(), boxes[0], atol=1e-5)
        self.assertEqual(kept[1].shape, (0, 4))
        out, kept, _ = warp_with_boxes(x, boxes, one, zero, zero, -one, one)
        torch.testing.assert_close(out, torch.flip(x, dims=[3]), atol=1e-5, rtol=0)
        np.testing.assert_allclose(kept[0].numpy(), [[44.0, 6.0, 60.0, 18.0]], atol=1e-4)

    def test_a_drawn_box_moves_with_its_label(self):
        x = torch.zeros(1, 3, 64, 128)
        x[:, :, 20:36, 40:72] = 1.0                       # a white box (x 40-72, y 20-36)
        box = [np.array([[40.0, 20.0, 72.0, 36.0]])]
        s, tx, ty = torch.tensor([1.3]), torch.tensor([0.2]), torch.tensor([-0.1])
        out, kept, _ = warp_with_boxes(x, box, s, tx, ty, torch.ones(1), -torch.ones(1))
        x1, y1, x2, y2 = kept[0][0].tolist()
        inside = out[0, 0, int(y1) + 2:int(y2) - 2, int(x1) + 2:int(x2) - 2]
        self.assertGreater(float(inside.mean()), 0.95)
        self.assertLess(float(out[0, 0].sum() - out[0, 0, int(y1):int(y2) + 1, int(x1):int(x2) + 1].sum()), 2.0)
        self.assertAlmostEqual((x2 - x1) / 32, 1.3, places=4)

    def test_boxes_pushed_out_of_the_picture_are_dropped(self):
        x = torch.zeros(1, 3, 32, 32)
        box = [np.array([[0.0, 0.0, 8.0, 8.0], [12.0, 12.0, 20.0, 20.0]])]
        _, kept, idx = warp_with_boxes(x, box, torch.ones(1), torch.tensor([0.9]), torch.zeros(1), torch.ones(1),
                                       torch.ones(1))
        self.assertEqual(idx[0].tolist(), [0, 1][:len(idx[0])])
        targets, mask = pack_targets([np.zeros((0, 4)), np.ones((2, 4))], [np.zeros(0), np.array([3, 4])], "cpu")
        self.assertEqual(tuple(targets.shape), (2, 2, 5))
        self.assertEqual(mask.tolist(), [[False, False], [True, True]])


class OverfitTest(unittest.TestCase):
    """Each detector, its loss and its decoder can learn one tiny batch."""

    def overfit(self, model, loss_fn, x, targets, mask, steps=60):
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        first = last = None
        for _ in range(steps):
            out = model(x)
            loss = loss_fn(out)[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = float(loss) if first is None else first
            last = float(loss)
        return first, last

    def test_wasteyolo(self):
        torch.manual_seed(0)
        model = WasteYOLO(3).train()
        self.assertEqual(count_parameters(WasteYOLO(8)), 14_870_680)
        x = torch.randn(2, 3, 64, 96)
        targets = torch.tensor([[[1.0, 8, 8, 40, 30]], [[2.0, 50, 20, 90, 60]]])
        mask = torch.ones(2, 1, dtype=torch.bool)
        first, last = self.overfit(model, lambda out: YoloLoss(3)(out, targets, mask), x, targets, mask)
        self.assertLess(last, 0.3 * first)

    def test_retinanet(self):
        torch.manual_seed(0)
        model = RetinaNet(3).train()
        self.assertEqual(count_parameters(RetinaNet(8)), 19_916_460)
        x = torch.randn(1, 3, 128, 128)
        targets = torch.tensor([[[1.0, 10, 10, 50, 40]]])
        mask = torch.ones(1, 1, dtype=torch.bool)
        anchors = retina_anchors([(16, 16), (8, 8), (4, 4), (2, 2), (1, 1)])
        first, last = self.overfit(model, lambda out: RetinaLoss(3)(out, anchors, targets, mask), x, targets, mask)
        self.assertLess(last, 0.3 * first)


if __name__ == "__main__":
    unittest.main()
