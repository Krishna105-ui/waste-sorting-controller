"""Detectors on a ResNet-18 backbone: WasteYOLO-R18 (anchor-free, YOLO-style heads) and
RetinaNet-R18 (anchor-based, focal loss). Layouts and parameter counts are those of the design
(docs/DESIGN.md sections 3.2 and 3.3), measured by the hardware probe.

Both take ImageNet-normalised images (B, 3, H, W) with H and W multiples of 32 (128 for RetinaNet's
P7) and return raw outputs; decoding to boxes is done by `decode_yolo` / `decode_retina`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .boxes import batched_nms
from .classifiers import ResNet18


class ResNet18Backbone(ResNet18):
    """ResNet-18 without its classifier: returns C2 (1/4), C3 (1/8), C4 (1/16), C5 (1/32).

    Layer names match the released ImageNet weights (load_imagenet_weights with the "fc." prefix
    ignored)."""

    def __init__(self):
        super().__init__(num_classes=1)
        del self.fc
        del self.dropout

    def forward(self, x):
        return self.features(x)


# --------------------------------------------------------------------------- #
# Building blocks (YOLOv8 style)
# --------------------------------------------------------------------------- #
class Conv(nn.Module):
    """Conv2d + batch norm + SiLU."""

    def __init__(self, c_in, c_out, k=1, s=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cv1 = Conv(c, c, 3)
        self.cv2 = Conv(c, c, 3)

    def forward(self, x):
        return self.cv2(self.cv1(x))


class C2f(nn.Module):
    """Cross-stage partial block: split, n bottlenecks on one half, concatenate every intermediate."""

    def __init__(self, c_in, c_out, n=1):
        super().__init__()
        self.c = c_out // 2
        self.cv1 = Conv(c_in, 2 * self.c, 1)
        self.m = nn.ModuleList(Bottleneck(self.c) for _ in range(n))
        self.cv2 = Conv((2 + n) * self.c, c_out, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """Spatial pyramid pooling, fast: three chained 5x5 max-pools, concatenated."""

    def __init__(self, c_in, c_out):
        super().__init__()
        c = c_in // 2
        self.cv1 = Conv(c_in, c, 1)
        self.cv2 = Conv(c * 4, c_out, 1)
        self.pool = nn.MaxPool2d(5, 1, 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        return self.cv2(torch.cat([x, y1, y2, self.pool(y2)], 1))


class PANNeck(nn.Module):
    """Top-down, then bottom-up fusion of C3, C4, C5 into P3, P4, P5 (strides 8, 16, 32)."""

    def __init__(self, c3=128, c4=256, c5=512, w=(128, 192, 256)):
        super().__init__()
        self.sppf = SPPF(c5, w[2])
        self.td4 = C2f(w[2] + c4, w[1])
        self.td3 = C2f(w[1] + c3, w[0])
        self.down3 = Conv(w[0], w[0], 3, 2)
        self.bu4 = C2f(w[0] + w[1], w[1])
        self.down4 = Conv(w[1], w[1], 3, 2)
        self.bu5 = C2f(w[1] + w[2], w[2])
        self.out_channels = w

    def forward(self, c3, c4, c5):
        p5 = self.sppf(c5)
        t4 = self.td4(torch.cat([F.interpolate(p5, size=c4.shape[-2:], mode="nearest"), c4], 1))
        p3 = self.td3(torch.cat([F.interpolate(t4, size=c3.shape[-2:], mode="nearest"), c3], 1))
        p4 = self.bu4(torch.cat([self.down3(p3), t4], 1))
        p5 = self.bu5(torch.cat([self.down4(p4), p5], 1))
        return p3, p4, p5


class YoloHead(nn.Module):
    """Anchor-free decoupled head. Per level: a box branch predicting, for each of the four sides,
    a distribution over reg_max bins of the distance from the anchor point (in strides); a class
    branch with one logit per class; optionally mask coefficients."""

    def __init__(self, num_classes, channels, reg_max=16, num_masks=0, strides=(8, 16, 32)):
        super().__init__()
        self.nc, self.reg_max, self.nm, self.strides = num_classes, reg_max, num_masks, strides
        c_box = max(16, channels[0] // 4, 4 * reg_max)
        c_cls = max(channels[0], min(num_classes, 100))
        self.box = nn.ModuleList(
            nn.Sequential(Conv(c, c_box, 3), Conv(c_box, c_box, 3), nn.Conv2d(c_box, 4 * reg_max, 1)) for c in channels)
        self.cls = nn.ModuleList(
            nn.Sequential(Conv(c, c_cls, 3), Conv(c_cls, c_cls, 3), nn.Conv2d(c_cls, num_classes, 1)) for c in channels)
        if num_masks:
            c_m = max(channels[0] // 4, num_masks)
            self.coef = nn.ModuleList(
                nn.Sequential(Conv(c, c_m, 3), Conv(c_m, c_m, 3), nn.Conv2d(c_m, num_masks, 1)) for c in channels)

    def initialize_biases(self, image_size=640):
        """Box branch bias 1 (every bin equally likely); class bias so that the first predicted
        probability is about 5 objects per (image_size x image_size) image spread over the classes."""
        for box, cls, s in zip(self.box, self.cls, self.strides):
            nn.init.constant_(box[-1].bias, 1.0)
            nn.init.constant_(cls[-1].bias, math.log(5 / self.nc / (image_size / s) ** 2))

    def forward(self, feats):
        out = []
        for i, f in enumerate(feats):
            parts = [self.box[i](f), self.cls[i](f)]
            if self.nm:
                parts.append(self.coef[i](f))
            out.append(torch.cat(parts, 1).flatten(2))
        return torch.cat(out, 2)  # (B, 4*reg_max + nc [+ nm], anchor points)


class ProtoNet(nn.Module):
    """Prototype masks at 1/4 resolution; an instance mask = sigmoid(coefficients . prototypes)."""

    def __init__(self, c_in, c_mid=64, num_masks=32):
        super().__init__()
        self.cv1 = Conv(c_in, c_mid, 3)
        self.up = nn.ConvTranspose2d(c_mid, c_mid, 2, 2)
        self.cv2 = Conv(c_mid, c_mid, 3)
        self.cv3 = Conv(c_mid, num_masks, 1)

    def forward(self, p3):
        return self.cv3(self.cv2(self.up(self.cv1(p3))))


class SemanticHead(nn.Module):
    """Per-pixel class logits at 1/4 resolution from P3 + upsampled P4 and P5 (+1 class: background)."""

    def __init__(self, channels, num_classes, c_mid=64):
        super().__init__()
        self.lat = nn.ModuleList(Conv(c, c_mid, 3) for c in channels)
        self.fuse = Conv(c_mid, c_mid, 3)
        self.out = nn.Conv2d(c_mid, num_classes + 1, 1)

    def forward(self, feats):
        size = feats[0].shape[-2:]
        x = sum(F.interpolate(lat(f), size=size, mode="bilinear", align_corners=False) if i else lat(f)
                for i, (lat, f) in enumerate(zip(self.lat, feats)))
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.out(self.fuse(x))


class WasteYOLO(nn.Module):
    """ResNet-18 backbone + PAN neck + anchor-free YOLO-style head (+ optional mask and semantic heads)."""

    strides = (8, 16, 32)

    def __init__(self, num_classes, instance_masks=False, semantic=False, num_masks=32, reg_max=16):
        super().__init__()
        self.nc, self.reg_max = num_classes, reg_max
        self.backbone = ResNet18Backbone()
        self.neck = PANNeck()
        ch = self.neck.out_channels
        self.head = YoloHead(num_classes, ch, reg_max=reg_max, num_masks=num_masks if instance_masks else 0)
        self.proto = ProtoNet(ch[0], num_masks=num_masks) if instance_masks else None
        self.semantic = SemanticHead(ch, num_classes) if semantic else None
        self.head.initialize_biases()

    def forward(self, x):
        _, c3, c4, c5 = self.backbone(x)
        feats = self.neck(c3, c4, c5)
        out = {"pred": self.head(feats), "shapes": [tuple(f.shape[-2:]) for f in feats],
               "input_size": tuple(x.shape[-2:])}
        if self.proto is not None:
            out["proto"] = self.proto(feats[0])
        if self.semantic is not None:
            out["semantic"] = self.semantic(feats)
        return out


def anchor_points(shapes, strides, device, dtype=torch.float32):
    """Centres of the grid cells of every level, in pixels, and the stride of each: (A, 2), (A, 1)."""
    points, stride_col = [], []
    for (h, w), s in zip(shapes, strides):
        ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=dtype), torch.arange(w, device=device, dtype=dtype),
                                indexing="ij")
        points.append(torch.stack([xs, ys], -1).reshape(-1, 2).add_(0.5).mul_(s))
        stride_col.append(torch.full((h * w, 1), float(s), device=device, dtype=dtype))
    return torch.cat(points), torch.cat(stride_col)


def distribution_to_distance(pred_dist, reg_max):
    """(B, A, 4*reg_max) logits -> (B, A, 4) expected distance in bins (softmax over the bins)."""
    b, a, _ = pred_dist.shape
    proj = torch.arange(reg_max, device=pred_dist.device, dtype=pred_dist.dtype)
    return pred_dist.view(b, a, 4, reg_max).softmax(-1) @ proj


def distance_to_box(points, ltrb):
    """Anchor points (A, 2) and distances left, top, right, bottom (..., A, 4) -> boxes x1 y1 x2 y2."""
    return torch.cat([points - ltrb[..., :2], points + ltrb[..., 2:]], -1)


def box_to_distance(points, boxes, limit):
    """Inverse of distance_to_box, clamped to [0, limit] (used for the distribution focal loss)."""
    return torch.cat([points - boxes[..., :2], boxes[..., 2:] - points], -1).clamp(0, limit)


@torch.no_grad()
def decode_yolo(out, nc, reg_max, conf=0.001, iou=0.6, max_det=100, pre_nms=3000, with_index=False):
    """Raw output of WasteYOLO -> per image (boxes (n, 4) in input pixels, scores (n,), classes (n,)),
    and with_index also the anchor point of each detection (to gather its mask coefficients)."""
    pred = out["pred"].float().permute(0, 2, 1)                     # (B, A, 4*reg_max + nc ...)
    points, stride = anchor_points(out["shapes"], WasteYOLO.strides, pred.device)
    boxes = distance_to_box(points, distribution_to_distance(pred[..., :4 * reg_max], reg_max) * stride)
    scores = pred[..., 4 * reg_max:4 * reg_max + nc].sigmoid()
    results = []
    for b in range(pred.shape[0]):
        flat = scores[b].flatten()
        keep = torch.nonzero(flat > conf).squeeze(1)
        if keep.numel() > pre_nms:
            keep = keep[flat[keep].topk(pre_nms).indices]
        anchor, cls = keep // nc, keep % nc
        bx, sc = boxes[b, anchor], flat[keep]
        k = batched_nms(bx, sc, cls, iou)[:max_det]
        results.append((bx[k], sc[k], cls[k], anchor[k]) if with_index else (bx[k], sc[k], cls[k]))
    return results


# --------------------------------------------------------------------------- #
# RetinaNet-R18
# --------------------------------------------------------------------------- #
class RetinaNet(nn.Module):
    """ResNet-18 + feature pyramid P3..P7 (256 channels) + two four-layer heads; 9 anchors per position."""

    strides = (8, 16, 32, 64, 128)

    def __init__(self, num_classes, fpn_channels=256, num_anchors=9, head_convs=4, prior=0.01):
        super().__init__()
        c = fpn_channels
        self.nc, self.na = num_classes, num_anchors
        self.backbone = ResNet18Backbone()
        self.lat3, self.lat4, self.lat5 = nn.Conv2d(128, c, 1), nn.Conv2d(256, c, 1), nn.Conv2d(512, c, 1)
        self.smooth3, self.smooth4, self.smooth5 = (nn.Conv2d(c, c, 3, 1, 1) for _ in range(3))
        self.p6 = nn.Conv2d(512, c, 3, 2, 1)
        self.p7 = nn.Conv2d(c, c, 3, 2, 1)

        def tower():
            layers = []
            for _ in range(head_convs):
                layers += [nn.Conv2d(c, c, 3, 1, 1), nn.ReLU(inplace=True)]
            return nn.Sequential(*layers)

        self.cls_tower, self.box_tower = tower(), tower()
        self.cls_out = nn.Conv2d(c, num_anchors * num_classes, 3, 1, 1)
        self.box_out = nn.Conv2d(c, num_anchors * 4, 3, 1, 1)
        for m in (*self.cls_tower, *self.box_tower, self.cls_out, self.box_out):
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        nn.init.constant_(self.cls_out.bias, -math.log((1 - prior) / prior))

    def forward(self, x):
        _, c3, c4, c5 = self.backbone(x)
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p6 = self.p6(c5)
        p7 = self.p7(F.relu(p6))
        feats = [self.smooth3(p3), self.smooth4(p4), self.smooth5(p5), p6, p7]
        b = x.shape[0]
        # (B, A*C, H, W) -> (B, H*W*A, C): location-major, then anchor, matching retina_anchors()
        cls = torch.cat([self.cls_out(self.cls_tower(f)).permute(0, 2, 3, 1).reshape(b, -1, self.nc) for f in feats], 1)
        box = torch.cat([self.box_out(self.box_tower(f)).permute(0, 2, 3, 1).reshape(b, -1, 4) for f in feats], 1)
        return {"cls": cls, "box": box, "shapes": [tuple(f.shape[-2:]) for f in feats]}


def retina_anchors(shapes, strides=RetinaNet.strides, device="cpu", sizes=None,
                   scales=(1.0, 2 ** (1 / 3), 2 ** (2 / 3)), ratios=(0.5, 1.0, 2.0)):
    """Anchor boxes (N, 4) in pixels: per level base size 4 x stride, three scales x three aspect
    ratios (height / width), centred on the grid cells; order location-major, then anchor."""
    sizes = sizes or [4 * s for s in strides]
    out = []
    for (h, w), s, size in zip(shapes, strides, sizes):
        cell = []
        for r in ratios:
            for k in scales:
                area = (size * k) ** 2
                bw = math.sqrt(area / r)
                cell.append([-bw / 2, -bw * r / 2, bw / 2, bw * r / 2])
        cell = torch.tensor(cell, device=device)                                   # (9, 4)
        ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        centres = torch.stack([xs, ys, xs, ys], -1).reshape(-1, 1, 4).float().add(0.5).mul(s)
        out.append((centres + cell[None]).reshape(-1, 4))
    return torch.cat(out)


BOX_CODER_WEIGHTS = (1.0, 1.0, 1.0, 1.0)


def encode_boxes(anchors, boxes, weights=BOX_CODER_WEIGHTS):
    """Offsets (dx, dy, dw, dh) of boxes relative to anchors (the R-CNN parameterisation)."""
    aw, ah = anchors[:, 2] - anchors[:, 0], anchors[:, 3] - anchors[:, 1]
    ax, ay = anchors[:, 0] + aw / 2, anchors[:, 1] + ah / 2
    bw, bh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    bx, by = boxes[:, 0] + bw / 2, boxes[:, 1] + bh / 2
    return torch.stack([weights[0] * (bx - ax) / aw, weights[1] * (by - ay) / ah,
                        weights[2] * torch.log(bw / aw), weights[3] * torch.log(bh / ah)], 1)


def decode_boxes(anchors, deltas, weights=BOX_CODER_WEIGHTS, clip=math.log(1000 / 16)):
    aw, ah = anchors[..., 2] - anchors[..., 0], anchors[..., 3] - anchors[..., 1]
    ax, ay = anchors[..., 0] + aw / 2, anchors[..., 1] + ah / 2
    dx, dy = deltas[..., 0] / weights[0], deltas[..., 1] / weights[1]
    dw, dh = (deltas[..., 2] / weights[2]).clamp(max=clip), (deltas[..., 3] / weights[3]).clamp(max=clip)
    cx, cy, w, h = ax + dx * aw, ay + dy * ah, aw * torch.exp(dw), ah * torch.exp(dh)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


@torch.no_grad()
def decode_retina(out, anchors, conf=0.001, iou=0.5, max_det=100, per_level=1000):
    """Raw output of RetinaNet -> per image (boxes, scores, classes); top candidates per level, then NMS."""
    cls, box = out["cls"].float(), out["box"].float()
    nc = cls.shape[-1]
    sizes = [h * w * 9 for h, w in out["shapes"]]
    results = []
    for b in range(cls.shape[0]):
        bx_all, sc_all, cl_all = [], [], []
        start = 0
        for n in sizes:
            scores = cls[b, start:start + n].sigmoid().flatten()
            keep = torch.nonzero(scores > conf).squeeze(1)
            if keep.numel() > per_level:
                keep = keep[scores[keep].topk(per_level).indices]
            a = keep // nc + start
            bx_all.append(decode_boxes(anchors[a], box[b, a]))
            sc_all.append(scores[keep])
            cl_all.append(keep % nc)
            start += n
        bx, sc, cl = torch.cat(bx_all), torch.cat(sc_all), torch.cat(cl_all)
        k = batched_nms(bx, sc, cl, iou)[:max_det]
        results.append((bx[k], sc[k], cl[k]))
    return results
