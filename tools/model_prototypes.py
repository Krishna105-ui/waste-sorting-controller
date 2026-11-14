"""Design prototypes of every network planned for this project.

These PyTorch definitions exist for ONE purpose: to pin down layer layouts,
parameter counts and memory needs before the C++ (LibTorch) implementation is
written, and to measure whether each design fits this laptop's GPU
(see tools/hardware_probe.py). They are never used for training or inference
in the project; the trained models are the C++ ones under src/.

PyTorch and LibTorch share the same backend library, so parameter counts,
activation memory and kernel timings measured here carry over to C++.

Layer names of ResNet18 / GoogLeNet follow the torchvision layout on purpose,
so ImageNet weights can be mapped onto the C++ modules name-by-name.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class Conv(nn.Module):
    """Conv2d + BatchNorm + SiLU (the unit used by the detector neck and heads)."""

    def __init__(self, c_in, c_out, k=1, s=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.downsample = None
        if stride != 1 or c_in != c_out:
            self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + idt, inplace=True)


class ResNet18Backbone(nn.Module):
    """ResNet-18 trunk. forward() returns C2 (1/4), C3 (1/8), C4 (1/16), C5 (1/32)."""

    channels = (64, 128, 256, 512)

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x)), inplace=True))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


# --------------------------------------------------------------------------- #
# Classification models
# --------------------------------------------------------------------------- #
class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = ResNet18Backbone()
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        c5 = self.backbone(x)[-1]
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(c5, 1), 1))


class BNConv(nn.Module):
    def __init__(self, c_in, c_out, **kw):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, bias=False, **kw)
        self.bn = nn.BatchNorm2d(c_out, eps=0.001)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)


class Inception(nn.Module):
    """GoogLeNet inception module: 1x1 | 1x1->3x3 | 1x1->3x3 | pool->1x1, concatenated."""

    def __init__(self, c_in, c1, c3r, c3, c5r, c5, cp):
        super().__init__()
        self.branch1 = BNConv(c_in, c1, kernel_size=1)
        self.branch2 = nn.Sequential(BNConv(c_in, c3r, kernel_size=1), BNConv(c3r, c3, kernel_size=3, padding=1))
        self.branch3 = nn.Sequential(BNConv(c_in, c5r, kernel_size=1), BNConv(c5r, c5, kernel_size=3, padding=1))
        self.branch4 = nn.Sequential(nn.MaxPool2d(3, 1, 1, ceil_mode=True), BNConv(c_in, cp, kernel_size=1))

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], 1)


class GoogLeNet(nn.Module):
    """GoogLeNet / Inception-v1 with batch norm, no auxiliary classifiers."""

    def __init__(self, num_classes, dropout=0.2):
        super().__init__()
        self.conv1 = BNConv(3, 64, kernel_size=7, stride=2, padding=3)
        self.maxpool1 = nn.MaxPool2d(3, 2, ceil_mode=True)
        self.conv2 = BNConv(64, 64, kernel_size=1)
        self.conv3 = BNConv(64, 192, kernel_size=3, padding=1)
        self.maxpool2 = nn.MaxPool2d(3, 2, ceil_mode=True)
        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = nn.MaxPool2d(3, 2, ceil_mode=True)
        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.maxpool2(self.conv3(self.conv2(self.maxpool1(self.conv1(x)))))
        x = self.maxpool3(self.inception3b(self.inception3a(x)))
        x = self.inception4e(self.inception4d(self.inception4c(self.inception4b(self.inception4a(x)))))
        x = self.inception5b(self.inception5a(self.maxpool4(x)))
        return self.fc(self.dropout(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)))


class WasteCNN(nn.Module):
    """Small from-scratch CNN: the vehicle for the regularisation / initialisation ablations.

    Four stages of (conv3x3-BN-ReLU) x2 + max-pool. Batch norm and dropout are
    switchable so the same network serves every controlled experiment.
    """

    def __init__(self, num_classes, widths=(32, 64, 128, 256), batch_norm=True, dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            for _ in range(2):
                layers.append(nn.Conv2d(c_in, w, 3, 1, 1, bias=not batch_norm))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(w))
                layers.append(nn.ReLU(inplace=True))
                c_in = w
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, num_classes)

    def forward(self, x):
        x = F.adaptive_avg_pool2d(self.features(x), 1)
        return self.fc(self.dropout(torch.flatten(x, 1)))


# --------------------------------------------------------------------------- #
# Detector / segmenter: YOLO-style heads on a ResNet-18 backbone
# --------------------------------------------------------------------------- #
class Bottleneck(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cv1 = Conv(c, c, 3)
        self.cv2 = Conv(c, c, 3)

    def forward(self, x):
        return self.cv2(self.cv1(x))


class C2f(nn.Module):
    """Cross-stage partial block used by YOLOv8: split, n bottlenecks, concatenate everything."""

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
    """Spatial pyramid pooling (fast): three chained 5x5 max-pools, concatenated."""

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
    """Top-down then bottom-up feature fusion (PAN-FPN). Outputs P3, P4, P5."""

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
    """Anchor-free decoupled head: per level a box branch (DFL bins), a class branch
    and, optionally, a mask-coefficient branch."""

    def __init__(self, num_classes, channels, reg_max=16, num_masks=0):
        super().__init__()
        self.nc, self.reg_max, self.nm = num_classes, reg_max, num_masks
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

    def forward(self, feats):
        out = []
        for i, f in enumerate(feats):
            parts = [self.box[i](f), self.cls[i](f)]
            if self.nm:
                parts.append(self.coef[i](f))
            out.append(torch.cat(parts, 1).flatten(2))
        return torch.cat(out, 2)  # (B, 4*reg_max + nc [+ nm], total anchor points)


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
    """Per-pixel class logits at 1/4 resolution from the fused pyramid (P3 + upsampled P4, P5)."""

    def __init__(self, channels, num_classes, c_mid=64):
        super().__init__()
        self.lat = nn.ModuleList(Conv(c, c_mid, 3) for c in channels)
        self.fuse = Conv(c_mid, c_mid, 3)
        self.out = nn.Conv2d(c_mid, num_classes + 1, 1)  # +1 = background

    def forward(self, feats):
        size = feats[0].shape[-2:]
        x = sum(F.interpolate(l(f), size=size, mode="bilinear", align_corners=False) if i else l(f)
                for i, (l, f) in enumerate(zip(self.lat, feats)))
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.out(self.fuse(x))


class WasteYOLO(nn.Module):
    """The main model: ResNet-18 backbone + PAN neck + YOLO-style anchor-free heads.

    instance_masks=True  adds mask coefficients + prototype masks (instance segmentation)
    semantic=True        adds the semantic segmentation head
    Both off             plain object detector
    """

    def __init__(self, num_classes, instance_masks=False, semantic=False, num_masks=32):
        super().__init__()
        self.backbone = ResNet18Backbone()
        self.neck = PANNeck()
        ch = self.neck.out_channels
        self.head = YoloHead(num_classes, ch, num_masks=num_masks if instance_masks else 0)
        self.proto = ProtoNet(ch[0], num_masks=num_masks) if instance_masks else None
        self.semantic = SemanticHead(ch, num_classes) if semantic else None

    def forward(self, x):
        _, c3, c4, c5 = self.backbone(x)
        feats = self.neck(c3, c4, c5)
        out = {"pred": self.head(feats)}
        if self.proto is not None:
            out["proto"] = self.proto(feats[0])
        if self.semantic is not None:
            out["semantic"] = self.semantic(feats)
        return out


# --------------------------------------------------------------------------- #
# Second detection architecture: RetinaNet (anchor-based, focal loss)
# --------------------------------------------------------------------------- #
class RetinaNet(nn.Module):
    """RetinaNet with a ResNet-18 backbone and a feature pyramid P3..P7."""

    def __init__(self, num_classes, fpn_channels=256, num_anchors=9, head_convs=4):
        super().__init__()
        c = fpn_channels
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
        self.nc = num_classes

    def forward(self, x):
        _, c3, c4, c5 = self.backbone(x)
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p6 = self.p6(c5)
        p7 = self.p7(F.relu(p6))
        feats = [self.smooth3(p3), self.smooth4(p4), self.smooth5(p5), p6, p7]
        cls = torch.cat([self.cls_out(self.cls_tower(f)).flatten(2) for f in feats], 2)
        box = torch.cat([self.box_out(self.box_tower(f)).flatten(2) for f in feats], 2)
        return {"cls": cls, "box": box}


# --------------------------------------------------------------------------- #
# Sequence and generative models
# --------------------------------------------------------------------------- #
class StreamLSTM(nn.Module):
    """Stacked LSTM over per-window stream features; predicts the next window's composition
    and a contamination score."""

    def __init__(self, num_features, num_classes, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(num_features, hidden, layers, batch_first=True, dropout=dropout)
        self.composition = nn.Linear(hidden, num_classes)
        self.alert = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        last = h[:, -1]
        return {"composition": self.composition(last), "alert": self.alert(last)}


class ConditionalVAE(nn.Module):
    """Convolutional VAE on 64x64 object crops, conditioned on the class label so that
    samples can be drawn for a chosen (rare) class."""

    def __init__(self, num_classes, latent=64, widths=(32, 64, 128, 256)):
        super().__init__()
        self.num_classes, self.latent, self.widths = num_classes, latent, widths
        enc, c_in = [], 3 + num_classes
        for w in widths:
            enc += [nn.Conv2d(c_in, w, 4, 2, 1), nn.BatchNorm2d(w), nn.LeakyReLU(0.2, inplace=True)]
            c_in = w
        self.encoder = nn.Sequential(*enc)
        self.fc_mu = nn.Linear(widths[-1] * 16, latent)
        self.fc_logvar = nn.Linear(widths[-1] * 16, latent)
        self.fc_dec = nn.Linear(latent + num_classes, widths[-1] * 16)
        dec = []
        rev = list(widths[::-1])
        for a, b in zip(rev, rev[1:]):
            dec += [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        dec += [nn.ConvTranspose2d(rev[-1], 3, 4, 2, 1)]
        self.decoder = nn.Sequential(*dec)

    def forward(self, x, y):
        onehot = F.one_hot(y, self.num_classes).float()
        plane = onehot[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = torch.flatten(self.encoder(torch.cat([x, plane], 1)), 1)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        h = self.fc_dec(torch.cat([z, onehot], 1)).view(-1, self.widths[-1], 4, 4)
        return {"recon": torch.sigmoid(self.decoder(h)), "mu": mu, "logvar": logvar}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
