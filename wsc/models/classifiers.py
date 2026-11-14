"""Image classifiers for object crops: WasteCNN, ResNet-18 and GoogLeNet.

Every layer is defined here. The attribute names of ResNet18 and GoogLeNet follow the torchvision
layout on purpose, so the official ImageNet weights (plain state dictionaries, fetched by
tools/download_weights.py) load by name; `load_imagenet_weights` checks that every layer except the
1,000-class output matched.

Inputs are float tensors (N, 3, H, W) normalised with the ImageNet mean and standard deviation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INITIALIZERS = ("he", "xavier")


def initialize(module, method="he"):
    """Convolutions and linear layers: He (Kaiming) or Xavier; batch norm: weight 1, bias 0.

    With "he" the output layer starts from N(0, 0.01) so the first predictions are nearly uniform.
    """
    if method not in INITIALIZERS:
        raise ValueError(f"unknown initializer {method!r}; choose from {INITIALIZERS}")
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            if method == "he":
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            else:
                nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            if method == "he":
                nn.init.normal_(m.weight, 0.0, 0.01)
            else:
                nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# --------------------------------------------------------------------------- #
# WasteCNN: the small network trained from scratch, vehicle of the ablations
# --------------------------------------------------------------------------- #
class WasteCNN(nn.Module):
    """Four stages of (3x3 convolution, [batch norm], ReLU) x 2 followed by 2x2 max-pooling, then
    global average pooling, dropout and a linear layer. Batch norm, dropout and the initializer are
    switches, so one network serves every controlled experiment. Without batch norm the
    convolutions get a bias."""

    def __init__(self, num_classes, widths=(32, 64, 128, 256), batch_norm=True, dropout=0.3, init="he"):
        super().__init__()
        self.stages = nn.ModuleList()
        c_in = 3
        for w in widths:
            layers = []
            for _ in range(2):
                layers.append(nn.Conv2d(c_in, w, 3, 1, 1, bias=not batch_norm))
                if batch_norm:
                    layers.append(nn.BatchNorm2d(w))
                layers.append(nn.ReLU(inplace=True))
                c_in = w
            layers.append(nn.MaxPool2d(2))
            self.stages.append(nn.Sequential(*layers))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, num_classes)
        initialize(self, init)

    def feature_maps(self, x):
        """Output of every stage (after pooling)."""
        maps = []
        for stage in self.stages:
            x = stage(x)
            maps.append(x)
        return maps

    def forward(self, x):
        for stage in self.stages:
            x = stage(x)
        return self.fc(self.dropout(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)))


# --------------------------------------------------------------------------- #
# ResNet-18 (He et al., 2016)
# --------------------------------------------------------------------------- #
class BasicBlock(nn.Module):
    """Two 3x3 convolutions with batch norm and a shortcut connection: out = relu(F(x) + x)."""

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
        shortcut = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + shortcut, inplace=True)


class ResNet18(nn.Module):
    def __init__(self, num_classes=1000, dropout=0.0, init="he"):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)
        initialize(self, init)

    def features(self, x):
        """C2 (1/4 resolution), C3 (1/8), C4 (1/16), C5 (1/32): reused by the detector."""
        x = self.maxpool(F.relu(self.bn1(self.conv1(x)), inplace=True))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        return c2, c3, c4, self.layer4(c4)

    def forward(self, x):
        c5 = self.features(x)[-1]
        return self.fc(self.dropout(torch.flatten(F.adaptive_avg_pool2d(c5, 1), 1)))


# --------------------------------------------------------------------------- #
# GoogLeNet / Inception-v1 with batch norm (Szegedy et al., 2015)
# --------------------------------------------------------------------------- #
class BasicConv2d(nn.Module):
    def __init__(self, c_in, c_out, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(c_out, eps=0.001)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)


class Inception(nn.Module):
    """Four parallel branches, concatenated along the channels: 1x1 | 1x1 -> 3x3 | 1x1 -> 3x3 |
    3x3 max-pool -> 1x1. (The third branch is 3x3, not the paper's 5x5, exactly as in the released
    ImageNet weights.)"""

    def __init__(self, c_in, c1, c3r, c3, c5r, c5, cp):
        super().__init__()
        self.branch1 = BasicConv2d(c_in, c1, kernel_size=1)
        self.branch2 = nn.Sequential(BasicConv2d(c_in, c3r, kernel_size=1), BasicConv2d(c3r, c3, kernel_size=3, padding=1))
        self.branch3 = nn.Sequential(BasicConv2d(c_in, c5r, kernel_size=1), BasicConv2d(c5r, c5, kernel_size=3, padding=1))
        self.branch4 = nn.Sequential(nn.MaxPool2d(3, 1, 1, ceil_mode=True), BasicConv2d(c_in, cp, kernel_size=1))

    def forward(self, x):
        return torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], 1)


class GoogLeNet(nn.Module):
    """Nine inception modules, no auxiliary classifiers.

    transform_input=True converts the ImageNet-normalised input to the (x - 0.5) / 0.5 scaling the
    released weights were trained with; it must be on whenever those weights are used.
    """

    def __init__(self, num_classes=1000, dropout=0.2, transform_input=False, init="he"):
        super().__init__()
        self.transform_input = transform_input
        self.conv1 = BasicConv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.maxpool1 = nn.MaxPool2d(3, 2, ceil_mode=True)
        self.conv2 = BasicConv2d(64, 64, kernel_size=1)
        self.conv3 = BasicConv2d(64, 192, kernel_size=3, padding=1)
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
        initialize(self, init)

    def _transform_input(self, x):
        if not self.transform_input:
            return x
        mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        return x * (std / 0.5) + (mean - 0.5) / 0.5

    def forward(self, x):
        x = self._transform_input(x)
        x = self.maxpool2(self.conv3(self.conv2(self.maxpool1(self.conv1(x)))))
        x = self.maxpool3(self.inception3b(self.inception3a(x)))
        x = self.inception4e(self.inception4d(self.inception4c(self.inception4b(self.inception4a(x)))))
        x = self.inception5b(self.inception5a(self.maxpool4(x)))
        return self.fc(self.dropout(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)))


# --------------------------------------------------------------------------- #
ARCHITECTURES = ("wastecnn", "resnet18", "googlenet")


def build_classifier(name, num_classes, pretrained=False, batch_norm=True, dropout=None, init="he"):
    if name == "wastecnn":
        return WasteCNN(num_classes, batch_norm=batch_norm, dropout=0.3 if dropout is None else dropout, init=init)
    if name == "resnet18":
        return ResNet18(num_classes, dropout=0.0 if dropout is None else dropout, init=init)
    if name == "googlenet":
        return GoogLeNet(num_classes, dropout=0.2 if dropout is None else dropout, transform_input=pretrained, init=init)
    raise ValueError(f"unknown architecture {name!r}; choose from {ARCHITECTURES}")


def load_imagenet_weights(model, path, ignore_prefixes=("fc.", "aux1.", "aux2.")):
    """Copy the released ImageNet weights into `model`, layer by layer, by name.

    Layers whose name starts with one of `ignore_prefixes` are left as initialised (the 1,000-class
    output layer when the model has another number of classes; GoogLeNet's auxiliary heads, which
    this model does not have). Any other mismatch raises, so a wrong architecture cannot pass
    silently. Returns a short account of what was copied.
    """
    released = torch.load(path, map_location="cpu", weights_only=True)
    own = model.state_dict()
    copied, ignored, wrong = {}, [], []
    for key, value in released.items():
        if key in own and own[key].shape == value.shape:
            copied[key] = value
        elif key.startswith(ignore_prefixes):
            ignored.append(key)
        else:
            wrong.append(f"{key} {tuple(value.shape)} -> {tuple(own[key].shape) if key in own else 'absent'}")
    # Older files carry no batch-norm step counters; those buffers keep their initial value.
    missing = [k for k in own if k not in copied and not k.endswith("num_batches_tracked")
               and not k.startswith(ignore_prefixes)]
    if wrong or missing:
        raise ValueError(f"ImageNet weights do not fit: {len(wrong)} mismatched ({wrong[:3]}), "
                         f"{len(missing)} missing ({missing[:3]})")
    model.load_state_dict(copied, strict=False)
    parameter_names = {name for name, _ in model.named_parameters()}
    return {"tensors_copied": len(copied), "values_copied": int(sum(v.numel() for v in copied.values())),
            "parameter_values_copied": int(sum(v.numel() for k, v in copied.items() if k in parameter_names)),
            "ignored": sorted({k.split(".")[0] for k in ignored})}
