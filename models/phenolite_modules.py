"""PhenoLite, ECA and PhenoLiteECA blocks for YOLOv5 (C3 variants).

Copy this file to  yolov5/models/phenolite_modules.py  and register the three C3 classes in
yolov5/models/yolo.py  (scripts/patch_yolov5.py does both).

Forward passes (Z = output of the ordinary C3 block)
    C3_PhenoLite     (P3)   Y = Z + alpha * f(Z)                 f = SiLU(BN(DWConv3x3))
    C3_ECA           (P4)   Y = Z * sigmoid(Conv1d_k(GAP(Z)))    ECA, no alpha, no residual
    C3_PhenoLiteECA  (P5)   Y = Z + alpha * ECA(f(Z))            ECA applied to the PhenoLite branch (Eq. 10)

Provenance
    This file was reconstructed from the model graph that YOLOv5 logs to TensorBoard at the start of training
    (events.out.tfevents.* in the run folder of full_gated_s0). That graph lists, for layers 4, 6 and 8, the
    module names, the order of operations and their constants (kernel 3, padding 1, groups = C, no bias; ECA
    Conv1d kernel 5, padding 2, no bias; BN eps 1e-3, momentum 0.03). Attribute names below are those of the graph:
        model.4.alpha, model.4.spatial.{dw,bn}                      (C3_PhenoLite)
        model.6.eca.conv                                            (C3_ECA)
        model.8.alpha, model.8.spatial.{dw,bn}, model.8.eca.conv    (C3_PhenoLiteECA)
    tools/compare_graph.py rebuilds the model from these classes and compares its traced graph with the logged one.
    The graph fixes the structure; it does not contain weight values or the initial value of alpha (0, as in the paper).
"""
import math

import torch
import torch.nn as nn

from models.common import C3


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., 2020): x * sigmoid(Conv1d_k(GAP(x))), k = max(3, odd(round(log2(C)/2 + 0.5)))."""

    def __init__(self, c):
        super().__init__()
        t = int(abs(math.log2(c) / 2 + 0.5))
        k = max(t if t % 2 else t + 1, 3)  # k = 5 for C = 256 and C = 512
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        s = self.pool(x).squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        s = torch.sigmoid(self.conv(s))
        return x * s.transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)


class PhenoLiteBranch(nn.Module):
    """f(x) = SiLU(BN(DWConv3x3(x))): depthwise 3x3 convolution without bias, batch norm, SiLU."""

    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.dw(x)))


class C3_PhenoLite(C3):
    """P3: Y = Z + alpha * f(Z), alpha a learnable scalar initialised to 0 (identity at the start of training)."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.spatial = PhenoLiteBranch(c2)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        z = super().forward(x)
        return z + self.alpha * self.spatial(z)


class C3_ECA(C3):
    """P4: Y = ECA(Z). Adds only the k = 5 weights of the 1D convolution; not an identity at initialisation."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.eca = ECA(c2)

    def forward(self, x):
        return self.eca(super().forward(x))


class C3_PhenoLiteECA(C3):
    """P5: Y = Z + alpha * ECA(f(Z)); alpha initialised to 0, so the block starts as the plain C3."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.spatial = PhenoLiteBranch(c2)
        self.eca = ECA(c2)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        z = super().forward(x)
        return z + self.alpha * self.eca(self.spatial(z))
