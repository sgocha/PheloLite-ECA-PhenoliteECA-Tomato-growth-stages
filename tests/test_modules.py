"""Unit checks of the PhenoLite-ECA blocks.  Needs a patched YOLOv5 clone:

    python scripts/patch_yolov5.py /path/to/yolov5
    cd /path/to/yolov5 && YOLOV5=. python -m pytest /path/to/phenolite-eca/tests -q
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.environ.get("YOLOV5", "/content/yolov5"))
from models.common import C3  # noqa: E402
from models.phenolite_modules import C3_ECA, C3_PhenoLite, C3_PhenoLiteECA  # noqa: E402
from models.yolo import Model  # noqa: E402


def n(m):
    return sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("cls,c,extra", [(C3_PhenoLite, 128, 1409), (C3_ECA, 256, 5), (C3_PhenoLiteECA, 512, 5638)])
def test_extra_parameters(cls, c, extra):
    assert n(cls(c, c, 1)) - n(C3(c, c, 1)) == extra  # dw 9C + BN 2C + alpha 1 (+ 5 for ECA)


def same_as_c3(cls, c):
    blk, base = cls(c, c, 1).eval(), C3(c, c, 1).eval()
    blk.load_state_dict(base.state_dict(), strict=False)
    x = torch.randn(2, c, 16, 16)
    with torch.no_grad():
        return torch.allclose(blk(x), base(x), atol=1e-6)


def test_identity_at_initialisation():
    assert same_as_c3(C3_PhenoLite, 128)  # alpha = 0
    assert same_as_c3(C3_PhenoLiteECA, 512)  # alpha = 0
    assert not same_as_c3(C3_ECA, 256)  # ungated ECA rescales the features from the start


def test_alpha_receives_gradient_and_residual_form():
    blk = C3_PhenoLiteECA(64, 64, 1)
    x = torch.randn(2, 64, 8, 8, requires_grad=True)
    blk(x).sum().backward()
    assert blk.alpha.grad is not None and blk.alpha.grad.abs().item() > 0
    blk.alpha.data.fill_(0.5)
    blk.eval()
    z = C3.forward(blk, x)
    with torch.no_grad():
        assert torch.allclose(blk(x), z + 0.5 * blk.eca(blk.spatial(z)), atol=1e-6)  # Eq. (10)


def test_model_counts_and_keys():
    m = Model("models/phenolite_eca.yaml", ch=3, nc=3)
    assert n(m) == 6_664_852
    keys = set(m.state_dict())
    for k in ("model.4.alpha", "model.4.spatial.dw.weight", "model.6.eca.conv.weight", "model.8.alpha", "model.8.spatial.bn.weight", "model.8.eca.conv.weight"):
        assert k in keys
    assert len(keys) == 329  # the training log: "Transferred 306/329 items from yolov5s.pt"
