"""Building blocks shared by the glyph-detector architectures.

Attribute names here are part of the checkpoint format (state_dict keys) - don't rename them.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cba(cin, cout, k=3, s=1, d=1):
    """Conv -> BatchNorm -> ReLU."""
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, (k // 2) * d, dilation=d, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SE(nn.Module):
    """Squeeze-and-excitation channel attention."""
    def __init__(self, c, r=8):
        super().__init__()
        self.f = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, max(c // r, 4), 1), nn.SiLU(),
                               nn.Conv2d(max(c // r, 4), c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.f(x)


class UpBlock(nn.Module):
    """U-Net decoder stage: upsample -> concat encoder skip -> 2x conv -> (optional) SE."""
    def __init__(self, cin, cskip, cout, se=True):
        super().__init__()
        self.conv = nn.Sequential(cba(cin + cskip, cout), cba(cout, cout))
        self.se = SE(cout) if se else nn.Identity()

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.se(self.conv(torch.cat([x, skip], 1)))


def make_head(cin, cout, bias=0.0):
    h = nn.Sequential(cba(cin, cin), nn.Conv2d(cin, cout, 1))
    nn.init.constant_(h[-1].bias, bias)
    return h


class CenterNetHeads(nn.Module):
    """Mixin: adds `hm` (class heatmap) and `reg` (w, h, dx, dy) heads on a 64-ch /2 feature map."""
    def _init_heads(self, nc, cin=64):
        self.hm, self.reg = make_head(cin, nc, -2.19), make_head(cin, 4)

    def _heads(self, p):
        return self.hm(p), self.reg(p)
