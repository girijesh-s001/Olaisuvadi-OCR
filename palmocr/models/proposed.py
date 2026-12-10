"""Proposed model: U-Net with ResNet-34-style SE encoder + ASPP bottleneck (trained from scratch)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import CenterNetHeads, SE, UpBlock, cba


class ResBlock(nn.Module):
    """ResNet-D basic block (avg-pool downsample shortcut) + optional squeeze-excitation."""
    def __init__(self, cin, cout, stride, use_se=True):
        super().__init__()
        self.c1 = cba(cin, cout, 3, stride)
        self.c2 = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.se = SE(cout) if use_se else nn.Identity()
        if stride == 1 and cin == cout:
            self.sc = nn.Identity()
        else:
            self.sc = nn.Sequential(nn.AvgPool2d(stride, stride, ceil_mode=True) if stride > 1 else nn.Identity(),
                                    nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.se(self.c2(self.c1(x))) + self.sc(x), inplace=True)


def res_layer(cin, cout, n, stride, use_se=True):
    return nn.Sequential(
        ResBlock(cin, cout, stride, use_se=use_se),
        *[ResBlock(cout, cout, 1, use_se=use_se) for _ in range(n - 1)],
    )


class ASPP(nn.Module):
    """Dilated context module at the bottleneck (reads whole-line context, helps vowel signs)."""
    def __init__(self, c, rates=(1, 2, 4, 8)):
        super().__init__()
        self.br = nn.ModuleList([cba(c, c // 4, 3, 1, r) for r in rates])
        self.proj = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))

    def forward(self, x):
        return x + self.proj(torch.cat([b(x) for b in self.br], 1))


class GlyphNet(CenterNetHeads, nn.Module):
    """encoder: /2 stem, /4, /8, /16, /32   decoder: back up to /2 with skip connections."""
    def __init__(self, nc, depth=(3, 4, 6, 3), use_se=True, use_aspp=True):
        super().__init__()
        self.stem = nn.Sequential(cba(3, 32, 3, 2), cba(32, 32), cba(32, 64))      # /2  (64)
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.l1 = res_layer(64, 64, depth[0], 1, use_se=use_se)       # /4   64
        self.l2 = res_layer(64, 128, depth[1], 2, use_se=use_se)      # /8   128
        self.l3 = res_layer(128, 256, depth[2], 2, use_se=use_se)     # /16  256
        self.l4 = res_layer(256, 512, depth[3], 2, use_se=use_se)     # /32  512
        self.ctx = ASPP(512) if use_aspp else nn.Identity()
        self.d3 = UpBlock(512, 256, 256, se=use_se)                   # /16
        self.d2 = UpBlock(256, 128, 128, se=use_se)                   # /8
        self.d1 = UpBlock(128, 64, 96, se=use_se)                     # /4
        self.d0 = UpBlock(96, 64, 64, se=use_se)                      # /2  (= STRIDE)
        self._init_heads(nc)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2)
        b = self.ctx(self.l4(s3))
        p = self.d0(self.d1(self.d2(self.d3(b, s3), s2), s1), s0)
        return self._heads(p)
