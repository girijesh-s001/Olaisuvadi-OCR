"""Baseline B: ConvNeXt-style CNN encoder + U-Net decoder."""
import torch
import torch.nn as nn

from .common import CenterNetHeads, UpBlock


def LN2d(c):
    return nn.GroupNorm(1, c)          # channel-wise LayerNorm for NCHW, batch-size independent


class CNBlock(nn.Module):
    """7x7 depthwise -> norm -> 1x1 expand x4 -> GELU -> 1x1 project, layer-scale residual."""
    def __init__(self, c, ls=1e-2):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, 1, 3, groups=c)
        self.norm = LN2d(c)
        self.pw1 = nn.Conv2d(c, 4 * c, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(4 * c, c, 1)
        self.gamma = nn.Parameter(ls * torch.ones(1, c, 1, 1))

    def forward(self, x):
        return x + self.gamma * self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


class GlyphNet(CenterNetHeads, nn.Module):
    def __init__(self, nc, ch=(32, 64, 128, 256, 512), depth=(1, 2, 3, 6, 2)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, ch[0], 3, 2, 1), LN2d(ch[0]),
                                  *[CNBlock(ch[0]) for _ in range(depth[0])])            # /2
        self.stages = nn.ModuleList()
        for i in range(4):                                                               # /4 /8 /16 /32
            self.stages.append(nn.Sequential(
                LN2d(ch[i]), nn.Conv2d(ch[i], ch[i + 1], 2, 2),
                *[CNBlock(ch[i + 1]) for _ in range(depth[i + 1])]))
        self.d3 = UpBlock(ch[4], ch[3], 256)
        self.d2 = UpBlock(256, ch[2], 128)
        self.d1 = UpBlock(128, ch[1], 96)
        self.d0 = UpBlock(96, ch[0], 64)
        self._init_heads(nc)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.stages[0](s0); s2 = self.stages[1](s1)
        s3 = self.stages[2](s2); s4 = self.stages[3](s3)
        p = self.d0(self.d1(self.d2(self.d3(s4, s3), s2), s1), s0)
        return self._heads(p)
