"""Baseline A: plain VGG-style CNN U-Net. No residuals, no SE, no ASPP."""
import torch.nn as nn

from .common import CenterNetHeads, UpBlock, cba


class GlyphNet(CenterNetHeads, nn.Module):
    """[conv-bn-relu x2] per stage + max-pool."""
    def __init__(self, nc, ch=(32, 64, 128, 256, 512)):
        super().__init__()
        self.s0 = nn.Sequential(cba(3, ch[0], 3, 2), cba(ch[0], ch[0]))                  # /2
        self.stages = nn.ModuleList([
            nn.Sequential(nn.MaxPool2d(2), cba(ch[i], ch[i + 1]), cba(ch[i + 1], ch[i + 1]))
            for i in range(4)])                                                          # /4 /8 /16 /32
        self.d3 = UpBlock(ch[4], ch[3], 256, se=False)
        self.d2 = UpBlock(256, ch[2], 128, se=False)
        self.d1 = UpBlock(128, ch[1], 96, se=False)
        self.d0 = UpBlock(96, ch[0], 64, se=False)
        self._init_heads(nc)

    def forward(self, x):
        s0 = self.s0(x)
        s1 = self.stages[0](s0); s2 = self.stages[1](s1)
        s3 = self.stages[2](s2); s4 = self.stages[3](s3)
        p = self.d0(self.d1(self.d2(self.d3(s4, s3), s2), s1), s0)
        return self._heads(p)
