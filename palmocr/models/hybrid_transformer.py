"""Baseline C: ResNet-34-style encoder + Transformer bottleneck + U-Net decoder."""
import torch.nn as nn
import torch.nn.functional as F

from .common import CenterNetHeads, UpBlock, cba


class ResBlock(nn.Module):
    """Plain ResNet basic block (strided 1x1 shortcut, no SE)."""
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = cba(cin, cout, 3, stride)
        self.c2 = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.sc = nn.Identity() if (stride == 1 and cin == cout) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.c2(self.c1(x)) + self.sc(x), inplace=True)


def res_layer(cin, cout, n, stride):
    return nn.Sequential(ResBlock(cin, cout, stride), *[ResBlock(cout, cout, 1) for _ in range(n - 1)])


class TransformerBottleneck(nn.Module):
    """Global self-attention over the /32 map. A depthwise conv is the positional encoding,
    so any input size works (train crops and full-image inference)."""
    def __init__(self, c, layers=4, heads=8, drop=0.1):
        super().__init__()
        self.pos = nn.Conv2d(c, c, 3, 1, 1, groups=c)
        layer = nn.TransformerEncoderLayer(c, heads, dim_feedforward=c * 4, dropout=drop,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x + self.pos(x)
        t = self.tr(x.flatten(2).transpose(1, 2))
        t = self.norm(t).transpose(1, 2).reshape(B, C, H, W)
        return x + t


class GlyphNet(CenterNetHeads, nn.Module):
    def __init__(self, nc, ch=(64, 64, 128, 256, 512), depth=(3, 4, 6, 3)):
        super().__init__()
        self.stem = nn.Sequential(cba(3, 32, 3, 2), cba(32, 32), cba(32, ch[0]))        # /2
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.l1 = res_layer(ch[0], ch[1], depth[0], 1)                                  # /4
        self.l2 = res_layer(ch[1], ch[2], depth[1], 2)                                  # /8
        self.l3 = res_layer(ch[2], ch[3], depth[2], 2)                                  # /16
        self.l4 = res_layer(ch[3], ch[4], depth[3], 2)                                  # /32
        self.tr = TransformerBottleneck(ch[4])
        self.d3 = UpBlock(ch[4], ch[3], 256)
        self.d2 = UpBlock(256, ch[2], 128)
        self.d1 = UpBlock(128, ch[1], 96)
        self.d0 = UpBlock(96, ch[0], 64)
        self._init_heads(nc)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2)
        s4 = self.tr(self.l4(s3))
        p = self.d0(self.d1(self.d2(self.d3(s4, s3), s2), s1), s0)
        return self._heads(p)
