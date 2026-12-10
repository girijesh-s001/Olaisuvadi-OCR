"""Standard baseline: vanilla CenterNet (ResNet-34 encoder + 3 deconv stages at stride 4, no skip connections)."""
import torch.nn as nn

from .common import CenterNetHeads, cba
from .proposed import res_layer


def deconv_stage(cin, cout):
    return nn.Sequential(
        cba(cin, cout, 3),
        nn.ConvTranspose2d(cout, cout, 4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class GlyphNet(CenterNetHeads, nn.Module):
    """CenterNet-style ResNet-34 with transposed-conv decoder (stride 4, no U-Net skips, no SE, no ASPP)."""
    out_stride = 4

    def __init__(self, nc, depth=(3, 4, 6, 3)):
        super().__init__()
        self.stem = nn.Sequential(cba(3, 32, 3, 2), cba(32, 32), cba(32, 64))     # /2
        self.pool = nn.MaxPool2d(3, 2, 1)
        self.l1 = res_layer(64, 64, depth[0], 1, use_se=False)                    # /4
        self.l2 = res_layer(64, 128, depth[1], 2, use_se=False)                   # /8
        self.l3 = res_layer(128, 256, depth[2], 2, use_se=False)                  # /16
        self.l4 = res_layer(256, 512, depth[3], 2, use_se=False)                  # /32
        self.up = nn.Sequential(
            deconv_stage(512, 256),                                               # /16
            deconv_stage(256, 128),                                               # /8
            deconv_stage(128, 64),                                                # /4 (= out_stride)
        )
        self._init_heads(nc)

    def forward(self, x):
        s0 = self.stem(x)
        x = self.l4(self.l3(self.l2(self.l1(self.pool(s0)))))
        return self._heads(self.up(x))
