"""Architecture registry. Add a new model by writing a module with a `GlyphNet(nc)` class
and registering it here."""
from . import convnext_unet, hybrid_transformer, plain_cnn, proposed, vanilla_centernet

MODELS = {
    "proposed": proposed.GlyphNet,                                                  # ResNet-SE + ASPP U-Net (ours)
    "proposed_no_se": lambda nc: proposed.GlyphNet(nc, use_se=False, use_aspp=True),
    "proposed_no_aspp": lambda nc: proposed.GlyphNet(nc, use_se=True, use_aspp=False),
    "proposed_plain_resnet": lambda nc: proposed.GlyphNet(nc, use_se=False, use_aspp=False),
    "vanilla_centernet": vanilla_centernet.GlyphNet,                                # standard CenterNet (stride 4)
    "plain_cnn": plain_cnn.GlyphNet,                                                # baseline A
    "convnext_unet": convnext_unet.GlyphNet,                                        # baseline B
    "hybrid_transformer": hybrid_transformer.GlyphNet,                              # baseline C
}

# Fair, unified training defaults across every architecture (equal schedule, no early-stop bias)
_FAIR_DEFAULT = dict(lr=1e-3, patience=0)
TRAIN_DEFAULTS = {name: dict(_FAIR_DEFAULT) for name in MODELS}


def build_model(arch, nc):
    if arch not in MODELS:
        raise ValueError(f"unknown arch {arch!r}; choose from {sorted(MODELS)}")
    return MODELS[arch](nc)
