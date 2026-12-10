"""Constants shared by every model, dataset and decoder."""

STRIDE = 2                  # output stride of the U-Net (decoder returns to /2)
BASE_SCALE = 0.75           # global image rescale (glyphs ~40px -> ~30px)
LINE_GAP = 0.6              # new text line if cy differs from line mean by > LINE_GAP * median glyph height
CONF_THR = 0.3              # default heatmap confidence threshold
NMS_IOU = 0.7               # same-class NMS IoU threshold
CROSS_CLASS_NMS_IOU = 0.9   # cross-class duplicate suppression threshold (preserves overlapping vowel+consonant)
TOP_K = 1000                # maximum peaks decoded per image
RARE_THRESHOLD = 10         # test-set glyph count below which a class is treated as rare
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
