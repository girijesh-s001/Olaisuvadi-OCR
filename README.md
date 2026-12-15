# Thirukkural Tamil Palm-Leaf OCR (Olaisuvadi-OCR)

Reads a photographed Tamil palm-leaf manuscript (*ōlaiccuvaṭi* / *olaisuvadi*, Thirukkural corpus) and writes it out as Unicode Tamil text, PAGE-XML, or TEI-XML. A single network reads the whole leaf, and a skew-aware rule-based step puts the glyphs in reading order.

> **Transliteration policy:** Throughout this repository and documentation, Tamil terms use a consistent simplified scheme without mixed diacritics (`olaisuvadi`, `Thirukkural`, `pulli`; ISO 15919 equivalents *ōlaiccuvaṭi*, *Tirukkuṟaḷ*, *puḷḷi* are noted at first mention).

![Web UI](docs/images/ui.png)

---

## IJDAR Major Revision Changelog (Before vs. Reviewer Request vs. After)

The table below documents every code-level issue raised during peer review, what the codebase had **before**, what the **reviewer asked**, and what was **implemented after** while preserving the modular `palmocr` system design.

| Area & Reviewer Item | Before (Original Code) | What the Reviewer Asked | After (Final Code Changes) |
|---|---|---|---|
| **Validation split & checkpoint selection** (`R1.2`) | Legacy split lacked a held-out validation set (`"val": []`); `vocab` was built over all samples including test. | Hold out a separate validation set so checkpoints are never chosen on test leaves. | [palmocr/trainer.py](palmocr/trainer.py) now errors if `--split` has an empty `val` set, builds `vocab` from `train` only, and logs `history.jsonl` + checkpoint metadata. |
| **Fair baseline training & tuning parity** (`R1.3`) | [palmocr/models/__init__.py](palmocr/models/__init__.py) gave `proposed` `lr=2e-3, patience=0` while baselines had `lr=1e-3` or `2e-3` and `patience=5` (early stopping). | Give equal schedule and tuning budget to baselines and proposed model. | Unified `TRAIN_DEFAULTS` in [palmocr/models/__init__.py](palmocr/models/__init__.py) (`lr=1e-3, patience=0` across every architecture) and equal CLI overrides in [scripts/train.py](scripts/train.py). |
| **SE & ASPP ablations** (`R1.4`) | [palmocr/models/proposed.py](palmocr/models/proposed.py) hardcoded `SE` in `ResBlock`/`UpBlock` and `ASPP` in `GlyphNet`. | Ablate SE and ASPP independently rather than attributing gains by speculation. | Parameterized `ResBlock(..., use_se=...)` and `GlyphNet(..., use_se=..., use_aspp=...)` in [palmocr/models/proposed.py](palmocr/models/proposed.py) (preserving original `state_dict` keys), and registered `proposed_no_se`, `proposed_no_aspp`, and `proposed_plain_resnet`. |
| **Multiple comparisons** (`R1.5`) | [scripts/compare_models.py](scripts/compare_models.py) printed raw paired-bootstrap p-values and called raw `p < 0.05` "real, not noise"; README claimed "Significant differences". | Apply Holm or Bonferroni correction across all comparisons; drop "significantly" if unsupported. | Added step-down `holm_bonferroni()` in [scripts/compare_models.py](scripts/compare_models.py) across all pairwise F1 and CER tests (`p_f1_holm`, `p_cer_holm`) and removed unadjusted significance claims from README. |
| **Multi-seed training & variance** (`R1.6`) | Single run (`seed=0`); [scripts/train.py](scripts/train.py) and [scripts/compare_models.py](scripts/compare_models.py) evaluated one checkpoint per model; CUDA/worker seeds unset. | Run at least 3 seeds and capture training variance alongside test-sampling variance. | Added full CUDA/DataLoader seeding in [palmocr/trainer.py](palmocr/trainer.py), `--seeds 0 1 2` in [scripts/train.py](scripts/train.py), and multi-seed mean ± SD aggregation + pooled bootstrap in [scripts/compare_models.py](scripts/compare_models.py). |
| **Missing baselines** (`R1.7`) | Only 4 CenterNet-style U-Nets existed; no segment-then-classify baseline, no standard detector, no vanilla CenterNet. | Add a segment-then-classify baseline (histogram/projection) and standard detectors (Faster R-CNN, vanilla CenterNet). | Added [palmocr/models/vanilla_centernet.py](palmocr/models/vanilla_centernet.py) (ResNet-34 + deconv at stride 4), [scripts/baseline_segment_classify.py](scripts/baseline_segment_classify.py) (projection-profile line/glyph cutting + CNN classifier with `--seeds` and `seg_cls` adapter in [palmocr/inference.py](palmocr/inference.py)), and [scripts/train_faster_rcnn.py](scripts/train_faster_rcnn.py) (`arch="faster_rcnn"`, `--seeds`). |
| **Human-verified test set & leakage** (`R1.8`, `R1.9`, `R3.5`) | [scripts/make_split.py](scripts/make_split.py) shuffled individual leaves, allowed up to 20% `model` labels in test, and ignored group/damage metadata. | Build a human-verified test set; split by manuscript or scribe, not leaf; avoid couplet leakage; stratify by damage. | Added `collect_records()` in [palmocr/data.py](palmocr/data.py) and updated [scripts/make_split.py](scripts/make_split.py) to enforce `max_model_frac=0.0`, support `--test_frac` / `--val_frac` (`70/30`, `80/20`, `90/10`) + `--strict_leakage`, group by scribe/manuscript, stratify by `damage_grade`, and support `--human_only` in [scripts/compare_models.py](scripts/compare_models.py). Also fixed `GlyphDataset(..., train=False)` to disable random augmentations. |
| **Metric validity, rare classes, & orthography** (`R1.10`, `R1.11`, `R2.2`, `R2.3`, `R2.5`, `R2.6`, `R3.4`) | Only `F1@0.5/0.75`, `Det-F1`, `Macro-F1`, and box-grouped `glyph_cer` were reported; `<௬>` / `<001>` leaked into output; horizontal-only line grouping; no variant collation. | Report Unicode CER against GT text, word/couplet accuracy, rare-class counts, pulli/scribal confusion analysis, line-grouping error rate, variant collation, and fix `<001>`/`<௬>`. | Fixed Tamil numeral `.isascii()` check & special tokens + NFC in [palmocr/text.py](palmocr/text.py); added skew estimation in `group_lines()`, `line_grouping_error()`, `normalize_orthography()`, `word_accuracy()`, `couplet_accuracy()` (wired into [scripts/compare_models.py](scripts/compare_models.py)), `collate_variants()` ([scripts/collate_variants.py](scripts/collate_variants.py)), `class_support_report()`, and `confusion_summary()` in [palmocr/metrics.py](palmocr/metrics.py). |
| **Class-aware NMS decoder** (`R1.12`) | [palmocr/inference.py](palmocr/inference.py) used class-agnostic `nms(bx, s, 0.7)`, suppressing distinct overlapping glyphs (e.g., vowel sign + consonant). | Fix or ablate class-agnostic NMS failure on overlapping glyphs. | Updated `decode()` and `predict()` in [palmocr/inference.py](palmocr/inference.py) to use `batched_nms` (class-aware) with high-IoU cross-class deduplication (`0.9`), plus `--agnostic_nms` toggle across scripts and [app.py](app.py). |
| **Standards, IAA & release** (`R2.7`, `R3.6`) | Custom JSON only; missing `LICENSE`, `CITATION.cff`, incomplete `requirements.txt`, no IAA script; ~2,150 lines of duplicate `legacy/` scripts. | Provide standard formats (PAGE-XML / TEI), repository license, reproducible dependencies, and inter-annotator agreement. | Added [palmocr/export.py](palmocr/export.py), [scripts/export_standards.py](scripts/export_standards.py), [scripts/audit_dataset.py](scripts/audit_dataset.py) (with IAA: box F1, Cohen's $\kappa$, Unicode CER), [LICENSE](LICENSE), [CITATION.cff](CITATION.cff), updated [requirements.txt](requirements.txt), added PAGE-XML export in [app.py](app.py) and [scripts/infer.py](scripts/infer.py), and removed redundant `legacy/` scripts. |

> **Privacy note:** Raw manuscript images, annotation JSONs, split files, model weights, and corpus metadata are intentionally excluded from this repository via `.gitignore`.

---

## System Overview

### 1. Single-stage whole-leaf detection
Unlike classical pipelines that binarise, segment lines, cut characters, and classify patches sequentially, `palmocr` uses a fully convolutional network (`STRIDE = 2` for U-Net variants) to predict glyph centres, class heatmaps, and box sizes across the full leaf, followed by **class-aware NMS** (`batched_nms` + high-IoU `0.9` duplicate filter) so overlapping consonant + vowel signs are preserved.
→ [palmocr/models/](palmocr/models/), [palmocr/inference.py](palmocr/inference.py)

### 2. Visual-order glyph assembly to NFC Unicode
Tamil scribes write prefix vowel signs (`ெ`, `ே`, `ை`) before the consonant they belong to. [palmocr/text.py](palmocr/text.py) deskews mild leaf tilt, clusters lines (`LINE_GAP = 0.6`), sorts left-to-right, reorders prefix vowels, joins split vowels (`ெ + ா → ொ`, `ே + ா → ோ`), preserves Tamil numerals (`௦–௯`), and returns NFC-normalized Unicode. It also provides `normalize_orthography()` (collapsing *pulli* and short/long *e*/*o*) to separate scribal variation from recognition errors.

### 3. Controlled architecture comparison & ablations
All architectures share one data pipeline ([palmocr/data.py](palmocr/data.py)), loss ([palmocr/losses.py](palmocr/losses.py)), training loop ([palmocr/trainer.py](palmocr/trainer.py)), and evaluation suite ([palmocr/metrics.py](palmocr/metrics.py), [scripts/compare_models.py](scripts/compare_models.py)):

| `--arch` | Encoder | Bottleneck (1/32) | SE | Output Stride |
|---|---|---|---|---|
| `proposed` | ResNet-34 (ResNet-D shortcuts) + SE | **ASPP** (1/2/4/8) | yes | 2 |
| `proposed_no_se` | ResNet-34 (ResNet-D shortcuts) | **ASPP** (1/2/4/8) | no | 2 |
| `proposed_no_aspp` | ResNet-34 (ResNet-D shortcuts) + SE | none | yes | 2 |
| `proposed_plain_resnet` | ResNet-34 (ResNet-D shortcuts) | none | no | 2 |
| `vanilla_centernet` | ResNet-34 (no U-Net skips) | 3× deconv | no | 4 |
| `plain_cnn` | VGG-style conv blocks | none | no | 2 |
| `convnext_unet` | ConvNeXt blocks (7×7 depthwise) | none | yes (decoder) | 2 |
| `hybrid_transformer` | ResNet-34 | 4-layer Transformer | yes (decoder) | 2 |

Additional standalone baselines:
- **Segment-then-classify:** [scripts/baseline_segment_classify.py](scripts/baseline_segment_classify.py) (adaptive thresholding + projection-profile line/glyph cutting + 4-block CNN classifier)
- **Two-stage standard detector:** [scripts/train_faster_rcnn.py](scripts/train_faster_rcnn.py) (`fasterrcnn_resnet50_fpn` trained from scratch)

---

## Quick Start

```bash
pip install -r requirements.txt
```

### 1. Web UI
```bash
python app.py          # or double-click run_ui.bat -> http://127.0.0.1:7860
```

### 2. Prepare a split (on your local private dataset)
```bash
# Generate a local train/val/test split JSON (keep split files and raw data outside git)
python scripts/make_split.py --data <DATASET_DIR> --out <SPLIT_JSON> --test 25 --val 12 --max_model_frac 0.0
```

### 3. Multi-seed training & baselines
```bash
for arch in proposed proposed_no_se proposed_no_aspp proposed_plain_resnet vanilla_centernet plain_cnn convnext_unet hybrid_transformer; do
    python scripts/train.py --arch $arch --data <DATASET_DIR> --split <SPLIT_JSON> --seeds 0 1 2
done

python scripts/baseline_segment_classify.py --data <DATASET_DIR> --split <SPLIT_JSON> --out runs/seg_cls
python scripts/train_faster_rcnn.py --data <DATASET_DIR> --split <SPLIT_JSON> --out runs/faster_rcnn/seed_0 --seed 0
```

### 4. Multi-seed comparison with Holm-Bonferroni correction
```bash
python scripts/compare_models.py --data <DATASET_DIR> --split <SPLIT_JSON> \
    --model "Proposed=proposed:runs/proposed/seed_0/best.pt,runs/proposed/seed_1/best.pt,runs/proposed/seed_2/best.pt" \
    --model "No SE=proposed_no_se:runs/proposed_no_se/seed_0/best.pt,runs/proposed_no_se/seed_1/best.pt,runs/proposed_no_se/seed_2/best.pt" \
    --out results/results.csv
```

### 5. Inference & test suite
```bash
# Single-image inference with PAGE-XML and TEI-XML export
python scripts/infer.py --ckpt runs/proposed/seed_0/best.pt --image sample_leaf.jpg --pagexml --tei

# Run unit & end-to-end smoke tests
python -m unittest discover -s tests -v
```

---

## Project Layout

```
Olaisuvadi-OCR/
├── app.py                              # Gradio web UI (class-aware NMS, Unicode CER, PAGE-XML download)
├── LICENSE                             # MIT code license
├── CITATION.cff                        # Citation metadata
├── requirements.txt                    # Reproducible Python dependencies
├── palmocr/                            # Shared library
│   ├── config.py                       #   stride, scale, line-gap, NMS & rare-class constants
│   ├── data.py                         #   dataset loading, metadata/provenance, splits, targets
│   ├── losses.py                       #   focal + L1 CenterNet loss
│   ├── inference.py                    #   class-aware batched_nms decoding, Faster R-CNN adapter
│   ├── text.py                         #   skew-aware line grouping, NFC Unicode, pulli normalization
│   ├── metrics.py                      #   matching, F1, Unicode CER, word acc, rare-class & confusion stats
│   ├── export.py                       #   PAGE-XML (2019-07-15) and TEI-XML serializers
│   ├── trainer.py                      #   deterministic multi-seed training loop & history logging
│   └── models/                         #   proposed (with SE/ASPP toggles), vanilla_centernet, baselines
├── scripts/
│   ├── make_split.py                   #   scribe/manuscript-grouped, couplet-checked, human-verified splits
│   ├── train.py                        #   multi-seed training CLI
│   ├── compare_models.py               #   multi-seed + Holm-Bonferroni + rare-class & damage comparison
│   ├── baseline_segment_classify.py    #   projection-profile + CNN segment-then-classify baseline
│   ├── train_faster_rcnn.py            #   Faster R-CNN ResNet-50 FPN baseline
│   ├── audit_dataset.py                #   provenance, class support & inter-annotator agreement (IAA)
│   ├── export_standards.py             #   batch PAGE-XML / TEI-XML export
│   ├── infer.py                        #   CLI inference + XML export
│   ├── collate_variants.py             #   critical-edition variant-reading collation
│   └── make_readme_figures.py          #   paper/README figure generator
└── tests/
    └── test_pipeline.py                #   unit & end-to-end pipeline verification suite
```
