"""Turning glyph detections into reading-order text, orthographic normalization, and text metrics."""
import unicodedata
import numpy as np

from .config import LINE_GAP

PREFIX = {"ெ", "ே", "ை"}   # written visually before the consonant in Tamil script
TAMIL_DIGITS = {"௦": "0", "௧": "1", "௨": "2", "௩": "3", "௪": "4",
                "௫": "5", "௬": "6", "௭": "7", "௮": "8", "௯": "9"}
SPECIAL_LABELS = {"001": "", "<unk>": ""}  # resolved annotation markers


def _estimate_skew_rad(items, max_deg=10.0):
    """Estimate small global baseline tilt from left-to-right neighbor pairs."""
    if len(items) < 6:
        return 0.0
    xs = np.array([t[0] for t in items], np.float32)
    ys = np.array([t[1] for t in items], np.float32)
    mh = float(np.median([t[2] for t in items]))
    order = np.argsort(xs)
    slopes = []
    for a, b in zip(order[:-1], order[1:]):
        dx = xs[b] - xs[a]
        dy = ys[b] - ys[a]
        if 0.2 * mh < dx < 3.0 * mh and abs(dy) < 0.35 * mh:
            slopes.append(dy / dx)
    if len(slopes) < 4:
        return 0.0
    ang = float(np.arctan(np.median(slopes)))
    lim = np.deg2rad(max_deg)
    return float(np.clip(ang, -lim, lim))


def _cluster_lines(dets, vocab, deskew=False):
    """Cluster N x 6 detections into reading-order lines. Returns list of [(cx, cy, h, label, orig_idx), ...]."""
    if len(dets) == 0:
        return []
    items = [((d[0] + d[2]) / 2, (d[1] + d[3]) / 2, d[3] - d[1], vocab[int(d[5])], idx)
             for idx, d in enumerate(dets)]
    if deskew:
        ang = _estimate_skew_rad(items)
        if abs(ang) > 1e-4:
            ca, sa = np.cos(-ang), np.sin(-ang)
            items = [(x * ca - y * sa, x * sa + y * ca, h, lbl, idx) for x, y, h, lbl, idx in items]
    items.sort(key=lambda t: t[1])
    mh = float(np.median([t[2] for t in items]))
    lines = [[items[0]]]
    for it in items[1:]:
        if it[1] - np.mean([t[1] for t in lines[-1]]) > LINE_GAP * mh:
            lines.append([it])
        else:
            lines[-1].append(it)
    return [sorted(l, key=lambda t: t[0]) for l in lines]


def group_lines(dets, vocab, deskew=False):
    """dets: N x 6. Returns list of lines, each a list of glyph tokens in reading order."""
    return [[t[3] for t in line] for line in _cluster_lines(dets, vocab, deskew=deskew)]


def line_ids(dets, vocab, deskew=False):
    """Returns array of 0-based line indices aligned with `dets` rows."""
    ids = np.zeros(len(dets), dtype=int)
    for li, line in enumerate(_cluster_lines(dets, vocab, deskew=deskew)):
        for _, _, _, _, idx in line:
            ids[idx] = li
    return ids


def to_unicode(tokens, resolve_special=True):
    """Visual glyph order -> NFC Unicode (prefix vowel signs move after the consonant).

    Note: `str.isdigit()` is True for Tamil digits like '௬' in Python; we only treat
    ASCII numeric annotation placeholders as non-Tamil-letter codes here so Tamil
    numerals remain valid Unicode characters instead of `<௬>`.
    """
    t, res, i = list(tokens), [], 0
    while i < len(t):
        tok = t[i]
        is_ascii_code = tok.isascii() and tok.isdigit()
        nxt_is_code = (i + 1 < len(t)) and t[i + 1].isascii() and t[i + 1].isdigit()
        if tok in PREFIX and i + 1 < len(t) and t[i + 1] not in PREFIX and not nxt_is_code:
            res += [t[i + 1], tok]
            i += 2
        else:
            res.append(tok)
            i += 1
    out = []
    for r in res:
        if resolve_special and r in SPECIAL_LABELS:
            out.append(SPECIAL_LABELS[r])
        elif r.isascii() and r.isdigit():
            out.append(f"<{r}>" if not resolve_special else "")
        else:
            out.append(r)
    s = "".join(out).replace("ொ", "ொ").replace("ோ", "ோ")
    return unicodedata.normalize("NFC", s)


def normalize_orthography(text, strip_pulli=True, merge_eo=True):
    """Normalize palm-leaf scribal orthography (omitted pulli, short/long e and o)
    to separate historical spelling variation from model recognition errors."""
    s = unicodedata.normalize("NFC", text)
    if strip_pulli:
        s = s.replace("\u0bcd", "")
    if merge_eo:
        s = (s.replace("ஏ", "எ").replace("ே", "ெ")
              .replace("ஓ", "ஒ").replace("ோ", "ொ"))
    return s


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def word_accuracy(ref_text, hyp_text):
    """1 - WER on whitespace-tokenized lines (clamped to [0, 1])."""
    rw, hw = ref_text.split(), hyp_text.split()
    if not rw:
        return 1.0 if not hw else 0.0
    return max(0.0, 1.0 - edit_distance(rw, hw) / len(rw))


def couplet_accuracy(ref_lines, hyp_lines):
    """Exact-match rate over consecutive 2-line Thirukkural couplets (after NFC strip)."""
    ref_c = [" ".join(ref_lines[i:i + 2]).strip() for i in range(0, len(ref_lines), 2)]
    hyp_c = [" ".join(hyp_lines[i:i + 2]).strip() for i in range(0, len(hyp_lines), 2)]
    if not ref_c:
        return 0.0
    hits = sum(i < len(hyp_c) and unicodedata.normalize("NFC", r) == unicodedata.normalize("NFC", hyp_c[i])
               for i, r in enumerate(ref_c))
    return hits / len(ref_c)


def collate_variants(ref_lines, hyp_lines):
    """Align critical-edition reference lines with OCR output lines to extract variant readings."""
    import difflib

    variants = []
    for li, (r_line, h_line) in enumerate(zip(ref_lines, hyp_lines), 1):
        rw = unicodedata.normalize("NFC", r_line).split()
        hw = unicodedata.normalize("NFC", h_line).split()
        sm = difflib.SequenceMatcher(None, rw, hw)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "equal":
                variants.append(dict(
                    line=li,
                    type=tag,
                    reference=" ".join(rw[i1:i2]),
                    manuscript=" ".join(hw[j1:j2]),
                ))
    return variants
