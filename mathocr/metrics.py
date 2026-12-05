"""Metrics on normalized LaTeX.

- exact match: normalized token sequences are identical
- render match: normalized formulas render to the same cropped image with
  pdflatex + pdftoppm (falls back to normalized token exact match when the
  TeX toolchain is unavailable)
- CER: character edit distance on the normalized string with spaces removed,
  divided by the reference length (can exceed 1 for long garbage)
- token edit distance (normalized by reference length): what the HMER
  literature calls ExpRate's softer cousin; ``<=1`` and ``<=2`` token errors are
  reported too, as in CROHME papers
- BLEU-4: sacrebleu corpus BLEU over the token sequences
- compile rate: share of predictions that pdflatex accepts in a math display
"""
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import sacrebleu
from PIL import Image, ImageChops
from rapidfuzz.distance import Levenshtein

from .normalize import normalize
from .postprocess import repair


def score_pairs(refs, hyps):
    assert len(refs) == len(hyps)
    n = len(refs)
    em = cer_num = cer_den = tok_num = tok_den = le1 = le2 = 0
    rs, hs = [], []
    for r, h in zip(refs, hyps):
        rt, ht = normalize(r), normalize(h or "")
        em += rt == ht
        rc, hc = "".join(rt), "".join(ht)
        cer_num += Levenshtein.distance(rc, hc)
        cer_den += max(1, len(rc))
        d = Levenshtein.distance(rt, ht)
        tok_num += d
        tok_den += max(1, len(rt))
        le1 += d <= 1
        le2 += d <= 2
        rs.append(" ".join(rt))
        hs.append(" ".join(ht))
    bleu = sacrebleu.corpus_bleu(hs, [rs], tokenize="none").score if n else 0.0
    return {
        "n": n,
        "exact_match": em / n if n else 0.0,
        "within_1_token": le1 / n if n else 0.0,
        "within_2_tokens": le2 / n if n else 0.0,
        "cer": cer_num / cer_den if n else 0.0,
        "token_edit_rate": tok_num / tok_den if n else 0.0,
        "bleu4": bleu,
    }


DOC = r"""\documentclass{article}
\usepackage{amsmath,amssymb,amsfonts,mathtools}
\begin{document}
\[ %s \]
\end{document}
"""


def compiles(latex, engine="pdflatex", timeout=20):
    from .normalize import strip_wrappers
    body = strip_wrappers(latex or "")
    if not body.strip():
        return False
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "f.tex")
        with open(p, "w") as f:
            f.write(DOC % body)
        try:
            r = subprocess.run(
                [engine, "-draftmode", "-halt-on-error", "-interaction=batchmode", "f.tex"],
                cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False
        return r.returncode == 0


def compile_rate(hyps, workers=8):
    if not hyps:
        return 0.0
    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(compiles, hyps))
    return sum(ok) / len(ok)


RENDER_DOC = r"""\documentclass{article}
\usepackage{amsmath,amssymb,amsfonts,mathtools}
\pagestyle{empty}
\begin{document}
\[ %s \]
\end{document}
"""


def normalize_for_render(latex):
    """Normalize LaTeX and re-glue environment names so pdflatex can compile it."""
    return repair(" ".join(normalize(latex or "")))


def can_render(engine="pdflatex", rasterizer="pdftoppm"):
    return bool(shutil.which(engine) and shutil.which(rasterizer))


def render_latex(latex, engine="pdflatex", rasterizer="pdftoppm", dpi=150, timeout=20):
    """Compile a LaTeX math body to a tight-cropped grayscale image, or None."""
    body = (latex or "").strip()
    if not body:
        return None
    with tempfile.TemporaryDirectory() as d:
        tex_path = os.path.join(d, "f.tex")
        with open(tex_path, "w") as f:
            f.write(RENDER_DOC % body)
        try:
            r = subprocess.run(
                [engine, "-halt-on-error", "-interaction=batchmode", "f.tex"],
                cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
            )
            if r.returncode != 0:
                return None
            r2 = subprocess.run(
                [rasterizer, "-png", "-r", str(dpi), "-singlefile", "f.pdf", "f"],
                cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
            )
            if r2.returncode != 0:
                return None
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return None
        png_path = os.path.join(d, "f.png")
        if not os.path.exists(png_path):
            return None
        with Image.open(png_path) as raw:
            im = raw.convert("L")
            bbox = ImageChops.invert(im).getbbox()
            if bbox is None:
                return None
            return im.crop(bbox).copy()


def images_equal(img_a, img_b, threshold=200, max_diff_ratio=0.0):
    """Compare two tight-cropped grayscale formula renders."""
    if img_a is None or img_b is None:
        return False
    if img_a.size != img_b.size:
        return False
    if max_diff_ratio <= 0.0:
        return ImageChops.difference(img_a, img_b).getbbox() is None
    pa = img_a.tobytes()
    pb = img_b.tobytes()
    diff = sum((a < threshold) != (b < threshold) for a, b in zip(pa, pb))
    return (diff / max(1, len(pa))) <= max_diff_ratio


def render_equivalent(ref, hyp, use_tex=None, engine="pdflatex", rasterizer="pdftoppm", dpi=150, timeout=20):
    """True when ref and hyp match after normalization or render to identical cropped pixels.

    Falls back to token-level normalized exact match when pdflatex/pdftoppm is unavailable
    (or when ``use_tex=False``).
    """
    rt, ht = normalize(ref or ""), normalize(hyp or "")
    if rt == ht:
        return True
    if use_tex is None:
        use_tex = can_render(engine, rasterizer)
    if not use_tex:
        return False
    img_r = render_latex(repair(" ".join(rt)), engine=engine, rasterizer=rasterizer, dpi=dpi, timeout=timeout)
    if img_r is None:
        return False
    img_h = render_latex(repair(" ".join(ht)), engine=engine, rasterizer=rasterizer, dpi=dpi, timeout=timeout)
    return images_equal(img_r, img_h)


def render_match_rate(refs, hyps, use_tex=None, workers=8, engine="pdflatex", rasterizer="pdftoppm", dpi=150, timeout=20):
    assert len(refs) == len(hyps)
    if not refs:
        return 0.0
    if use_tex is None:
        use_tex = can_render(engine, rasterizer)
    if not use_tex:
        return sum(normalize(r or "") == normalize(h or "") for r, h in zip(refs, hyps)) / len(refs)

    def _one(pair):
        return render_equivalent(pair[0], pair[1], use_tex=True, engine=engine,
                                 rasterizer=rasterizer, dpi=dpi, timeout=timeout)

    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(_one, zip(refs, hyps)))
    return sum(ok) / len(ok)
