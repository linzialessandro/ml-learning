#!/usr/bin/env python3
"""Build docs/assets/hero.png: a strip of dataset images next to their LaTeX.

Reads docs/assets/hero_manifest.json and the PNGs under docs/assets/samples/.
Renders each gold label with pdflatex when available, otherwise monospaced
text. Run from the repo root:

    python scripts/make_hero.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
MANIFEST = ASSETS / "hero_manifest.json"
OUT = ASSETS / "hero.png"

BG = (246, 246, 244)
CARD = (255, 255, 255)
INK = (28, 28, 28)
MUTED = (110, 110, 110)
RULE = (220, 220, 216)
LABEL_BG = (250, 250, 248)

COL_W = 300
IMG_H = 150
PAD = 16
GAP = 12
LABEL_H = 22
LATEX_H = 86
FOOTER_H = 28
FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SANS_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

PREAMBLE = r"""
\documentclass[preview,border=2pt]{standalone}
\usepackage{amsmath,amssymb}
\let\lt\relax\newcommand{\lt}{<}
\let\gt\relax\newcommand{\gt}{>}
\begin{document}
\begin{equation*}
%s
\end{equation*}
\end{document}
"""


def font(path, size):
    return ImageFont.truetype(path, size)


def fit_image(im: Image.Image, max_w: int, max_h: int) -> Image.Image:
    im = im.convert("RGB")
    # Trim near-white margins so sparse canvases don't dominate the column.
    gray = ImageOps.invert(ImageOps.grayscale(im))
    bbox = gray.point(lambda p: 255 if p > 12 else 0).getbbox()
    if bbox:
        l, t, r, b = bbox
        pad = 8
        im = im.crop((max(0, l - pad), max(0, t - pad), min(im.width, r + pad), min(im.height, b + pad)))
    im.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    # Upscale short printed formulas so they don't sit as a thin strip.
    if im.height < int(0.72 * max_h) and im.width:
        scale = min(max_h / im.height, max_w / im.width)
        if scale > 1:
            im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))),
                           Image.Resampling.LANCZOS)
    return im


def render_latex(latex: str, max_w: int, max_h: int) -> Image.Image | None:
    if not shutil.which("pdflatex") or not shutil.which("pdftoppm"):
        return None
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "eq.tex").write_text(PREAMBLE % latex, encoding="utf-8")
        try:
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "eq.tex"],
                cwd=td, check=True, capture_output=True, timeout=30,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return None
        subprocess.run(
            ["pdftoppm", "-png", "-r", "280", "eq.pdf", "eq"],
            cwd=td, check=True, capture_output=True, timeout=30,
        )
        pngs = list(td.glob("eq*.png"))
        if not pngs:
            return None
        im = Image.open(pngs[0]).convert("RGB")
        # Trim white margins, then scale to fill the label slot.
        gray = ImageOps.invert(ImageOps.grayscale(im))
        bbox = gray.point(lambda p: 255 if p > 8 else 0).getbbox()
        if bbox:
            l, t, r, b = bbox
            im = im.crop((max(0, l - 4), max(0, t - 4), min(im.width, r + 4), min(im.height, b + 4)))
        # Prefer a readable height; shrink only if wider than the column.
        target_h = max(36, min(max_h, 64))
        scale = target_h / im.height
        if im.width * scale > max_w:
            scale = max_w / im.width
        nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
        return im.resize((nw, nh), Image.Resampling.LANCZOS)


def text_fallback(text: str, max_w: int, max_h: int) -> Image.Image:
    f = font(FONT_MONO, 13)
    # wrap long labels
    dummy = Image.new("RGB", (1, 1))
    dr = ImageDraw.Draw(dummy)
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if dr.textbbox((0, 0), trial, font=f)[2] <= max_w - 8 or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    im = Image.new("RGB", (max_w, max_h), LABEL_BG)
    dr = ImageDraw.Draw(im)
    y = 6
    for line in lines[:4]:
        dr.text((4, y), line, font=f, fill=INK)
        y += 16
    return im


def main():
    man = json.loads(MANIFEST.read_text())
    samples = man["samples"]
    n = len(samples)
    width = PAD + n * COL_W + (n - 1) * GAP + PAD
    height = PAD + LABEL_H + 8 + IMG_H + 8 + LATEX_H + FOOTER_H + PAD
    canvas = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    fs = font(FONT_SANS, 13)
    fb = font(FONT_SANS_B, 13)
    ff = font(FONT_SANS, 12)

    for i, s in enumerate(samples):
        x0 = PAD + i * (COL_W + GAP)
        y0 = PAD
        draw.rounded_rectangle(
            (x0, y0, x0 + COL_W, y0 + LABEL_H + 8 + IMG_H + 8 + LATEX_H),
            radius=8, fill=CARD, outline=RULE, width=1,
        )
        # source label
        draw.text((x0 + 10, y0 + 4), s["source_label"], font=fb, fill=MUTED)
        # image
        src = Image.open(ASSETS / s["image"])
        pic = fit_image(src, COL_W - 20, IMG_H)
        px = x0 + (COL_W - pic.width) // 2
        py = y0 + LABEL_H + 8 + (IMG_H - pic.height) // 2
        canvas.paste(pic, (px, py))
        # latex
        ly = y0 + LABEL_H + 8 + IMG_H + 4
        draw.line((x0 + 8, ly, x0 + COL_W - 8, ly), fill=RULE, width=1)
        rendered = render_latex(s["latex"], COL_W - 16, LATEX_H - 10)
        if rendered is None:
            rendered = render_latex(s["latex_norm"], COL_W - 16, LATEX_H - 10)
        if rendered is None:
            rendered = text_fallback(s["latex"], COL_W - 16, LATEX_H - 10)
        # center
        rx = x0 + (COL_W - rendered.width) // 2
        ry = ly + 4 + (LATEX_H - 8 - rendered.height) // 2
        canvas.paste(rendered, (rx, ry))

    footer = "Test images and gold LaTeX from linzialessandro/math-ocr-data (public)."
    tw = draw.textbbox((0, 0), footer, font=ff)[2]
    draw.text(((width - tw) // 2, height - FOOTER_H), footer, font=ff, fill=MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT, format="PNG", optimize=True)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {canvas.size[0]}x{canvas.size[1]})")


if __name__ == "__main__":
    main()
