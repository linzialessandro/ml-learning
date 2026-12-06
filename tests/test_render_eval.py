"""Tests for render-equivalence scoring and evaluate.py integration."""
import json
import os
import subprocess
import sys

import pytest
from PIL import Image, ImageDraw

from mathocr.metrics import (
    can_render,
    images_equal,
    normalize_for_render,
    render_equivalent,
    render_match_rate,
    score_pairs,
)
from mathocr.normalize import normalize


def test_normalize_for_render_repairs_environments():
    raw = r"\[ \begin { m a t r i x } a & b \\ c & d \end { m a t r i x } \]"
    assert normalize_for_render(raw) == r"\begin{matrix} a & b \\ c & d \end{matrix}"


def test_images_equal_exact_and_diff():
    a = Image.new("L", (20, 10), 255)
    b = Image.new("L", (20, 10), 255)
    ImageDraw.Draw(a).line([(2, 5), (18, 5)], fill=0)
    ImageDraw.Draw(b).line([(2, 5), (18, 5)], fill=0)
    assert images_equal(a, b)

    c = a.copy()
    ImageDraw.Draw(c).point((10, 2), fill=0)
    assert not images_equal(a, c)
    assert images_equal(a, c, max_diff_ratio=0.01)

    d = Image.new("L", (21, 10), 255)
    assert not images_equal(a, d)
    assert not images_equal(a, None)
    assert not images_equal(None, b)


def test_render_equivalent_fallback_without_tex(monkeypatch):
    monkeypatch.setattr("mathocr.metrics.can_render", lambda *a, **kw: False)
    assert render_equivalent(r"\frac{1}{2}", r"\dfrac 1 2")
    assert not render_equivalent(r"x_i^2", r"x^2_i")
    assert render_match_rate([r"\frac{1}{2}", r"x_i^2"], [r"\dfrac 1 2", r"x^2_i"]) == 0.5


def test_render_match_rate_fallback_matches_exact_match():
    refs = [r"\frac{a}{b}", r"x_i^2", r"a + b"]
    hyps = [r"\frac { a } { b }", r"x^2_i", r"a - b"]
    s = score_pairs(refs, hyps)
    assert render_match_rate(refs, hyps, use_tex=False) == s["exact_match"]


@pytest.mark.skipif(not can_render(), reason="needs pdflatex and pdftoppm")
def test_render_equivalent_with_pdflatex():
    assert normalize(r"x_i^2") != normalize(r"x^2_i")
    assert render_equivalent(r"x_i^2", r"x^2_i", use_tex=True)
    assert render_equivalent(r"\frac{1}{2}", r"1 \over 2", use_tex=True)
    assert render_equivalent(
        r"\begin{matrix} x_i^2 & 1 \\ 0 & 1 \end{matrix}",
        r"\begin { m a t r i x } x^2_i & 1 \\ 0 & 1 \end { m a t r i x }",
        use_tex=True,
    )
    assert not render_equivalent(r"x_i^2", r"x_i^3", use_tex=True)
    assert not render_equivalent(r"x^2", r"\notacommand{", use_tex=True)


def test_evaluate_script_adds_render_match_column(tmp_path):
    rows = [
        {"id": "1", "ref": r"\frac{1}{2}", "hyp": r"\dfrac 1 2", "seconds": 0.4},
        {"id": "2", "ref": r"x_i^2", "hyp": r"x^2_i", "seconds": 0.6},
    ]
    jsonl = tmp_path / "toy.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "evaluate.py")
    out_nc = subprocess.check_output(
        [sys.executable, script, str(tmp_path), "--no-compile"], text=True
    )
    assert "| source | n | exact_match | render_match | within_1_token | cer | bleu4 | compile_rate | seconds_per_image |" in out_nc
    m_nc = json.loads((tmp_path / "metrics.json").read_text())["toy"]
    for key in ("n", "exact_match", "render_match", "within_1_token", "within_2_tokens", "cer", "token_edit_rate", "bleu4", "seconds_per_image"):
        assert key in m_nc
    assert m_nc["exact_match"] == 0.5
    assert m_nc["render_match"] == 0.5

    if can_render():
        out_tex = subprocess.check_output([sys.executable, script, str(tmp_path)], text=True)
        assert "| toy | 2 | 50.0% | 100.0% |" in out_tex
        m_tex = json.loads((tmp_path / "metrics.json").read_text())["toy"]
        assert m_tex["exact_match"] == 0.5
        assert m_tex["render_match"] == 1.0
        assert m_tex["compile_rate"] == 1.0
