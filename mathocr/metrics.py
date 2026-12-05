"""Metrics on normalized LaTeX.

- exact match: normalized token sequences are identical
- CER: character edit distance on the normalized string with spaces removed,
  divided by the reference length (can exceed 1 for long garbage)
- token edit distance (normalized by reference length): what the HMER
  literature calls ExpRate's softer cousin; ``<=1`` and ``<=2`` token errors are
  reported too, as in CROHME papers
- BLEU-4: sacrebleu corpus BLEU over the token sequences
- compile rate: share of predictions that pdflatex accepts in a math display
"""
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import sacrebleu
from rapidfuzz.distance import Levenshtein

from .normalize import normalize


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
