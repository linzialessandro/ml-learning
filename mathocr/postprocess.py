"""Repair model output so it compiles, without changing what it says.

The training targets are normalized, token-spaced LaTeX, and the normalizer
splits environment names into letters (``\\begin { m a t r i x }``). pdflatex
rejects that, although the model read the formula correctly. ``repair`` glues
the letters of an environment name back together. Scoring is unaffected
(``normalize`` tokenizes both forms identically).
"""
import re

_ENV = re.compile(r"(\\(?:begin|end))\s*\{\s*((?:[A-Za-z*]\s*)+)\}")


def _glue(m):
    return m.group(1) + "{" + re.sub(r"\s+", "", m.group(2)) + "}"


def repair(latex):
    return _ENV.sub(_glue, latex)
