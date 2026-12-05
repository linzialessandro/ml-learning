import shutil

import pytest

from mathocr.metrics import compiles
from mathocr.normalize import normalize
from mathocr.postprocess import repair

BAD = r"[ \begin { m a t r i x } 0 & 1 \\ 0 & 0 \end { m a t r i x } ]"


def test_repair_glues_environment_names():
    assert repair(BAD) == r"[ \begin{matrix} 0 & 1 \\ 0 & 0 \end{matrix} ]"
    assert repair(r"\begin { a r r a y } { c c } a \end { a r r a y }") == r"\begin{array} { c c } a \end{array}"


def test_repair_leaves_other_text_and_scoring_unchanged():
    s = r"\frac { 1 } { 2 } + \operatorname { c o s } x"
    assert repair(s) == s
    assert normalize(repair(BAD)) == normalize(BAD)


@pytest.mark.skipif(not shutil.which("pdflatex"), reason="needs TeX Live")
def test_repaired_output_compiles():
    assert not compiles(BAD)
    assert compiles(repair(BAD))
