from mathocr.normalize import to_string
from mathocr.metrics import score_pairs


def same(a, b):
    assert to_string(a) == to_string(b), (to_string(a), to_string(b))


def test_spacing_conventions_agree():
    # im2latex style vs MathWriting style
    same(r"\frac { d } { d t } E ( q )", r"\frac{d}{dt}E(q)")


def test_wrappers_and_spacing_dropped():
    same(r"\[\log(z \log z)\]", r"\log ( z\,\log z )")
    same(r"$x^2 + y^2 \; = \quad 1$", r"x^{2}+y^{2}=1")


def test_synonyms_and_sizing():
    same(r"a \le b \to c", r"a\leq b\rightarrow c")
    same(r"\left( \dfrac{1}{2} \right)", r"(\frac{1}{2})")


def test_bare_groups_dropped_but_arguments_kept():
    same(r"{ \frac { 1 } { L ^ { 2 } } }", r"\frac{1}{L^2}")
    assert to_string(r"\sqrt[3]{x}") == r"\sqrt [ 3 ] { x }"
    assert to_string(r"\mathbb{R}") == r"\mathbb { R }"


def test_font_wrappers_unwrapped():
    same(r"\mathrm{d}x", "dx")
    same(r"\operatorname{sin} x", "sin x")


def test_visible_differences_survive():
    assert to_string("x^2") != to_string("x_2")
    assert to_string(r"\alpha") != to_string(r"a")


def test_scores():
    s = score_pairs([r"\frac{a}{b}", "x^2"], [r"\frac { a } { b }", "x^3"])
    assert s["exact_match"] == 0.5
    assert s["within_1_token"] == 1.0
    assert 0 < s["cer"] < 0.5


def test_old_font_switches_and_dots():
    same(r"{ \bf C } _ { i }", r"\mathbf{C}_i")
    same(r"( r = 1 , . . . , R )", r"(r=1,\ldots,R)")
    same(r"a + \cdots + b", r"a+\dots+b")


def test_command_arguments():
    same(r"R _ { \alpha { \bar { \beta } } }", r"R_{\alpha\bar\beta}")
    same(r"\frac12", r"\frac{1}{2}")
    same(r"\sqrt[n]x", r"\sqrt[n]{x}")


def test_pen_ambiguous_accents():
    same(r"\bar{R}", r"\overline{R}")
    same(r"\widehat{x}", r"\hat x")
