"""Offline checks of the data round trip (no network, no model)."""
import glob
import json
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import hub_data  # noqa: E402
from mathocr.data import clean_handwriting, inkml_truth  # noqa: E402


def _fake_data(d, n=3):
    os.makedirs(os.path.join(d, "images", "x", "test"))
    with open(os.path.join(d, "x_test.jsonl"), "w") as f:
        for i in range(n):
            rel = f"images/x/test/{i}.png"
            Image.new("RGB", (40, 20), "white").save(os.path.join(d, rel))
            f.write(json.dumps({"id": str(i), "image": rel, "latex": "x", "latex_norm": "x"}) + "\n")


def test_tar_round_trip(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _fake_data(str(src))
    tars = [t for _, t in hub_data.build_tars(str(src))]
    hub_data.extract(tars, str(dst))
    assert len(open(dst / "x_test.jsonl").readlines()) == 3
    assert len(glob.glob(str(dst / "images/x/test/*.png"))) == 3


def test_inkml_truth_reads_only_the_label():
    ink = ('<ink><annotation type="writer">W1</annotation><annotation type="age">41</annotation>'
           '<annotation type="truth">$x &lt; 1$</annotation></ink>')
    assert inkml_truth(ink) == "$x < 1$"


def test_clean_handwriting_crops_to_ink():
    im = Image.new("RGB", (1000, 1000), "white")
    ImageDraw.Draw(im).line([(400, 500), (600, 500)], fill="black", width=1)
    out = clean_handwriting(im)
    assert out.width < 300 and out.height < 60
