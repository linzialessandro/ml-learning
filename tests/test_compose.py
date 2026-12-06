"""CPU-only offline tests for synthetic multi-formula line and page composition."""
import json
import os
import random
import sys

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import compose_pages as cli  # noqa: E402
from mathocr.compose import (  # noqa: E402
    ComposeConfig,
    FormulaRecord,
    combine_licenses,
    compose_by_split,
    compose_dataset,
    compose_page,
    join_latex,
    load_manifest,
    split_joined_latex,
)
from mathocr.normalize import to_string  # noqa: E402


def _make_formula_image(path, width=160, height=48, seed=0):
    rng = random.Random(seed)
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = height // 2
    draw.line([(10, y), (width - 10, y)], fill=(15, 15, 15), width=3)
    draw.rectangle(
        [(20, 8), (20 + rng.randint(15, 40), height - 8)],
        outline=(0, 0, 0),
        width=2,
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)


def _write_fake_dataset(root):
    """Create a small multi-source, multi-split dataset with images and manifests."""
    os.makedirs(root, exist_ok=True)
    specs = [
        ("im2latex", "train", "CC0-1.0", ["a + b", r"\frac{1}{2}", "x^{2} + 1", r"\sum_{i=1}^{n} i"]),
        ("mathwriting", "train", "CC-BY-NC-SA-4.0", ["y = mx + b", r"\int_{0}^{1} x dx", r"\alpha + \beta"]),
        ("crohme2019", "train", "CC-BY-NC-SA-3.0", [r"\sqrt{x}", "f(x) = 0", "2x + 3y = 5"]),
        ("im2latex", "test", "CC0-1.0", ["p + q = 1", r"\frac{d}{dx} e^{x}", r"\sin(\theta)"]),
        ("mathwriting", "test", "CC-BY-NC-SA-4.0", ["E = mc^{2}", r"\lim_{n \to \infty} \frac{1}{n}", r"\Delta x"]),
    ]
    manifest_paths = []
    idx = 0
    for source, split, lic, formulas in specs:
        mpath = os.path.join(root, f"{source}_{split}.jsonl")
        manifest_paths.append(mpath)
        with open(mpath, "w", encoding="utf-8") as f:
            for j, latex in enumerate(formulas):
                idx += 1
                rel = os.path.join("images", source, split, f"{source}_{split}_{j}.png")
                _make_formula_image(
                    os.path.join(root, rel),
                    width=120 + (idx % 4) * 55,
                    height=40 + (idx % 3) * 18,
                    seed=idx,
                )
                row = {
                    "id": f"{source}-{split}-{j}",
                    "source": source,
                    "split": split,
                    "license": lic,
                    "image": rel,
                    "latex": latex,
                    "latex_norm": to_string(latex),
                }
                f.write(json.dumps(row) + "\n")
    return manifest_paths


def _boxes_overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def test_determinism_with_seed(tmp_path):
    data_dir = tmp_path / "data"
    manifests = _write_fake_dataset(str(data_dir))
    records = load_manifest(manifests, split="train")

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    out_c = tmp_path / "out_c"
    cfg = ComposeConfig(min_formulas=2, max_formulas=5, layout="mixed", background="random")

    compose_dataset(records, str(out_a), num_pages=6, seed=42, cfg=cfg)
    compose_dataset(records, str(out_b), num_pages=6, seed=42, cfg=cfg)
    compose_dataset(records, str(out_c), num_pages=6, seed=99, cfg=cfg)

    manifest_a = (out_a / "pages_train.jsonl").read_text(encoding="utf-8")
    manifest_b = (out_b / "pages_train.jsonl").read_text(encoding="utf-8")
    manifest_c = (out_c / "pages_train.jsonl").read_text(encoding="utf-8")
    assert manifest_a == manifest_b
    assert manifest_a != manifest_c

    for row in map(json.loads, manifest_a.splitlines()):
        img_a = (out_a / row["image"]).read_bytes()
        img_b = (out_b / row["image"]).read_bytes()
        assert img_a == img_b


def test_split_isolation_rejects_mixed_splits(tmp_path):
    data_dir = tmp_path / "data"
    manifests = _write_fake_dataset(str(data_dir))
    all_records = load_manifest(manifests)

    train_rec = next(r for r in all_records if r.split == "train")
    test_rec = next(r for r in all_records if r.split == "test")

    with pytest.raises(ValueError, match="Split isolation"):
        compose_page([train_rec, test_rec], rng=random.Random(0))

    with pytest.raises(ValueError, match="Split isolation"):
        compose_dataset([train_rec, test_rec], str(tmp_path / "bad"), num_pages=2, seed=0)


def test_split_isolation_by_split_and_cli(tmp_path):
    data_dir = tmp_path / "data"
    _write_fake_dataset(str(data_dir))
    out_dir = tmp_path / "pages"

    summary = cli.main([
        "--data-dir", str(data_dir),
        "--out", str(out_dir),
        "--num-pages", "8",
        "--min-formulas", "2",
        "--max-formulas", "5",
        "--background", "random",
        "--seed", "7",
    ])

    assert set(summary.keys()) == {"train", "test"}

    for split_name in ("train", "test"):
        rows = [
            json.loads(line)
            for line in (out_dir / f"pages_{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(rows) == 8
        for row in rows:
            assert row["split"] == split_name
            for item in row["items"]:
                assert item["split"] == split_name
                assert f"-{split_name}-" in item["id"]


def test_provenance_and_licenses(tmp_path):
    data_dir = tmp_path / "data"
    manifests = _write_fake_dataset(str(data_dir))
    train_records = load_manifest(manifests, split="train")

    im2_only = [r for r in train_records if r.source == "im2latex"][:3]
    _, meta_cc0 = compose_page(im2_only, rng=random.Random(1), page_id="p-cc0")
    assert meta_cc0["sources"] == ["im2latex"]
    assert meta_cc0["licenses"] == ["CC0-1.0"]
    assert meta_cc0["license"] == "CC0-1.0"
    assert [it["id"] for it in meta_cc0["items"]] == [r.id for r in im2_only]

    mixed = [
        next(r for r in train_records if r.source == "im2latex"),
        next(r for r in train_records if r.source == "mathwriting"),
        next(r for r in train_records if r.source == "crohme2019"),
    ]
    _, meta_mix = compose_page(mixed, rng=random.Random(2), page_id="p-mix")
    assert meta_mix["sources"] == ["crohme2019", "im2latex", "mathwriting"]
    assert meta_mix["licenses"] == ["CC-BY-NC-SA-3.0", "CC-BY-NC-SA-4.0", "CC0-1.0"]
    assert meta_mix["license"] == "CC-BY-NC-SA-4.0"
    for item, rec in zip(meta_mix["items"], mixed):
        assert item["source"] == rec.source
        assert item["license"] == rec.license
        assert item["split"] == rec.split

    # Custom explicit license in manifest is preserved
    custom_dir = tmp_path / "custom"
    img_path = custom_dir / "f.png"
    _make_formula_image(str(img_path))
    mpath = custom_dir / "custom_test.jsonl"
    mpath.write_text(
        json.dumps({"id": "c1", "image": "f.png", "latex": "x=1", "source": "custom", "license": "CC-BY-4.0"}) + "\n",
        encoding="utf-8",
    )
    loaded = load_manifest(str(mpath))
    assert loaded[0].license == "CC-BY-4.0"
    assert combine_licenses(["CC0-1.0", "CC-BY-NC-SA-3.0"]) == "CC-BY-NC-SA-3.0"
    assert combine_licenses(["CC0-1.0", "CC-BY-NC-SA-4.0"]) == "CC-BY-NC-SA-4.0"


@pytest.mark.parametrize("layout", ["page", "line", "mixed"])
def test_label_order_matches_layout_order_and_no_overlap(tmp_path, layout):
    data_dir = tmp_path / "data"
    manifests = _write_fake_dataset(str(data_dir))
    records = load_manifest(manifests, split="train")

    out_dir = tmp_path / f"out_{layout}"
    cfg = ComposeConfig(
        min_formulas=2,
        max_formulas=6,
        layout=layout,
        background="ruled_noise",
        scale_min=0.75,
        scale_max=1.3,
        max_rotation=4.0,
    )
    compose_dataset(records, str(out_dir), num_pages=15, seed=123, cfg=cfg)

    rows = [
        json.loads(line)
        for line in (out_dir / "pages_train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 15

    for row in rows:
        items = row["items"]
        assert 2 <= len(items) <= 6
        assert row["num_formulas"] == len(items)

        # 1. Target LaTeX matches items order exactly
        parts = split_joined_latex(row["latex"])
        assert parts == [it["latex"] for it in items]
        assert row["latex"] == join_latex([it["latex"] for it in items])
        # Normalized target keeps gathered environment and \\ separators
        assert row["latex_norm"].startswith(r"\begin { g a t h e r e d }")
        assert row["latex_norm"].endswith(r"\end { g a t h e r e d }")
        assert row["latex_norm"].count(r"\\") == len(items) - 1

        # 2. Bounding boxes are valid, inside canvas, and strictly non-overlapping
        w, h = row["width"], row["height"]
        for it in items:
            x0, y0, x1, y1 = it["bbox"]
            assert 0 <= x0 < x1 <= w
            assert 0 <= y0 < y1 <= h

        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                assert not _boxes_overlap(items[i]["bbox"], items[j]["bbox"])

        # 3. Reading order: lines non-decreasing, strictly left-to-right within
        #    a line, and strictly top-to-bottom across lines.
        line_spans: dict[int, tuple[int, int]] = {}
        for prev, curr in zip(items, items[1:]):
            assert curr["line"] >= prev["line"]
            if curr["line"] == prev["line"]:
                assert curr["bbox"][0] >= prev["bbox"][2]
        for it in items:
            ln = it["line"]
            y0, y1 = it["bbox"][1], it["bbox"][3]
            if ln not in line_spans:
                line_spans[ln] = (y0, y1)
            else:
                line_spans[ln] = (min(line_spans[ln][0], y0), max(line_spans[ln][1], y1))
        ordered_lines = sorted(line_spans)
        for ln_a, ln_b in zip(ordered_lines, ordered_lines[1:]):
            assert line_spans[ln_b][0] >= line_spans[ln_a][1]


@pytest.mark.parametrize("bg", ["white", "ruled", "noise", "ruled_noise"])
def test_background_modes_preserve_ink(tmp_path, bg):
    data_dir = tmp_path / "data"
    manifests = _write_fake_dataset(str(data_dir))
    records = load_manifest(manifests, split="test")[:3]
    cfg = ComposeConfig(layout="page", background=bg)
    img, meta = compose_page(records, rng=random.Random(5), cfg=cfg, page_id=f"bg-{bg}")

    assert img.mode == "RGB"
    assert img.size == (meta["width"], meta["height"])
    assert meta["background"] == bg
    # Ink from the formulas is dark (< 60) inside every bounding box
    gray = img.convert("L")
    for it in meta["items"]:
        crop = gray.crop(tuple(it["bbox"]))
        lo, _ = crop.getextrema()
        assert lo < 60


def test_missing_split_raises(tmp_path):
    img_path = tmp_path / "a.png"
    _make_formula_image(str(img_path))
    mpath = tmp_path / "unlabelled.jsonl"
    mpath.write_text(
        json.dumps({"image": "a.png", "latex": "x", "source": "im2latex"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split"):
        load_manifest(str(mpath))
