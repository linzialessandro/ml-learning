"""CPU-only synthetic composer for multi-formula line and page images.

Builds multi-formula line and page training/evaluation examples from existing
single-formula manifests (IM2LATEX printed, MathWriting and CROHME handwritten)
without introducing any external page dataset with an incompatible license.

Target LaTeX format
-------------------
Formulas on a composed page are joined in reading order (top-to-bottom by row,
left-to-right within a row) inside a ``\\begin{gathered} ... \\end{gathered}``
environment with `` \\\\ `` separating consecutive formulas, one formula per
line::

    \\begin{gathered}
    <formula_1> \\\\
    <formula_2> \\\\
    <formula_3>
    \\end{gathered}

Why ``\\begin{gathered}`` instead of raw newlines or ``align``:
1. ``mathocr.metrics.compiles`` wraps predictions in ``\\[ ... \\]`` with
   ``amsmath``. Raw newlines collapse onto a single line in display math mode,
   whereas ``gathered`` is valid inside ``\\[ ... \\]`` and renders one formula
   per line.
2. ``mathocr.normalize.normalize`` strips whitespace (including newlines) and
   strips ``equation``/``align`` wrappers, but preserves ``\\begin{gathered}``,
   ``\\end{gathered}``, and ``\\\\`` as explicit tokens. Line boundaries are
   therefore kept intact for exact-match, CER, and token-edit scoring.
3. Unlike ``align`` or ``aligned``, ``gathered`` requires no ``&`` alignment
   columns, avoiding arbitrary column-alignment ambiguity.

Split isolation
---------------
Composing a page from records belonging to different splits raises
``ValueError``. Use :func:`compose_by_split` to partition a multi-split pool
and compose each split independently.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import random
import re
from typing import Iterable, Sequence

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .normalize import to_string

SOURCE_LICENSES = {
    "im2latex": "CC0-1.0",
    "mathwriting": "CC-BY-NC-SA-4.0",
    "crohme2019": "CC-BY-NC-SA-3.0",
    "crohme2023": "CC-BY-NC-SA-3.0",
}

LATEX_ENV = "gathered"
LATEX_LINE_SEP = r" \\" + "\n"

_SPLIT_SUFFIX = re.compile(r"_(train|val|test)\.jsonl$")


@dataclass(frozen=True)
class FormulaRecord:
    """Single-formula input record with source, split, and license provenance."""

    id: str
    image_path: str
    latex: str
    source: str
    license: str
    split: str
    latex_norm: str = ""


@dataclass(frozen=True)
class ComposeConfig:
    """Configuration for synthetic page / line composition."""

    min_formulas: int = 2
    max_formulas: int = 6
    layout: str = "page"  # "page", "line", or "mixed"
    background: str = "white"  # "white", "ruled", "noise", "ruled_noise", "random"
    canvas_width: int = 1024
    margin_x: int = 48
    margin_y: int = 48
    min_line_gap: int = 24
    max_line_gap: int = 60
    min_col_gap: int = 28
    max_col_gap: int = 64
    scale_min: float = 0.8
    scale_max: float = 1.2
    max_rotation: float = 3.0
    max_per_row: int = 2  # in "page" mode, up to 2 short formulas may share a row


def infer_license(source: str, explicit: str | None = None) -> str:
    """Return explicit license if given, else canonical license for source."""
    if explicit and explicit.strip():
        return explicit.strip()
    return SOURCE_LICENSES.get(source, "unknown")


def combine_licenses(licenses: Iterable[str]) -> str:
    """Derive the effective combined license for a composed page.

    Rules follow ``docs/datasets.md``:
    - All ``CC0-1.0`` -> ``CC0-1.0``.
    - Any ``CC-BY-NC-SA-4.0`` combined with CC0 / CC-BY-NC-SA-3.0 ->
      ``CC-BY-NC-SA-4.0``.
    - ``CC-BY-NC-SA-3.0`` alone or with ``CC0-1.0`` -> ``CC-BY-NC-SA-3.0``.
    - Identical licenses -> that license.
    - Otherwise -> deterministic ``" + "`` join of sorted unique licenses so no
      license obligation is silently dropped.
    """
    unique = sorted({lic.strip() for lic in licenses if lic and lic.strip()})
    if not unique:
        return "unknown"
    if "unknown" in unique:
        return "unknown"
    u = set(unique)
    if u == {"CC0-1.0"}:
        return "CC0-1.0"
    if u <= {"CC0-1.0", "CC-BY-NC-SA-3.0"}:
        return "CC-BY-NC-SA-3.0"
    if u <= {"CC0-1.0", "CC-BY-NC-SA-3.0", "CC-BY-NC-SA-4.0"}:
        return "CC-BY-NC-SA-4.0"
    if len(unique) == 1:
        return unique[0]
    return " + ".join(unique)


def join_latex(formulas: Sequence[str]) -> str:
    """Join formula LaTeX strings in reading order inside ``\\begin{gathered}``."""
    cleaned = [f.strip() for f in formulas if f and f.strip()]
    if not cleaned:
        return ""
    body = LATEX_LINE_SEP.join(cleaned)
    return f"\\begin{{{LATEX_ENV}}}\n{body}\n\\end{{{LATEX_ENV}}}"


def split_joined_latex(page_latex: str) -> list[str]:
    """Inverse of :func:`join_latex` for verification and downstream parsing."""
    s = page_latex.strip()
    prefix = f"\\begin{{{LATEX_ENV}}}"
    suffix = f"\\end{{{LATEX_ENV}}}"
    if s.startswith(prefix) and s.endswith(suffix):
        s = s[len(prefix) : -len(suffix)].strip()
    if not s:
        return []
    return [part.strip() for part in s.split(LATEX_LINE_SEP)]


def _infer_split_from_path(path: str) -> str | None:
    m = _SPLIT_SUFFIX.search(os.path.basename(path))
    return m.group(1) if m else None


def load_manifest(
    paths: str | Sequence[str],
    *,
    split: str | None = None,
    image_root: str | None = None,
) -> list[FormulaRecord]:
    """Load single-formula records from one or more JSONL manifest files.

    Each JSON line must contain at least ``image``, ``latex``, and ``source``.
    ``license`` is inferred from ``source`` when omitted. ``split`` is read from
    the record, inferred from ``*_<split>.jsonl``, or taken from the ``split``
    argument; records without any split raise ``ValueError`` so splits can
    never be mixed silently.
    """
    if isinstance(paths, str):
        paths = [paths]
    records: list[FormulaRecord] = []
    for manifest_path in paths:
        manifest_dir = os.path.dirname(os.path.abspath(manifest_path))
        root = os.path.abspath(image_root) if image_root else manifest_dir
        inferred_split = _infer_split_from_path(manifest_path)
        with open(manifest_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rec_split = row.get("split") or inferred_split or split
                if not rec_split:
                    raise ValueError(
                        f"Record {idx} in {manifest_path} has no 'split' field "
                        "and split could not be inferred from filename."
                    )
                if split is not None and rec_split != split:
                    continue
                source = row.get("source")
                if not source:
                    raise ValueError(f"Record {idx} in {manifest_path} missing 'source'.")
                latex = row.get("latex", "")
                if not latex or not latex.strip():
                    continue
                img_rel = row["image"]
                img_path = (
                    img_rel
                    if os.path.isabs(img_rel)
                    else os.path.join(root, img_rel)
                )
                rec_id = str(row.get("id") or f"{source}-{rec_split}-{idx}")
                lic = infer_license(source, row.get("license"))
                norm = row.get("latex_norm") or to_string(latex)
                records.append(
                    FormulaRecord(
                        id=rec_id,
                        image_path=img_path,
                        latex=latex.strip(),
                        source=source,
                        license=lic,
                        split=rec_split,
                        latex_norm=norm,
                    )
                )
    return records


def _assert_single_split(records: Sequence[FormulaRecord]) -> str:
    if not records:
        raise ValueError("Cannot compose from an empty record list.")
    splits = {r.split for r in records}
    if len(splits) != 1:
        raise ValueError(
            f"Split isolation violation: cannot mix splits {sorted(splits)}."
        )
    return next(iter(splits))


def _prepare_formula_patch(
    img: Image.Image,
    rng: random.Random,
    cfg: ComposeConfig,
    max_width: int,
) -> Image.Image:
    """Scale and slightly rotate a single formula image on a white background."""
    patch = img.convert("RGB")
    scale = rng.uniform(cfg.scale_min, cfg.scale_max)
    w = max(1, round(patch.width * scale))
    h = max(1, round(patch.height * scale))
    if w > max_width:
        shrink = max_width / w
        w = max(1, round(w * shrink))
        h = max(1, round(h * shrink))
    if (w, h) != patch.size:
        patch = patch.resize((w, h), Image.BICUBIC)
    if cfg.max_rotation > 0:
        angle = rng.uniform(-cfg.max_rotation, cfg.max_rotation)
        if abs(angle) > 1e-3:
            patch = patch.rotate(
                angle,
                resample=Image.BICUBIC,
                expand=True,
                fillcolor=(255, 255, 255),
            )
            if patch.width > max_width:
                shrink = max_width / patch.width
                patch = patch.resize(
                    (max(1, round(patch.width * shrink)), max(1, round(patch.height * shrink))),
                    Image.BICUBIC,
                )
    return patch


def _make_background(
    width: int,
    height: int,
    mode: str,
    rng: random.Random,
) -> tuple[Image.Image, str]:
    """Create a deterministic white, ruled, noisy, or ruled+noisy canvas."""
    if mode == "random":
        mode = rng.choice(["white", "ruled", "noise", "ruled_noise"])
    if mode not in ("white", "ruled", "noise", "ruled_noise"):
        raise ValueError(f"Unknown background mode: {mode!r}")

    if mode == "white":
        return Image.new("RGB", (width, height), (255, 255, 255)), mode

    # Subtle paper tint for non-white modes
    tint = (
        rng.randint(245, 255),
        rng.randint(243, 254),
        rng.randint(235, 250),
    )
    canvas = Image.new("RGB", (width, height), tint)

    if mode in ("ruled", "ruled_noise"):
        draw = ImageDraw.Draw(canvas)
        step = rng.randint(36, 56)
        offset = rng.randint(24, step)
        line_color = (
            rng.randint(195, 220),
            rng.randint(210, 232),
            rng.randint(230, 246),
        )
        for y in range(offset, height, step):
            draw.line([(0, y), (width - 1, y)], fill=line_color, width=1)
        if rng.random() < 0.5:
            margin_x = rng.randint(40, max(41, min(96, width // 6)))
            margin_color = (
                rng.randint(228, 244),
                rng.randint(190, 212),
                rng.randint(190, 212),
            )
            draw.line([(margin_x, 0), (margin_x, height - 1)], fill=margin_color, width=1)

    if mode in ("noise", "ruled_noise"):
        # Fast deterministic paper grain: low-res random luminance tile upscaled
        tile_w = max(16, min(128, width // 4))
        tile_h = max(16, min(128, height // 4))
        strength = rng.randint(6, 16)
        noise_bytes = bytes(
            rng.randint(255 - strength, 255) for _ in range(tile_w * tile_h)
        )
        grain = Image.frombytes("L", (tile_w, tile_h), noise_bytes).resize(
            (width, height), Image.BILINEAR
        )
        grain_rgb = Image.merge("RGB", (grain, grain, grain))
        canvas = ImageChops.multiply(canvas, grain_rgb)
        if rng.random() < 0.35:
            canvas = canvas.filter(ImageFilter.GaussianBlur(radius=0.4))

    return canvas, mode


def _layout_rows(
    patches: Sequence[Image.Image],
    layout: str,
    cfg: ComposeConfig,
    rng: random.Random,
) -> tuple[int, int, list[tuple[int, int, int, int, int]]]:
    """Compute non-overlapping bounding boxes in reading order.

    Returns ``(canvas_width, canvas_height, placements)`` where each placement
    is ``(x0, y0, x1, y1, line_idx)`` corresponding 1-to-1 with ``patches``.
    """
    if layout == "line":
        gaps = [
            rng.randint(cfg.min_col_gap, cfg.max_col_gap)
            for _ in range(max(0, len(patches) - 1))
        ]
        max_h = max(p.height for p in patches)
        jitter_pad = 12
        canvas_w = (
            2 * cfg.margin_x + sum(p.width for p in patches) + sum(gaps)
        )
        canvas_h = 2 * cfg.margin_y + max_h + jitter_pad
        placements: list[tuple[int, int, int, int, int]] = []
        x = cfg.margin_x
        for i, p in enumerate(patches):
            slack = max_h - p.height + jitter_pad
            y = cfg.margin_y + (rng.randint(0, slack) if slack > 0 else 0)
            placements.append((x, y, x + p.width, y + p.height, 0))
            x += p.width + (gaps[i] if i < len(gaps) else 0)
        return canvas_w, canvas_h, placements

    # "page" layout: group patches into horizontal rows stacked top-to-bottom.
    content_w = max(64, cfg.canvas_width - 2 * cfg.margin_x)
    rows: list[list[tuple[int, Image.Image]]] = []
    idx = 0
    while idx < len(patches):
        row = [(idx, patches[idx])]
        used_w = patches[idx].width
        idx += 1
        while (
            idx < len(patches)
            and len(row) < cfg.max_per_row
            and rng.random() < 0.35
        ):
            gap = cfg.min_col_gap
            nxt = patches[idx]
            if used_w + gap + nxt.width <= content_w:
                row.append((idx, nxt))
                used_w += gap + nxt.width
                idx += 1
            else:
                break
        rows.append(row)

    placements = [None] * len(patches)  # type: ignore[list-item]
    y = cfg.margin_y
    actual_max_x = cfg.canvas_width
    for line_idx, row in enumerate(rows):
        row_h = max(p.height for _, p in row)
        col_gaps = [
            rng.randint(cfg.min_col_gap, cfg.max_col_gap)
            for _ in range(max(0, len(row) - 1))
        ]
        row_total_w = sum(p.width for _, p in row) + sum(col_gaps)
        if row_total_w > content_w and col_gaps:
            # Clamp gaps to min_col_gap so the row stays inside margins
            col_gaps = [cfg.min_col_gap] * len(col_gaps)
            row_total_w = sum(p.width for _, p in row) + sum(col_gaps)
        free_x = max(0, content_w - row_total_w)
        # Left-aligned with random indent (or centered)
        indent = rng.randint(0, free_x) if free_x > 0 else 0
        x = cfg.margin_x + indent
        for pos, (orig_i, p) in enumerate(row):
            dy = (row_h - p.height) // 2
            x0, y0 = x, y + dy
            x1, y1 = x0 + p.width, y0 + p.height
            placements[orig_i] = (x0, y0, x1, y1, line_idx)
            actual_max_x = max(actual_max_x, x1 + cfg.margin_x)
            x = x1 + (col_gaps[pos] if pos < len(col_gaps) else 0)
        y += row_h
        if line_idx + 1 < len(rows):
            y += rng.randint(cfg.min_line_gap, cfg.max_line_gap)

    canvas_h = y + cfg.margin_y
    return actual_max_x, canvas_h, placements


def compose_page(
    records: Sequence[FormulaRecord],
    *,
    rng: random.Random,
    cfg: ComposeConfig | None = None,
    page_id: str = "page-0",
    images: Sequence[Image.Image] | None = None,
) -> tuple[Image.Image, dict]:
    """Compose a single multi-formula page or line from ``records``.

    All records MUST belong to the same split; otherwise ``ValueError`` is
    raised. Returns ``(pil_image, metadata_dict)``.
    """
    cfg = cfg or ComposeConfig()
    split = _assert_single_split(records)
    if len(records) < 1:
        raise ValueError("Need at least one formula record to compose a page.")

    layout = cfg.layout
    if layout == "mixed":
        layout = rng.choice(["page", "line"])
    if layout not in ("page", "line"):
        raise ValueError(f"Unknown layout mode: {layout!r}")

    loaded = (
        list(images)
        if images is not None
        else [Image.open(r.image_path).convert("RGB") for r in records]
    )
    if len(loaded) != len(records):
        raise ValueError("images length must match records length.")

    max_patch_w = max(64, cfg.canvas_width - 2 * cfg.margin_x)
    patches = [
        _prepare_formula_patch(im, rng, cfg, max_patch_w) for im in loaded
    ]
    canvas_w, canvas_h, placements = _layout_rows(patches, layout, cfg, rng)
    canvas, bg_used = _make_background(canvas_w, canvas_h, cfg.background, rng)

    items = []
    for rec, patch, (x0, y0, x1, y1, line_idx) in zip(records, patches, placements):
        region = canvas.crop((x0, y0, x1, y1))
        blended = ImageChops.multiply(region, patch)
        canvas.paste(blended, (x0, y0))
        items.append(
            {
                "id": rec.id,
                "source": rec.source,
                "split": rec.split,
                "license": rec.license,
                "latex": rec.latex,
                "latex_norm": rec.latex_norm or to_string(rec.latex),
                "bbox": [x0, y0, x1, y1],
                "line": line_idx,
            }
        )

    latex = join_latex([it["latex"] for it in items])
    latex_norm = to_string(latex)
    sources = sorted({it["source"] for it in items})
    licenses = sorted({it["license"] for it in items})
    combined_license = combine_licenses(licenses)

    meta = {
        "id": page_id,
        "split": split,
        "layout": layout,
        "background": bg_used,
        "width": canvas_w,
        "height": canvas_h,
        "num_formulas": len(items),
        "latex": latex,
        "latex_norm": latex_norm,
        "sources": sources,
        "licenses": licenses,
        "license": combined_license,
        "items": items,
    }
    return canvas, meta


def compose_dataset(
    records: Sequence[FormulaRecord],
    out_dir: str,
    *,
    num_pages: int,
    seed: int = 0,
    cfg: ComposeConfig | None = None,
    manifest_name: str | None = None,
) -> dict:
    """Compose ``num_pages`` synthetic pages from a single-split record pool.

    Raises ``ValueError`` if ``records`` contains multiple splits.
    Writes PNGs to ``<out_dir>/images/<split>/<page_id>.png`` and JSONL to
    ``<out_dir>/<manifest_name>`` (default ``pages_<split>.jsonl``).
    """
    cfg = cfg or ComposeConfig()
    if cfg.min_formulas < 1 or cfg.max_formulas < cfg.min_formulas:
        raise ValueError(
            f"Invalid formula count range: [{cfg.min_formulas}, {cfg.max_formulas}]"
        )
    split = _assert_single_split(records)
    rng = random.Random(seed)

    img_dir = os.path.join(out_dir, "images", split)
    os.makedirs(img_dir, exist_ok=True)
    mname = manifest_name or f"pages_{split}.jsonl"
    manifest_path = os.path.join(out_dir, mname)

    pool = list(records)
    page_licenses: set[str] = set()
    page_sources: set[str] = set()

    with open(manifest_path, "w", encoding="utf-8") as f:
        for i in range(num_pages):
            k = rng.randint(cfg.min_formulas, cfg.max_formulas)
            if len(pool) >= k:
                chosen = rng.sample(pool, k)
            else:
                chosen = [rng.choice(pool) for _ in range(k)]
            page_id = f"page-{split}-{i:06d}"
            img, meta = compose_page(chosen, rng=rng, cfg=cfg, page_id=page_id)
            rel_img = os.path.join("images", split, f"{page_id}.png")
            img.save(os.path.join(out_dir, rel_img))
            meta["image"] = rel_img
            page_licenses.update(meta["licenses"])
            page_sources.update(meta["sources"])
            f.write(json.dumps(meta) + "\n")

    return {
        "split": split,
        "manifest": manifest_path,
        "num_pages": num_pages,
        "sources": sorted(page_sources),
        "licenses": sorted(page_licenses),
        "license": combine_licenses(page_licenses),
    }


def compose_by_split(
    records: Sequence[FormulaRecord],
    out_dir: str,
    *,
    num_pages: int,
    seed: int = 0,
    cfg: ComposeConfig | None = None,
    splits: Sequence[str] | None = None,
) -> dict[str, dict]:
    """Partition ``records`` by split and compose each split independently.

    Ensures strict split isolation: ``train`` pages are composed exclusively
    from ``train`` examples, ``val`` from ``val``, ``test`` from ``test``.
    """
    by_split: dict[str, list[FormulaRecord]] = {}
    for rec in records:
        if splits is not None and rec.split not in splits:
            continue
        by_split.setdefault(rec.split, []).append(rec)

    results: dict[str, dict] = {}
    for split_idx, split_name in enumerate(sorted(by_split)):
        # Derive a deterministic per-split seed so adding/removing a split
        # does not alter other splits' output when splits are processed by name.
        split_seed = seed + (sum(ord(c) for c in split_name) * 1009)
        results[split_name] = compose_dataset(
            by_split[split_name],
            out_dir,
            num_pages=num_pages,
            seed=split_seed,
            cfg=cfg,
        )
    return results
