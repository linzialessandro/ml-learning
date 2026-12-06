#!/usr/bin/env python3
"""Compose synthetic multi-formula line and page images from single-formula manifests.

Examples:
    # Compose from explicit JSONL manifests (splits are kept strictly isolated)
    python scripts/compose_pages.py \\
        --manifests data/sample/im2latex_test.jsonl data/sample/mathwriting_test.jsonl \\
        --out data/pages --num-pages 50 --seed 42

    # Compose from a prepared data directory (train from train, test from test)
    python scripts/compose_pages.py \\
        --data-dir data/full --splits train val test \\
        --out data/pages --num-pages 1000 --background random --seed 0

Writes ``<out>/pages_<split>.jsonl``, PNGs under ``<out>/images/<split>/``,
and ``<out>/stats.json`` with per-split provenance and license summaries.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mathocr.compose import ComposeConfig, compose_by_split, load_manifest  # noqa: E402


def _collect_manifests(manifests: list[str], data_dir: str | None, splits: list[str] | None) -> list[str]:
    paths = list(manifests)
    if data_dir:
        if splits:
            for sp in splits:
                paths.extend(sorted(glob.glob(os.path.join(data_dir, f"*_{sp}.jsonl"))))
        else:
            for sp in ("train", "val", "test"):
                paths.extend(sorted(glob.glob(os.path.join(data_dir, f"*_{sp}.jsonl"))))
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for p in paths:
        ap = os.path.abspath(p)
        if ap not in seen:
            seen.add(ap)
            unique.append(p)
    return unique


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="CPU-only synthetic composer for multi-formula line and page images."
    )
    ap.add_argument(
        "--manifests",
        nargs="+",
        default=[],
        help="Input JSONL manifests with (image, latex, source, license/split) rows.",
    )
    ap.add_argument(
        "--data-dir",
        default=None,
        help="Directory of <source>_<split>.jsonl manifests (from prepare_data.py).",
    )
    ap.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Optional subset of splits to compose (e.g. train val test).",
    )
    ap.add_argument("--out", required=True, help="Output directory for images and JSONL manifests.")
    ap.add_argument("--num-pages", type=int, default=100, help="Pages to compose per split.")
    ap.add_argument("--min-formulas", type=int, default=2, help="Min formulas per page (default 2).")
    ap.add_argument("--max-formulas", type=int, default=6, help="Max formulas per page (default 6).")
    ap.add_argument(
        "--layout",
        choices=("page", "line", "mixed"),
        default="page",
        help="Layout mode: multi-line page, single line, or mixed.",
    )
    ap.add_argument(
        "--background",
        choices=("white", "ruled", "noise", "ruled_noise", "random"),
        default="white",
        help="Canvas background style.",
    )
    ap.add_argument("--canvas-width", type=int, default=1024, help="Target page width in px.")
    ap.add_argument("--scale-min", type=float, default=0.8, help="Min formula scale factor.")
    ap.add_argument("--scale-max", type=float, default=1.2, help="Max formula scale factor.")
    ap.add_argument("--max-rotation", type=float, default=3.0, help="Max rotation in degrees.")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for deterministic output.")
    ap.add_argument(
        "--image-root",
        default=None,
        help="Base directory for relative image paths (defaults to each manifest's directory).",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, dict]:
    a = parse_args(argv)
    manifest_paths = _collect_manifests(a.manifests, a.data_dir, a.splits)
    if not manifest_paths:
        raise SystemExit("No input manifests found. Pass --manifests or --data-dir.")

    records = load_manifest(manifest_paths, image_root=a.image_root)
    if not records:
        raise SystemExit("Input manifests contained no usable formula records.")

    cfg = ComposeConfig(
        min_formulas=a.min_formulas,
        max_formulas=a.max_formulas,
        layout=a.layout,
        background=a.background,
        canvas_width=a.canvas_width,
        scale_min=a.scale_min,
        scale_max=a.scale_max,
        max_rotation=a.max_rotation,
    )
    os.makedirs(a.out, exist_ok=True)
    summary = compose_by_split(
        records,
        a.out,
        num_pages=a.num_pages,
        seed=a.seed,
        cfg=cfg,
        splits=a.splits,
    )
    stats_path = os.path.join(a.out, "stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    for split_name, info in summary.items():
        print(
            f"{split_name}: {info['num_pages']} pages | "
            f"sources={info['sources']} | license={info['license']}",
            flush=True,
        )
    return summary


if __name__ == "__main__":
    main()
