#!/usr/bin/env python3
"""Download, normalize and split the sources into JSONL manifests + PNG files.

    # a CPU sample on a local machine (a few MB, nothing committed)
    python scripts/prepare_data.py --out data/sample --limit 100 --splits test
    # the full training set on the Colab runtime
    python scripts/prepare_data.py --out /content/data --crohme-zip /content/CROHME23.zip \
        --splits train val test --train-cap mathwriting=60000 im2latex=30000

Writes ``<out>/<source>_<split>.jsonl`` with one record per line:
``{"id", "source", "split", "image": "images/<source>/<split>/<id>.png",
"latex", "latex_norm"}`` and ``<out>/stats.json``.

Held-out tests: each source keeps its official test split. Training records
whose normalized formula appears in any test manifest are dropped (formula
leakage, counted in stats.json), so a test formula is never seen in training,
even written by another hand.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mathocr.data import SOURCES, download_crohme, iter_source  # noqa: E402
from mathocr.normalize import to_string  # noqa: E402

MAX_TOKENS = 200  # longer labels are dropped: rare, and they dominate sequence memory


def write_split(out, source, split, limit, seed, crohme_zip, banned=None):
    path = os.path.join(out, f"{source}_{split}.jsonl")
    done = set()
    if os.path.exists(path):  # resumable: keep what is already written
        with open(path) as f:
            done = {json.loads(l)["id"] for l in f}
        if limit and len(done) >= limit:
            return {"written": len(done), "resumed": True}
    img_dir = os.path.join(out, "images", source, split)
    os.makedirs(img_dir, exist_ok=True)
    stats = {"written": len(done), "too_long": 0, "empty": 0, "leak": 0}
    with open(path, "a") as f:
        # Cap is applied after filtering (leaks, empty labels), so we iterate the
        # official split until `written` hits `limit`. Passing the cap to the
        # loader as a raw take() would come up short whenever some rows are dropped.
        for r in iter_source(source, split, limit=None, seed=seed, crohme_zip=crohme_zip):
            if r["id"] in done:
                continue
            norm = to_string(r["latex"])
            if not norm:
                stats["empty"] += 1
                continue
            if len(norm.split()) > MAX_TOKENS:
                stats["too_long"] += 1
                continue
            if banned is not None and norm in banned:
                stats["leak"] += 1
                continue
            safe = r["id"].replace("/", "_")
            rel = os.path.join("images", source, split, safe + ".png")
            r["image"].convert("RGB").save(os.path.join(out, rel))
            f.write(json.dumps({"id": r["id"], "source": source, "split": split,
                                "image": rel, "latex": r["latex"], "latex_norm": norm}) + "\n")
            f.flush()
            done.add(r["id"])
            stats["written"] += 1
            if limit and stats["written"] >= limit:
                break
    if stats["written"] == 0 and os.path.exists(path) and os.path.getsize(path) == 0:
        os.remove(path)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", nargs="+", default=SOURCES)
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--limit", type=int, default=None, help="records per source/split")
    ap.add_argument("--train-cap", nargs="*", default=[],
                    help="source=N caps for the train split, e.g. mathwriting=60000")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crohme-zip", default=None,
                    help="local CROHME23.zip; downloaded here if --download-crohme")
    ap.add_argument("--download-crohme", action="store_true")
    a = ap.parse_args()

    caps = {k: int(v) for k, v in (c.split("=") for c in a.train_cap)}
    if a.download_crohme:
        a.crohme_zip = download_crohme(a.crohme_zip or os.path.join(a.out, "CROHME23.zip"))
    os.makedirs(a.out, exist_ok=True)
    stats_path = os.path.join(a.out, "stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}

    order = [s for s in ("test", "val", "train") if s in a.splits]  # tests first: train dedups against them
    banned = set()
    for split in order:
        if split == "train":
            for fn in os.listdir(a.out):
                if fn.endswith("_test.jsonl"):
                    with open(os.path.join(a.out, fn)) as f:
                        banned |= {json.loads(l)["latex_norm"] for l in f}
        for source in a.sources:
            limit = caps.get(source, a.limit) if split == "train" else a.limit
            st = write_split(a.out, source, split, limit, a.seed, a.crohme_zip,
                             banned if split == "train" else None)
            stats[f"{source}_{split}"] = st
            print(source, split, st, flush=True)
            json.dump(stats, open(stats_path, "w"), indent=1)


if __name__ == "__main__":
    main()
