#!/usr/bin/env python3
"""Check a prepared data directory: counts, missing images, train/test overlap."""
import argparse
import glob
import json
import os
from collections import defaultdict


def load_manifests(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        name = os.path.basename(p)[:-6]
        rows = [json.loads(l) for l in open(p)]
        out[name] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    mans = load_manifests(a.dir)
    errors = []
    print("counts:")
    by = defaultdict(lambda: defaultdict(int))
    ids = set()
    for name, rows in mans.items():
        if not rows:
            print(f"  {name}: 0 (empty, skipped)")
            continue
        src, split = name.rsplit("_", 1)
        by[src][split] = len(rows)
        missing = 0
        for r in rows:
            if r["id"] in ids:
                errors.append(f"duplicate id {r['id']}")
            ids.add(r["id"])
            if not os.path.isfile(os.path.join(a.dir, r["image"])):
                missing += 1
        if missing:
            errors.append(f"{name}: {missing} missing images")
        print(f"  {name}: {len(rows)}")
    print("by source:")
    for src in sorted(by):
        parts = " ".join(f"{s}={by[src][s]}" for s in ("train", "val", "test") if s in by[src])
        print(f"  {src}: {parts} total={sum(by[src].values())}")

    train_norm = set()
    test_norm = set()
    for name, rows in mans.items():
        dest = test_norm if name.endswith("_test") else train_norm if name.endswith("_train") else None
        if dest is not None:
            dest |= {r["latex_norm"] for r in rows}
    overlap = train_norm & test_norm
    print(f"unique train formulas: {len(train_norm)}")
    print(f"unique test formulas: {len(test_norm)}")
    print(f"train/test formula overlap: {len(overlap)}")
    if overlap:
        errors.append(f"train/test overlap {len(overlap)}")
        for s in list(overlap)[:5]:
            print("  example:", s[:120])

    stats_path = os.path.join(a.dir, "stats.json")
    if os.path.exists(stats_path):
        stats = json.load(open(stats_path))
        print("stats.json:")
        for k, v in stats.items():
            print(f"  {k}: {v}")

    if errors:
        print("FAIL")
        for e in errors:
            print(" ", e)
        raise SystemExit(1)
    print("VERIFY_OK")


if __name__ == "__main__":
    main()
