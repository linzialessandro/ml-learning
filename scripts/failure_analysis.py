#!/usr/bin/env python3
"""Sample failures from a prediction directory for manual reading.

    python scripts/failure_analysis.py results/<run> [--n 20] [--seed 0]

Prints (1) predictions that do not compile (with whether the reference does)
and (2) MathWriting misses (normalized exact match fails), each with a coarse
automatic tag: ``runaway`` (hypothesis over 2x the reference tokens),
``short`` (under half), ``same_len`` (substitutions only) or ``edit``
(insertions/deletions). The tags are only a starting point for a human read.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mathocr.metrics import compiles  # noqa: E402
from mathocr.normalize import normalize  # noqa: E402
from mathocr.postprocess import repair  # noqa: E402


def tag(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    if not h:
        return "empty"
    if len(h) > 2 * len(r) + 3:
        return "runaway"
    if len(h) < len(r) / 2:
        return "short"
    return "same_len" if len(h) == len(r) else "edit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    fails = []
    for src in ("crohme2019", "crohme2023", "im2latex", "mathwriting"):
        p = os.path.join(a.pred_dir, f"{src}.jsonl")
        if not os.path.exists(p):
            continue
        for l in open(p):
            r = json.loads(l)
            if not compiles(r["hyp"]):
                fails.append(dict(r, ref_compiles=compiles(r["ref"])))
    print(f"## compile failures: {len(fails)} total; by source:",
          {s: sum(f['source'] == s for f in fails) for s in ('crohme2019', 'crohme2023', 'im2latex', 'mathwriting')})
    fixed = sum(compiles(repair(f["hyp"])) for f in fails)
    print(f"{fixed} of them compile after postprocess.repair (environment names re-glued)")
    print("reference also fails to compile in", sum(not f["ref_compiles"] for f in fails), "of them")
    for f in rnd.sample(fails, min(a.n, len(fails))):
        print(json.dumps({k: f[k] for k in ("source", "ref", "hyp", "ref_compiles")}, ensure_ascii=False))
    rows = [json.loads(l) for l in open(os.path.join(a.pred_dir, "mathwriting.jsonl"))]
    miss = [r for r in rows if normalize(r["ref"]) != normalize(r["hyp"])]
    tags = {}
    for r in miss:
        tags.setdefault(tag(r["ref"], r["hyp"]), 0)
        tags[tag(r["ref"], r["hyp"])] += 1
    print(f"\n## mathwriting misses: {len(miss)} of {len(rows)}; auto tags:", tags)
    for r in rnd.sample(miss, min(a.n, len(miss))):
        print(json.dumps({"ref": " ".join(normalize(r["ref"])), "hyp": " ".join(normalize(r["hyp"])), "tag": tag(r["ref"], r["hyp"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
