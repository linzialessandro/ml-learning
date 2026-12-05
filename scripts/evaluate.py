#!/usr/bin/env python3
"""Score prediction files from predict.py (or any {id, ref, hyp} JSONL).

    python scripts/evaluate.py results/zero_shot_cpu [--no-compile]

Writes ``<dir>/metrics.json`` and prints a Markdown table. Compile rate needs
pdflatex with amsmath (TeX Live); without it, pass --no-compile.
"""
import argparse
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mathocr.metrics import can_render, compile_rate, render_match_rate, score_pairs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir")
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args()
    use_tex = not a.no_compile and shutil.which("pdflatex")
    use_render = bool(use_tex and can_render())
    res = {}
    for p in sorted(glob.glob(os.path.join(a.pred_dir, "*.jsonl"))):
        rows = [json.loads(l) for l in open(p)]
        if not rows or "hyp" not in rows[0]:
            continue
        refs = [r["ref"] for r in rows]
        hyps = [r["hyp"] for r in rows]
        s = score_pairs(refs, hyps)
        s["render_match"] = render_match_rate(refs, hyps, use_tex=use_render)
        if use_tex:
            s["compile_rate"] = compile_rate(hyps)
            s["ref_compile_rate"] = compile_rate(refs)
        secs = [r.get("seconds") for r in rows if r.get("seconds") is not None]
        if secs:
            s["seconds_per_image"] = sum(secs) / len(secs)
        res[os.path.basename(p)[:-6]] = s
    json.dump(res, open(os.path.join(a.pred_dir, "metrics.json"), "w"), indent=1)
    cols = ["n", "exact_match", "render_match", "within_1_token", "cer", "bleu4", "compile_rate", "seconds_per_image"]
    print("| source | " + " | ".join(cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for k, s in res.items():
        cells = []
        for c in cols:
            v = s.get(c)
            cells.append("" if v is None else (str(v) if c == "n" else
                         f"{100 * v:.1f}%" if c in ("exact_match", "render_match", "within_1_token", "compile_rate")
                         else f"{v:.3f}" if c == "cer" else f"{v:.1f}"))
        print(f"| {k} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
