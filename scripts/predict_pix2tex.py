#!/usr/bin/env python3
"""Specialist baseline: pix2tex / LaTeX-OCR (MIT, ViT+Transformer trained on
printed formulas). Same output format as predict.py. Install it in its own
environment, since it pins older libraries:

    pip install pix2tex
    python scripts/predict_pix2tex.py --data data/sample --out results/pix2tex_cpu
"""
import argparse
import glob
import json
import os
import time

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from pix2tex.cli import LatexOCR

    model = LatexOCR()
    os.makedirs(a.out, exist_ok=True)
    for man in sorted(glob.glob(os.path.join(a.data, f"*_{a.split}.jsonl"))):
        source = os.path.basename(man)[: -len(f"_{a.split}.jsonl")]
        recs = [json.loads(l) for l in open(man)][: a.limit]
        outp = os.path.join(a.out, f"{source}.jsonl")
        done = {json.loads(l)["id"] for l in open(outp)} if os.path.exists(outp) else set()
        with open(outp, "a") as f:
            for r in recs:
                if r["id"] in done:
                    continue
                t = time.time()
                try:
                    hyp = model(Image.open(os.path.join(a.data, r["image"])).convert("RGB"))
                except Exception as e:  # pix2tex raises on some image sizes
                    hyp = ""
                    print("error", r["id"], repr(e)[:120], flush=True)
                f.write(json.dumps({"id": r["id"], "source": source, "ref": r["latex"],
                                    "hyp": hyp, "seconds": round(time.time() - t, 2)}) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
