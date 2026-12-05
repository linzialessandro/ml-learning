#!/usr/bin/env python3
"""Runtime-side helper: pack the newest checkpoint for download, or unpack an
uploaded one so ``train.py`` resumes from it. Uses only the standard library.

    python colab/ckpt_pack.py pack   [--ckpt /content/ckpt] [--out /content/ckpt_pack]
    python colab/ckpt_pack.py unpack [--inbox /content/ckpt_in] [--ckpt /content/ckpt]

pack   -> <out>/ckpt.tar and <out>/ckpt.json {name, bytes, sha256, step}.
          The tar holds the newest checkpoint-N/ (adapter, optimizer, scheduler,
          scaler, RNG, trainer_state) and, if present, adapter/ and
          train_metrics.json. Older checkpoints are not included.
unpack -> joins <inbox>/part-NNNNN files in order, checks the sha256 and size
          from <inbox>/manifest.json, extracts into --ckpt.
"""
import argparse
import glob
import hashlib
import json
import os
import tarfile


def sha256_file(path, buf=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                return h.hexdigest()
            h.update(b)


def newest_checkpoint(d):
    cks = glob.glob(os.path.join(d, "checkpoint-*"))
    cks = [c for c in cks if os.path.isfile(os.path.join(c, "trainer_state.json"))]
    return max(cks, key=lambda p: int(p.rsplit("-", 1)[-1])) if cks else None


def pack(ckpt, out):
    ck = newest_checkpoint(ckpt)
    if not ck:
        raise SystemExit(f"no complete checkpoint in {ckpt}")
    os.makedirs(out, exist_ok=True)
    tar = os.path.join(out, "ckpt.tar")
    with tarfile.open(tar + ".part", "w") as t:
        t.add(ck, arcname=os.path.basename(ck))
        for extra in ("adapter", "train_metrics.json"):
            p = os.path.join(ckpt, extra)
            if os.path.exists(p):
                t.add(p, arcname=extra)
    os.replace(tar + ".part", tar)
    step = json.load(open(os.path.join(ck, "trainer_state.json")))["global_step"]
    meta = {"name": os.path.basename(ck), "step": step, "bytes": os.path.getsize(tar),
            "sha256": sha256_file(tar)}
    json.dump(meta, open(os.path.join(out, "ckpt.json"), "w"))
    print("PACKED", json.dumps(meta))
    return meta


def unpack(inbox, ckpt):
    man = json.load(open(os.path.join(inbox, "manifest.json")))
    parts = sorted(glob.glob(os.path.join(inbox, "part-*")))
    if len(parts) != man["parts"]:
        raise SystemExit(f"expected {man['parts']} parts, found {len(parts)}")
    joined = os.path.join(inbox, "ckpt.tar")
    h = hashlib.sha256()
    n = 0
    with open(joined, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while True:
                    b = f.read(1 << 22)
                    if not b:
                        break
                    out.write(b)
                    h.update(b)
                    n += len(b)
    if n != man["bytes"] or h.hexdigest() != man["sha256"]:
        raise SystemExit(f"CHECKSUM MISMATCH bytes={n}/{man['bytes']} sha={h.hexdigest()[:12]}")
    os.makedirs(ckpt, exist_ok=True)
    with tarfile.open(joined) as t:
        t.extractall(ckpt, filter="data")
    for p in parts + [joined]:
        os.remove(p)
    print("UNPACKED", man["bytes"], "bytes verified; newest:", newest_checkpoint(ckpt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "unpack"])
    ap.add_argument("--ckpt", default="/content/ckpt")
    ap.add_argument("--out", default="/content/ckpt_pack")
    ap.add_argument("--inbox", default="/content/ckpt_in")
    a = ap.parse_args()
    pack(a.ckpt, a.out) if a.cmd == "pack" else unpack(a.inbox, a.ckpt)


if __name__ == "__main__":
    main()
