#!/usr/bin/env python3
"""Runtime-side helper: pack the newest checkpoint for download, or unpack an
uploaded one so ``train.py`` resumes from it. Uses only the standard library.

    python colab/ckpt_pack.py pack   [--ckpt /content/ckpt] [--out /content/ckpt_pack]
    python colab/ckpt_pack.py unpack [--inbox /content/ckpt_in] [--ckpt /content/ckpt]
    python colab/ckpt_pack.py watch  [--ckpt /content/ckpt] [--out /content/ckpt_pack] [--poll 5]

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
import time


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
    meta_path = os.path.join(out, "ckpt.json")
    meta_tmp = meta_path + ".part"
    with open(meta_tmp, "w") as f:
        json.dump(meta, f)
    os.replace(meta_tmp, meta_path)
    print("PACKED", json.dumps(meta), flush=True)
    return meta


def pack_if_needed(ckpt, out):
    """Pack the newest complete checkpoint if it is newer than <out>/ckpt.json."""
    ck = newest_checkpoint(ckpt)
    req_path = os.path.join(out, "pack_request.json")
    if not ck:
        return None
    with open(os.path.join(ck, "trainer_state.json")) as f:
        step = json.load(f)["global_step"]
    meta_path = os.path.join(out, "ckpt.json")
    tar_path = os.path.join(out, "ckpt.tar")
    packed_step = None
    if os.path.isfile(meta_path) and os.path.isfile(tar_path):
        try:
            with open(meta_path) as f:
                packed_step = json.load(f).get("step")
        except (OSError, json.JSONDecodeError):
            packed_step = None
    if packed_step is not None and packed_step >= step:
        if os.path.exists(req_path):
            try:
                os.remove(req_path)
            except OSError:
                pass
        return None
    meta = pack(ckpt, out)
    if os.path.exists(req_path):
        try:
            os.remove(req_path)
        except OSError:
            pass
    return meta


def _training_done(ckpt):
    st_path = os.path.join(ckpt, "status.json")
    if not os.path.isfile(st_path):
        return False
    try:
        with open(st_path) as f:
            st = json.load(f)
        return st.get("phase") == "done" or st.get("finished") is True
    except (OSError, json.JSONDecodeError):
        return False


def watch(ckpt, out, poll=5.0, sleep_fn=time.sleep):
    """Continuously pack newer checkpoints until training reports done."""
    try:
        while True:
            pack_if_needed(ckpt, out)
            if _training_done(ckpt):
                pack_if_needed(ckpt, out)
                print("WATCH_PACK_DONE", flush=True)
                return
            sleep_fn(poll)
    except KeyboardInterrupt:
        print("WATCH_PACK_STOPPED", flush=True)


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
    ap.add_argument("cmd", choices=["pack", "unpack", "watch"])
    ap.add_argument("--ckpt", default="/content/ckpt")
    ap.add_argument("--out", default="/content/ckpt_pack")
    ap.add_argument("--inbox", default="/content/ckpt_in")
    ap.add_argument("--poll", type=float, default=5.0)
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.ckpt, a.out)
    elif a.cmd == "unpack":
        unpack(a.inbox, a.ckpt)
    else:
        watch(a.ckpt, a.out, poll=a.poll)


if __name__ == "__main__":
    main()
