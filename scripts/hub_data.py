#!/usr/bin/env python3
"""Move a prepared data directory to and from a PRIVATE Hugging Face dataset
repo, as one tar per manifest (tens of thousands of small PNGs upload badly
one by one).

    python scripts/hub_data.py push --dir /content/data --repo <user>/math-ocr-data-private
    python scripts/hub_data.py pull --dir /content/data --repo <user>/math-ocr-data-private

Auth: HF_TOKEN in the environment (never printed). push refuses a public repo.
"""
import argparse
import glob
import json
import os
import tarfile


def build_tars(d):
    os.makedirs(os.path.join(d, "_tars"), exist_ok=True)
    out = []
    for man in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        if os.path.getsize(man) == 0:
            continue
        name = os.path.basename(man)[:-6]
        tar = os.path.join(d, "_tars", name + ".tar")
        if not os.path.exists(tar):
            with tarfile.open(tar + ".part", "w") as t:
                t.add(man, arcname=os.path.basename(man))
                for l in open(man):
                    rel = json.loads(l)["image"]
                    t.add(os.path.join(d, rel), arcname=rel)
            os.replace(tar + ".part", tar)
        out.append((name, tar))
    return out


def extract(tars, d):
    for tar in tars:
        name = os.path.basename(tar)[:-4]
        if os.path.exists(os.path.join(d, name + ".jsonl")):
            continue
        with tarfile.open(tar) as t:
            t.extractall(d, filter="data")
        print("pulled", name, flush=True)


def push(d, repo):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="dataset").private:
        raise SystemExit(f"{repo} is public; refusing to upload")
    for name, tar in build_tars(d):
        api.upload_file(path_or_fileobj=tar, path_in_repo=f"{name}.tar", repo_id=repo,
                        repo_type="dataset")
        print("pushed", name, os.path.getsize(tar) // 2**20, "MiB", flush=True)
    if os.path.exists(os.path.join(d, "stats.json")):
        api.upload_file(path_or_fileobj=os.path.join(d, "stats.json"), path_in_repo="stats.json",
                        repo_id=repo, repo_type="dataset")


def pull(d, repo, only=None):
    from huggingface_hub import snapshot_download
    os.makedirs(d, exist_ok=True)
    pats = [f"{o}.tar" for o in only] if only else ["*.tar", "stats.json"]
    snap = snapshot_download(repo, repo_type="dataset", allow_patterns=pats)
    extract(sorted(glob.glob(os.path.join(snap, "*.tar"))), d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "pull"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="manifest names, e.g. im2latex_test")
    a = ap.parse_args()
    push(a.dir, a.repo) if a.cmd == "push" else pull(a.dir, a.repo, a.only)


if __name__ == "__main__":
    main()
