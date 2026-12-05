#!/usr/bin/env python3
"""Box-side file transfer to and from a running Colab runtime, no Hugging Face
token needed. Uses the runtime's own HTTP interface (documented by the Colab
MCP ``get_runtime`` tool): ``GET {url}/files/{path}`` with ``Range`` to download,
``PUT {url}/api/contents/{path}`` with base64 JSON to upload.

Connection details come from the environment, never from arguments, and are
never printed:

    COLAB_RUNTIME_URL    connectionInfo.url
    COLAB_PROXY_TOKEN    connectionInfo.token  (short-lived; refresh with get_runtime)

Download the newest checkpoint (after ``python colab/ckpt_pack.py pack`` ran
on the runtime):

    python scripts/colab_transfer.py download --remote content/ckpt_pack --out ckpt_local

Upload it to a new runtime, then run ``python colab/ckpt_pack.py unpack`` there:

    python scripts/colab_transfer.py upload --src ckpt_local/ckpt.tar --remote-dir content/ckpt_in

Files move in chunks (default 8 MiB) with a few parallel connections, each
chunk retried; the whole file is verified with sha256. Downloads resume from
a partial file. A checkpoint is ~0.2-0.3 GB (LoRA adapter plus Adam state), so a
transfer is tens of chunks. Moving it through ``execute_code`` as base64
would put ~1.4x its size into the model's context (millions of tokens), which is
why this uses HTTP.
"""
import argparse
import base64
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HDR = "X-Colab-Runtime-Proxy-Token"


def conn():
    url = os.environ.get("COLAB_RUNTIME_URL", "").rstrip("/")
    tok = os.environ.get("COLAB_PROXY_TOKEN", "")
    if not url or not tok:
        raise SystemExit("set COLAB_RUNTIME_URL and COLAB_PROXY_TOKEN")
    return url, tok


def _req(url, tok, method="GET", data=None, headers=None, retries=5):
    h = {HDR: tok, **(headers or {})}
    last = None
    for i in range(retries):
        try:
            r = urllib.request.Request(url, data=data, method=method, headers=h)
            with urllib.request.urlopen(r, timeout=120) as resp:
                return resp.status, resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                # the Colab proxy answers 404 for a missing or expired token, so a
                # 404 on a path that should exist is reported as a token problem too
                raise SystemExit(f"HTTP {e.code}: token expired (or wrong path)? refresh it with get_runtime")
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
        time.sleep(min(2 ** i, 10))
    raise RuntimeError(f"{method} failed after {retries} tries: {type(last).__name__}")


def sha256_file(path, buf=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def download(remote_dir, out_dir, chunk=8 << 20, workers=4):
    url, tok = conn()
    base = f"{url}/files/{remote_dir.strip('/')}"
    _, body, _ = _req(f"{base}/ckpt.json", tok)
    meta = json.loads(body)
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, "ckpt.tar")
    size = meta["bytes"]
    if os.path.exists(dest) and os.path.getsize(dest) == size and sha256_file(dest) == meta["sha256"]:
        print("already downloaded and verified", dest)
        return meta
    with open(dest, "wb") as f:
        f.truncate(size)
    spans = [(o, min(size, o + chunk) - 1) for o in range(0, size, chunk)]
    t0 = time.time()

    def get(span):
        lo, hi = span
        _, data, _ = _req(f"{base}/ckpt.tar", tok, headers={"Range": f"bytes={lo}-{hi}"})
        if len(data) != hi - lo + 1:
            raise RuntimeError(f"short chunk {lo}-{hi}: {len(data)} bytes")
        with open(dest, "r+b") as f:
            f.seek(lo)
            f.write(data)
        return len(data)

    with ThreadPoolExecutor(workers) as ex:
        done = sum(ex.map(get, spans))
    dt = time.time() - t0
    got = sha256_file(dest)
    if done != size or got != meta["sha256"]:
        raise SystemExit(f"CHECKSUM MISMATCH ({got[:12]} vs {meta['sha256'][:12]})")
    json.dump(meta, open(os.path.join(out_dir, "ckpt.json"), "w"))
    print(f"downloaded {size} bytes in {dt:.1f}s ({size / dt / 2**20:.1f} MiB/s), sha256 ok, step {meta.get('step')}")
    return meta


def _put_dir(url, tok, path):
    parts = path.strip("/").split("/")
    for i in range(1, len(parts) + 1):
        _req(f"{url}/api/contents/{'/'.join(parts[:i])}", tok, "PUT",
             json.dumps({"type": "directory"}).encode(), {"Content-Type": "application/json"})


def _put_file(url, tok, path, raw):
    body = json.dumps({"type": "file", "format": "base64",
                       "content": base64.b64encode(raw).decode()}).encode()
    _req(f"{url}/api/contents/{path}", tok, "PUT", body, {"Content-Type": "application/json"})


def upload(src, remote_dir, chunk=8 << 20, workers=4):
    url, tok = conn()
    remote_dir = remote_dir.strip("/")
    size = os.path.getsize(src)
    sha = sha256_file(src)
    n = (size + chunk - 1) // chunk
    _put_dir(url, tok, remote_dir)
    t0 = time.time()

    def put(i):
        with open(src, "rb") as f:
            f.seek(i * chunk)
            raw = f.read(chunk)
        _put_file(url, tok, f"{remote_dir}/part-{i:05d}", raw)
        return len(raw)

    with ThreadPoolExecutor(workers) as ex:
        sent = sum(ex.map(put, range(n)))
    dt = time.time() - t0
    if sent != size:
        raise SystemExit(f"sent {sent} of {size}")
    manifest = {"parts": n, "bytes": size, "sha256": sha, "chunk": chunk}
    _put_file(url, tok, f"{remote_dir}/manifest.json", json.dumps(manifest).encode())
    print(f"uploaded {size} bytes in {n} parts, {dt:.1f}s ({size / dt / 2**20:.1f} MiB/s); "
          f"now run `python colab/ckpt_pack.py unpack` on the runtime (it verifies sha256)")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--remote", default="content/ckpt_pack")
    d.add_argument("--out", required=True)
    u = sub.add_parser("upload")
    u.add_argument("--src", required=True)
    u.add_argument("--remote-dir", default="content/ckpt_in")
    for s in (d, u):
        s.add_argument("--chunk-mb", type=float, default=8)
        s.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    chunk = int(a.chunk_mb * (1 << 20))
    if a.cmd == "download":
        download(a.remote, a.out, chunk, a.workers)
    else:
        upload(a.src, a.remote_dir, chunk, a.workers)


if __name__ == "__main__":
    sys.exit(main())
