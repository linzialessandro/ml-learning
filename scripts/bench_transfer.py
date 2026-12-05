#!/usr/bin/env python3
"""Time colab_transfer.py on a fake file against the local mock runtime.
Localhost only: it measures the chunking, base64 and hashing overhead on this
CPU, not the network to Colab. The fake file is deleted afterwards.

    python scripts/bench_transfer.py --mb 70 --chunk-mb 4 8 16 --workers 4
"""
import argparse
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "colab"))
import ckpt_pack  # noqa: E402
import colab_transfer as ct  # noqa: E402
from mock_colab_server import make_server  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=70)
    ap.add_argument("--chunk-mb", type=float, nargs="+", default=[4, 8, 16])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="xfer-bench-")
    try:
        remote = os.path.join(tmp, "runtime")
        os.makedirs(os.path.join(remote, "ckpt", "checkpoint-100"))
        # incompressible, like optimizer state
        with open(os.path.join(remote, "ckpt", "checkpoint-100", "optimizer.pt"), "wb") as f:
            for _ in range(a.mb):
                f.write(os.urandom(1 << 20))
        import json
        json.dump({"global_step": 100}, open(os.path.join(remote, "ckpt", "checkpoint-100", "trainer_state.json"), "w"))
        t = time.time()
        meta = ckpt_pack.pack(os.path.join(remote, "ckpt"), os.path.join(remote, "ckpt_pack"))
        print(f"pack+sha256: {time.time() - t:.2f}s for {meta['bytes'] / 2**20:.1f} MiB")
        srv, url = make_server(remote, "bench-token")
        os.environ["COLAB_RUNTIME_URL"], os.environ["COLAB_PROXY_TOKEN"] = url, "bench-token"
        for c in a.chunk_mb:
            chunk = int(c * (1 << 20))
            out = os.path.join(tmp, f"dl-{c}")
            t = time.time()
            ct.download("ckpt_pack", out, chunk, a.workers)
            dl = time.time() - t
            t = time.time()
            ct.upload(os.path.join(out, "ckpt.tar"), f"ckpt_in_{c}", chunk, a.workers)
            ul = time.time() - t
            t = time.time()
            ckpt_pack.unpack(os.path.join(remote, f"ckpt_in_{c}"), os.path.join(tmp, f"re-{c}"))
            un = time.time() - t
            print(f"chunk {c} MiB x{a.workers}: download {dl:.2f}s, upload {ul:.2f}s, unpack+verify {un:.2f}s")
        srv.shutdown()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print("fake files deleted:", not os.path.exists(tmp))


if __name__ == "__main__":
    main()
