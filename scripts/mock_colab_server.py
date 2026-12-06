#!/usr/bin/env python3
"""A local stand-in for the Colab runtime's HTTP file interface (GET /files with
Range, PUT /api/contents), for testing colab_transfer.py without a runtime.
It enforces the proxy-token header. Not a security boundary; localhost only."""
import json
import os
import base64
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_server(root, token, port=0, on_put=None):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _ok(self):
            if self.headers.get("X-Colab-Runtime-Proxy-Token") != token:
                self.send_response(404)  # like the real proxy
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
            return True

        def do_GET(self):
            if not self._ok():
                return
            if self.path.startswith("/api/contents"):
                rel = self.path[len("/api/contents"):].split("?", 1)[0].strip("/")
                path = os.path.join(root, rel) if rel else root
                if os.path.isdir(path):
                    entries = []
                    for name in sorted(os.listdir(path)):
                        full = os.path.join(path, name)
                        entries.append({
                            "name": name,
                            "path": f"{rel}/{name}".strip("/"),
                            "type": "directory" if os.path.isdir(full) else "file",
                        })
                    out = json.dumps({"type": "directory", "path": rel, "content": entries}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if os.path.isfile(path):
                    out = json.dumps({"type": "file", "path": rel, "name": os.path.basename(path)}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if "/files/" not in self.path:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            path = os.path.join(root, self.path.split("/files/", 1)[1])
            if not os.path.isfile(path):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            size = os.path.getsize(path)
            lo, hi = 0, size - 1
            rng = self.headers.get("Range")
            if rng:
                a, b = rng.split("=")[1].split("-")
                lo, hi = int(a), min(int(b), size - 1)
            with open(path, "rb") as f:
                f.seek(lo)
                data = f.read(hi - lo + 1)
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_PUT(self):
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n)
            if not self._ok():
                return
            rel = self.path.split("/api/contents/", 1)[1].strip("/")
            path = os.path.join(root, rel)
            j = json.loads(body)
            if j["type"] == "directory":
                os.makedirs(path, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                raw = base64.b64decode(j["content"]) if j["format"] == "base64" else j["content"].encode()
                with open(path, "wb") as f:
                    f.write(raw)
                if on_put is not None:
                    on_put(rel, path)
            out = b"{}"
            self.send_response(201)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
