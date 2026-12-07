"""Tiny static server for runs/ with gzip, so pages are small on the wire.

python -m http.server sends everything uncompressed, which is why a 1.2 MB
three.js looked like a stuck page over a slow tunnel.  This gzips text assets
once and keeps them in memory.

    PYTHONPATH=. .venv/bin/python tools/serve.py --port 3000 --dir runs
"""

from __future__ import annotations

import argparse
import gzip
import http.server
import os
import socketserver
import threading
from pathlib import Path

COMPRESS = {".js", ".mjs", ".css", ".html", ".json", ".svg", ".csv", ".txt", ".map"}
CACHE: dict[tuple[str, float, int], bytes] = {}
LOCK = threading.Lock()


class GzipHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, directory: str | None = None, **kwargs):
        super().__init__(*args, directory=directory, **kwargs)

    def end_headers(self) -> None:
        if getattr(self, "_gzipped", False):
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        # the app sets its own cache policy per file; keep assets fresh but cacheable
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def send_head(self):
        self._gzipped = False
        path = self.translate_path(self.path)
        if (
            path.endswith("/") is False
            and Path(path).is_file()
            and Path(path).suffix in COMPRESS
            and "gzip" in self.headers.get("Accept-Encoding", "")
        ):
            stat = os.stat(path)
            key = (path, stat.st_mtime, stat.st_size)   # never serve a stale asset
            with LOCK:
                blob = CACHE.get(key)
                if blob is None:
                    blob = gzip.compress(Path(path).read_bytes(), 6)
                    CACHE.clear()
                    CACHE[key] = blob
            self.send_response(200)
            self._gzipped = True
            self.send_header("Content-Type", self.guess_type(path))
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            import io

            return io.BytesIO(blob)
        return super().send_head()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    p = argparse.ArgumentParser(description="gzip static server")
    p.add_argument("--port", type=int, default=3000)
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--dir", default="runs")
    args = p.parse_args()
    root = str(Path(args.dir).resolve())
    handler = lambda *a, **k: GzipHandler(*a, directory=root, **k)  # noqa: E731
    with Server((args.bind, args.port), handler) as httpd:
        print(f"serving {root} on http://{args.bind}:{args.port}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
