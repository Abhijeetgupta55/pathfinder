"""Serve viewer/ over HTTP so the browser will load its ES modules.

Opening viewer/index.html straight off disk works for drag-and-drop but not
for fetching manifest.json, because file:// URLs are cross-origin. Serving a
plain static directory is enough; nothing here is dynamic.

    python scripts/serve_viewer.py            # http://localhost:8000
    python scripts/serve_viewer.py --port 9000
"""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1] / "viewer"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--bind", default="127.0.0.1")
    args = parser.parse_args(argv)

    if not (VIEWER / "index.html").is_file():
        raise SystemExit(f"no viewer at {VIEWER}")
    if not (VIEWER / "data" / "manifest.json").is_file():
        print("warning: viewer/data/manifest.json is missing; "
              "run python scripts/build_viewer_data.py first")

    handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                                directory=str(VIEWER))
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer((args.bind, args.port), handler) as httpd:
        print(f"serving {VIEWER} at http://{args.bind}:{args.port}  (ctrl-c to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
