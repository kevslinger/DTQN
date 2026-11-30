"""Loopback-only viewer server; serves known assets and reads selected episodes."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Type
from urllib.parse import parse_qs, urlsplit

from utils.episode_library import EpisodeLibrary
from utils.episode_viewer import VIEWER_ROOT


def viewer_handler(library: EpisodeLibrary) -> Type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def reply(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def json_reply(self, status: int, data: Any) -> None:
            self.reply(
                status,
                json.dumps(data, allow_nan=False).encode(),
                "application/json; charset=utf-8",
            )

        def do_GET(self) -> None:
            address = self.server.server_address
            assert isinstance(address, tuple)
            port = address[1]
            if self.headers.get("Host") not in {
                f"127.0.0.1:{port}",
                f"localhost:{port}",
            }:
                self.json_reply(403, {"error": "Use the local viewer address"})
                return
            request = urlsplit(self.path)
            try:
                if request.path == "/api/catalog":
                    self.json_reply(200, library.catalog())
                elif request.path == "/api/outcomes":
                    query = parse_qs(request.query)
                    outcomes = library.outcomes(query["recording"][0])
                    self.json_reply(200, {"episodes": outcomes})
                elif request.path == "/api/episode":
                    query = parse_qs(request.query)
                    data = library.episode(
                        query["recording"][0], int(query["episode"][0])
                    )
                    self.json_reply(200, data)
                else:
                    asset = {
                        "/": ("index.html", "text/html"),
                        "/index.html": ("index.html", "text/html"),
                        "/viewer.js": ("viewer.js", "text/javascript"),
                        "/viewer.css": ("viewer.css", "text/css"),
                    }.get(request.path)
                    if asset is None:
                        self.json_reply(404, {"error": "Not found"})
                    else:
                        self.reply(
                            200,
                            (VIEWER_ROOT / asset[0]).read_bytes(),
                            asset[1] + "; charset=utf-8",
                        )
            except KeyError as error:
                self.json_reply(400, {"error": f"Missing or unknown {error}"})
            except (OSError, ValueError, EOFError) as error:
                self.json_reply(400, {"error": str(error)})

    return Handler


def create_viewer_server(root: Path, port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(
        ("127.0.0.1", port), viewer_handler(EpisodeLibrary(root))
    )
