#!/usr/bin/env python3
"""work audit7: test_user_task.fetch_issue — redirect auth и bounded read.

- Cross-origin 302 не должен уносить GH_TOKEN Bearer на чужой хост
  (urllib.request.urlopen по умолчанию переносит Authorization).
- Same-origin 302 (относительный Location) продолжает работать с Bearer.
- Гигантское тело ответа не читается целиком: ValueError (fail-soft в main).
"""
from __future__ import annotations

import http.server
import json
import sys
import threading
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import test_user_task as tut  # noqa: E402

SECRET = "ghs_SECRET_APP_TOKEN_audit7_123456"
ISSUE = {"title": "T", "body": "B"}


class _Server:
    """Одноразовый localhost HTTP-сервер с заданным обработчиком."""

    def __init__(self, handler):
        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _send_json(handler, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


class RedirectAuthTest(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_base = tut.API_BASE
        self.servers: list[_Server] = []
        self.addCleanup(self._restore)

    def _restore(self) -> None:
        tut.API_BASE = self._orig_base
        for srv in self.servers:
            srv.close()

    def _serve(self, handler) -> int:
        srv = _Server(handler)
        self.servers.append(srv)
        return srv.port

    def test_cross_origin_redirect_does_not_leak_bearer(self) -> None:
        leaked: list[str] = []

        class Target(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                leaked.append(self.headers.get("Authorization", ""))
                _send_json(self, ISSUE)

            def log_message(self, *args):
                pass

        target_port = self._serve(Target)

        class Redirector(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(302)
                self.send_header(
                    "Location", f"http://127.0.0.1:{target_port}/repos/o/core/issues/13"
                )
                self.end_headers()

            def log_message(self, *args):
                pass

        tut.API_BASE = f"http://127.0.0.1:{self._serve(Redirector)}"
        with self.assertRaises(tut.urllib.error.HTTPError):
            tut.fetch_issue("o/core", 13, SECRET)
        self.assertEqual(leaked, [])

    def test_same_origin_redirect_keeps_auth(self) -> None:
        seen: list[str] = []

        class SameOrigin(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/repos/o/core/issues/13":
                    self.send_response(302)
                    self.send_header("Location", "/repos/o/core/issues/13/real")
                    self.end_headers()
                    return
                seen.append(self.headers.get("Authorization", ""))
                _send_json(self, ISSUE)

            def log_message(self, *args):
                pass

        port = self._serve(SameOrigin)
        tut.API_BASE = f"http://127.0.0.1:{port}"
        data = tut.fetch_issue("o/core", 13, SECRET)
        self.assertEqual(data["title"], "T")
        self.assertEqual(seen, [f"Bearer {SECRET}"])

    def test_oversized_response_is_rejected(self) -> None:
        class HugeWithLength(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(tut.MAX_HTTP_BODY_BYTES + 1))
                self.end_headers()

            def log_message(self, *args):
                pass

        tut.API_BASE = f"http://127.0.0.1:{self._serve(HugeWithLength)}"
        with self.assertRaises(ValueError):
            tut.fetch_issue("o/core", 13, SECRET)

        chunk = b"x" * 65536

        class HugeStream(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                try:
                    for _ in range((tut.MAX_HTTP_BODY_BYTES // len(chunk)) + 4):
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        tut.API_BASE = f"http://127.0.0.1:{self._serve(HugeStream)}"
        with self.assertRaises(ValueError):
            tut.fetch_issue("o/core", 13, SECRET)

    def test_cli_fail_soft_on_oversized_or_redirect_error(self) -> None:
        import contextlib
        import io
        import os
        import tempfile
        from unittest import mock

        class HugeStream(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                chunk = b"x" * 65536
                try:
                    for _ in range((tut.MAX_HTTP_BODY_BYTES // len(chunk)) + 4):
                        self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        tut.API_BASE = f"http://127.0.0.1:{self._serve(HugeStream)}"
        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"GH_TOKEN": SECRET}), contextlib.redirect_stderr(stderr):
                rc = tut.main(["--repo", "o/core", "--issue", "13", "--out-dir", tmp])
            self.assertEqual(rc, 0)
            self.assertFalse((Path(tmp) / "task.txt").exists())
            self.assertNotIn(SECRET, stderr.getvalue())
            self.assertIn("fail-soft", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
