"""Audit6: cross-origin 302 не уносит Authorization в оставшихся free-скриптах.

Контраст с #180/providers: preflight_once, subagent_once, fetch_issue и notify
ходили через сырой urllib.request.urlopen, который по умолчанию переносит
заголовок Authorization на новый URL при 302 (включая чужой origin).
Теперь у каждого свой _SameOriginRedirectHandler/opener: cross-origin
редирект — fail-closed (HTTPError), same-origin продолжает работать.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for entry in (str(ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import fetch_issue  # noqa: E402
import notify  # noqa: E402
import preflight_once  # noqa: E402
import subagent_once  # noqa: E402

SECRET = "sk-" + "redirect" + "1234567890"


def _serve(handler_cls):
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _stop(test, *servers):
    for server in servers:
        test.addCleanup(server.server_close)
        test.addCleanup(server.shutdown)


class _Recorder:
    def __init__(self):
        self.requests = []

    def target_handler(self):
        records = self.requests

        class Target(BaseHTTPRequestHandler):
            def _record(self):
                records.append({
                    "path": self.path,
                    "authorization": self.headers.get("Authorization"),
                    "x_api_key": self.headers.get("x-api-key"),
                })
                body = b'{"choices":[{"message":{"content":"ok"}}],"data":[{"id":"ok"}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                self._record()

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length:
                    self.rfile.read(length)
                self._record()

            def log_message(self, *args):
                return

        return Target

    def redirect_handler(self, location_fn):
        class Redirector(BaseHTTPRequestHandler):
            def _redirect(self):
                self.send_response(302)
                self.send_header("Location", location_fn())
                self.end_headers()

            def do_GET(self):  # noqa: N802
                self._redirect()

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length:
                    self.rfile.read(length)
                self._redirect()

            def log_message(self, *args):
                return

        return Redirector


class RedirectAuthTestBase(unittest.TestCase):
    def _redirect_to(self, target, scheme="http"):
        return f"{scheme}://127.0.0.1:{target.server_port}"


class FetchIssueRedirectTest(RedirectAuthTestBase):
    def test_cross_origin_redirect_does_not_leak_bearer(self) -> None:
        rec = _Recorder()
        target = _serve(rec.target_handler())
        _stop(self, target)
        redirector = _serve(rec.redirect_handler(lambda: self._redirect_to(target) + "/x"))
        _stop(self, redirector)
        api = f"http://127.0.0.1:{redirector.server_port}"
        req = fetch_issue.urllib.request.Request(
            api + "/repos/o/r/issues/1",
            headers={"Authorization": f"Bearer {SECRET}"},
        )
        with self.assertRaises(fetch_issue.urllib.error.HTTPError) as ctx:
            with fetch_issue._open(req, timeout=10) as resp:
                resp.read()
        self.assertEqual(ctx.exception.code, 302)
        self.assertEqual(rec.requests, [], "cross-origin редирект не должен дойти до чужого хоста")
        self.assertNotIn(SECRET, str(ctx.exception))


class NotifyRedirectTest(RedirectAuthTestBase):
    def test_api_cross_origin_redirect_does_not_leak_token(self) -> None:
        rec = _Recorder()
        target = _serve(rec.target_handler())
        _stop(self, target)
        redirector = _serve(rec.redirect_handler(lambda: self._redirect_to(target) + "/x"))
        _stop(self, redirector)
        original = notify.urllib.request.Request

        def rewrite(url, *args, **kwargs):
            if isinstance(url, str) and url.startswith("https://api.github.com"):
                url = f"http://127.0.0.1:{redirector.server_port}" + url[len("https://api.github.com"):]
            return original(url, *args, **kwargs)

        with mock.patch.object(notify.urllib.request, "Request", side_effect=rewrite), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertIsNone(notify.api("GET", "/repos/o/x", SECRET))
        self.assertEqual(rec.requests, [])
        self.assertNotIn(SECRET, err.getvalue())

    def test_integrations_dispatch_cross_origin_redirect_does_not_leak_token(self) -> None:
        rec = _Recorder()
        target = _serve(rec.target_handler())
        _stop(self, target)
        redirector = _serve(rec.redirect_handler(lambda: self._redirect_to(target) + "/x"))
        _stop(self, redirector)
        original = notify.urllib.request.Request

        def rewrite(url, *args, **kwargs):
            if isinstance(url, str) and url.startswith("https://api.github.com"):
                url = f"http://127.0.0.1:{redirector.server_port}" + url[len("https://api.github.com"):]
            return original(url, *args, **kwargs)

        with mock.patch.object(notify.urllib.request, "Request", side_effect=rewrite), \
                mock.patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertFalse(
                notify.integrations_dispatch(
                    "o/fah-connection", SECRET, {"event_type": "harness-event"}
                )
            )
        self.assertEqual(rec.requests, [])
        self.assertNotIn(SECRET, err.getvalue())

    def test_same_origin_redirect_keeps_bearer(self) -> None:
        rec = _Recorder()

        class SameOrigin(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path == "/repos/o/x":
                    self.send_response(302)
                    self.send_header("Location", "/repos/o/x2")
                    self.end_headers()
                    return
                self.send_response(200)
                body = b'{"ok": true}'
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                rec.requests.append({"path": self.path, "authorization": self.headers.get("Authorization")})
                self.wfile.write(body)

            def log_message(self, *args):
                return

        server = _serve(SameOrigin)
        _stop(self, server)
        original = notify.urllib.request.Request

        def rewrite(url, *args, **kwargs):
            if isinstance(url, str) and url.startswith("https://api.github.com"):
                url = f"http://127.0.0.1:{server.server_port}" + url[len("https://api.github.com"):]
            return original(url, *args, **kwargs)

        with mock.patch.object(notify.urllib.request, "Request", side_effect=rewrite):
            data = notify.api("GET", "/repos/o/x", SECRET)
        self.assertEqual(data, {"ok": True})
        self.assertEqual(rec.requests[0]["path"], "/repos/o/x2")
        self.assertEqual(rec.requests[0]["authorization"], f"Bearer {SECRET}")


class OnceScriptsRedirectTest(RedirectAuthTestBase):
    def _run_once(self, module, stdin_payload: str, base_url: str, env_extra=None):
        env = {"HERMES_BASE_URL": base_url, "FREELLMAPI_KEY": SECRET, "NVIDIA_API_KEY": ""}
        env.update(env_extra or {})
        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(sys, "stdin", io.StringIO(stdin_payload)), \
                mock.patch.object(sys, "stdout", out):
            code = module.main()
        return code, out.getvalue()

    def test_preflight_cross_origin_redirect_does_not_leak_key(self) -> None:
        rec = _Recorder()
        target = _serve(rec.target_handler())
        _stop(self, target)
        redirector = _serve(rec.redirect_handler(lambda: self._redirect_to(target) + "/v1/chat/completions"))
        _stop(self, redirector)
        code, stdout = self._run_once(
            preflight_once, json.dumps({"model": "m"}),
            f"http://127.0.0.1:{redirector.server_port}/v1",
        )
        self.assertEqual(code, 1)
        self.assertEqual(rec.requests, [])
        self.assertNotIn(SECRET, stdout)
        self.assertFalse(json.loads(stdout)["ok"])

    def test_subagent_cross_origin_redirect_does_not_leak_key(self) -> None:
        rec = _Recorder()
        target = _serve(rec.target_handler())
        _stop(self, target)
        redirector = _serve(rec.redirect_handler(lambda: self._redirect_to(target) + "/v1/chat/completions"))
        _stop(self, redirector)
        code, stdout = self._run_once(
            subagent_once, json.dumps({"model": "m", "messages": []}),
            f"http://127.0.0.1:{redirector.server_port}/v1",
        )
        self.assertEqual(code, 1)
        self.assertEqual(rec.requests, [])
        self.assertNotIn(SECRET, stdout)
        self.assertFalse(json.loads(stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
