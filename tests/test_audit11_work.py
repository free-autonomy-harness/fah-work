#!/usr/bin/env python3
"""work audit11: redirect auth / JSON bounds / symlink-safe writes in free files.

- ``scripts/test_user_browser.py``: провайдер NVIDIA (Authorization: Bearer)
  шёл через голый ``urllib.request.urlopen`` — 302 на чужой хост уносил ключ;
  глубокий JSON / int >4300 цифр из ответа давали сырой ``ValueError`` /
  ``RecursionError`` вместо ``BrowserUserError`` (non_stream/model).
- ``scripts/test_user_requests.py``: ``parse_request_marker`` падал
  ``RecursionError`` на глубоком JSON в маркере; ``write_request_ledger`` /
  ``write_duplicate_results`` писали предсказуемый ``<name>.tmp`` через
  ``open()`` — симлинк ``*.tmp`` → жертва перезаписана.
- ``scripts/test_user_memory.py``: ``write_memory_artifact`` — тот же
  предсказуемый ``.json.tmp`` → симлинк перезаписывал victim.
- ``.github/workflows/review-fix.yml``: шаг «Resolve live PR head» с
  Bearer GH_TOKEN шёл через ``urlopen`` без same-origin guard и без капа
  тела ответа.
- ``.github/workflows/lessons-extract.yml``: ``curl -H "Authorization:
  Bearer ..."`` в argv (виден в /proc/<cmdline>).
"""
from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import textwrap
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import test_user_browser as tub  # noqa: E402
import test_user_memory as tum  # noqa: E402
import test_user_requests as tur  # noqa: E402

SECRET = "sk-" + "audit11" + "1234567890"


class _Server:
    def __init__(self, handler):
        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class _Resp:
    def __init__(self, payload: bytes):
        self.payload = payload

    def read(self, n: int = -1) -> bytes:
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class BrowserRedirectAndBoundsTest(unittest.TestCase):
    def test_cross_origin_redirect_does_not_leak_bearer(self) -> None:
        seen: list[str] = []

        class Target(http.server.BaseHTTPRequestHandler):
            def _record(self):
                seen.append(self.headers.get("Authorization") or "")
                body = b'{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}]}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                self.rfile.read(n)
                self._record()

            def do_GET(self):
                self._record()

            def log_message(self, *a):
                pass

        target = _Server(Target)
        self.addCleanup(target.close)

        class Redirector(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                self.rfile.read(n)
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{target.port}/x")
                self.end_headers()

            def log_message(self, *a):
                pass

        redirector = _Server(Redirector)
        self.addCleanup(redirector.close)
        model = tub.NvidiaDecisionModel(SECRET, model="m", stream=False)
        url = f"http://127.0.0.1:{redirector.port}/v1/chat/completions"
        with mock.patch.object(tub, "NVIDIA_URL", url):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model.finalize("hi")
        self.assertEqual(ctx.exception.error_class, "transport")
        self.assertEqual(seen, [])

    def test_same_origin_redirect_keeps_bearer(self) -> None:
        seen: list[str] = []

        class Same(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                self.rfile.read(n)
                if self.path == "/v1/chat/completions":
                    self.send_response(302)
                    self.send_header("Location", "/v1/final")
                    self.end_headers()
                    return
                self.do_GET()

            def do_GET(self):
                seen.append(self.headers.get("Authorization") or "")
                body = b'{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}]}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = _Server(Same)
        self.addCleanup(srv.close)
        port = srv.port
        model = tub.NvidiaDecisionModel(SECRET, model="m", stream=False)
        with mock.patch.object(tub, "NVIDIA_URL", f"http://127.0.0.1:{port}/v1/chat/completions"):
            self.assertEqual(model.finalize("hi"), "ok")
        self.assertEqual(seen, [f"Bearer {SECRET}"])

    def test_huge_int_and_deep_json_are_browser_errors(self) -> None:
        model = tub.NvidiaDecisionModel(SECRET, model="m", stream=False)
        huge = b'{"choices": [{"finish_reason":"stop","message":{"content":"x"}}], "n": ' + b"9" * 5000 + b"}"
        with mock.patch.object(tub.urllib.request, "urlopen", return_value=_Resp(huge)):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model.finalize("hi")
        self.assertIn(ctx.exception.error_class, ("non_stream", "model"))

        deep = b'{"choices":' + b"[" * 5000 + b"]" * 5000 + b"}"
        with mock.patch.object(tub.urllib.request, "urlopen", return_value=_Resp(deep)):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model.finalize("hi")
        self.assertIn(ctx.exception.error_class, ("non_stream", "model"))

    def test_stream_huge_int_chunk_is_non_stream(self) -> None:
        model = tub.NvidiaDecisionModel(SECRET, model="m", stream=True)

        class Stream:
            def __iter__(self):
                return iter([b"data: {\"n\": " + b"9" * 5000 + b"}\n\n"])

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        with mock.patch.object(tub.urllib.request, "urlopen", return_value=Stream()):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model.finalize("hi")
        self.assertEqual(ctx.exception.error_class, "non_stream")

    def test_http_error_without_close_does_not_mask_transport_error(self) -> None:
        # Python 3.x HTTPError is file-like and has close(), but the handler
        # must tolerate alternative/mocked HTTPError without a callable close().
        class NoCloseHTTPError(tub.urllib.error.HTTPError):
            @property
            def close(self):  # pragma: no cover - имитация отсутствующего close
                raise AttributeError("no close")

        err = NoCloseHTTPError(tub.NVIDIA_URL, 502, "Bad Gateway", {}, None)
        model = tub.NvidiaDecisionModel(SECRET, model="m", stream=False)
        with mock.patch.object(tub, "_sleep"), mock.patch.object(
            tub.urllib.request, "urlopen", side_effect=err
        ):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model.finalize("hi")
        self.assertEqual(ctx.exception.error_class, "transport")
        self.assertIn("HTTP 502", str(ctx.exception))

    def test_http_error_close_is_called(self) -> None:
        import io

        err = tub.urllib.error.HTTPError(
            tub.NVIDIA_URL, 500, "Internal Server Error", {}, io.BytesIO(b"body")
        )
        model = tub.NvidiaDecisionModel(SECRET, model="m", stream=False)
        with mock.patch.object(tub, "_sleep"), mock.patch.object(err, "close") as close_mock:
            with mock.patch.object(tub.urllib.request, "urlopen", side_effect=err):
                with self.assertRaises(tub.BrowserUserError) as ctx:
                    model.finalize("hi")
        self.assertEqual(ctx.exception.error_class, "transport")
        self.assertTrue(close_mock.called)


class RequestMarkerAndWritesTest(unittest.TestCase):
    def test_deep_json_marker_returns_none_without_recursion_error(self) -> None:
        body = tur.REQUEST_MARKER + " {\"k\": " + "[" * 100000 + "]" * 100000 + "} -->"
        self.assertIsNone(tur.parse_request_marker(body))

    def test_memory_and_ledger_writes_do_not_follow_tmp_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            victim = root / "victim.txt"
            victim.write_text("ORIGINAL", encoding="utf-8")

            (out / "test-user-memory.json.tmp").symlink_to(victim)
            tum.write_memory_artifact(
                out / "test-user-memory.json",
                repo="o/r", parent_issue=1, alias="a", repo_exists=True,
                context=None,
            )
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIGINAL")
            self.assertIn('"version"', (out / "test-user-memory.json").read_text(encoding="utf-8"))

            (out / "ledger.json.tmp").symlink_to(victim)
            view = tur.LedgerView(repo="o/r", unresolved=[], comparable=[])
            tur.write_request_ledger(out / "ledger.json", view)
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIGINAL")
            self.assertEqual(
                json.loads((out / "ledger.json").read_text(encoding="utf-8"))["repo"],
                "o/r",
            )

            (out / "dedup.json.tmp").symlink_to(victim)
            tur.write_duplicate_results(
                out / "dedup.json", [], repo="o/r", dry_run=True, reconciled=True,
            )
            self.assertEqual(victim.read_text(encoding="utf-8"), "ORIGINAL")
            self.assertEqual(
                json.loads((out / "dedup.json").read_text(encoding="utf-8"))["repo"],
                "o/r",
            )


class WorkflowHardeningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.review = yaml.safe_load(
            (ROOT / ".github" / "workflows" / "review-fix.yml").read_text(encoding="utf-8")
        )
        cls.lessons = yaml.safe_load(
            (ROOT / ".github" / "workflows" / "lessons-extract.yml").read_text(encoding="utf-8")
        )

    def test_review_fix_live_pr_step_has_same_origin_guard_and_cap(self) -> None:
        steps = self.review["jobs"]["review-fix"]["steps"]
        step = next(s for s in steps if s.get("name") == "Resolve live PR head (read-only)")
        run = step["run"]
        self.assertIn("_SameOriginRedirectHandler", run)
        self.assertIn("MAX_RESPONSE_BYTES = 4 * 1024 * 1024", run)
        self.assertIn("response.read(MAX_RESPONSE_BYTES + 1)", run)
        self.assertNotIn("json.load(response)", run)

    def test_review_fix_step_guard_is_executable_python(self) -> None:
        # Синтаксис и поведение guard'а: выполняем определения шага в
        # отдельном процессе и проверяем, что global opener несёт
        # same-origin handler (cross-origin 302 → None, same-origin → Request).
        steps = self.review["jobs"]["review-fix"]["steps"]
        step = next(s for s in steps if s.get("name") == "Resolve live PR head (read-only)")
        run = step["run"]
        script = run.split("python3 - <<'PY'", 1)[1].split("\nPY", 1)[0]
        prefix = textwrap.dedent(script).split('repo = os.environ["REPO"]', 1)[0]
        probe = prefix + textwrap.dedent("""
            import urllib.request as _ur
            import urllib.error as _ue
            _opener = _ur._opener
            assert _opener is not None, "global opener not installed"
            assert any(isinstance(h, _SameOriginRedirectHandler) for h in _opener.handlers), "guard missing"
            _req = _ur.Request("https://api.github.com/repos/o/r/pulls/1")
            _h = _SameOriginRedirectHandler()
            assert _h.redirect_request(_req, None, 302, "F", {}, "https://evil.example/x") is None
            assert _h.redirect_request(_req, None, 302, "F", {}, "https://api.github.com/x") is not None
            print("GUARD_OK")
        """)
        proc = subprocess.run(
            [sys.executable, "-c", probe], text=True, capture_output=True, timeout=30
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("GUARD_OK", proc.stdout)

    def test_lessons_extract_dispatch_token_not_in_curl_argv(self) -> None:
        steps = self.lessons["jobs"]["extract"]["steps"]
        step = next(s for s in steps if s.get("name") == "Dispatch fah-shell / memory-publish")
        run = step["run"]
        self.assertNotIn('-H "Authorization: Bearer ${GH_TOKEN}"', run)
        self.assertIn("curl -fsS -K -", run)
        self.assertIn('printf \'header = "Authorization: Bearer %s"\\n\' "${GH_TOKEN}"', run)


if __name__ == "__main__":
    unittest.main()
