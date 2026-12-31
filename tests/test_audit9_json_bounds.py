"""work-audit9: bounded JSON parsing + progress redirect/bounds.

Untrusted JSON (artifact result files, chain/config/spec files, GitHub
response bodies, progress comments) must not crash with RecursionError /
OverflowError / non-finite floats; progress.api must not forward Bearer to a
cross-origin 302 and must cap response reads.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for entry in (str(ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import extract_lesson  # noqa: E402
import harness2  # noqa: E402
import key_slots  # noqa: E402
import model_chains  # noqa: E402
import progress  # noqa: E402
import provider_smoke  # noqa: E402
import publish_smoke  # noqa: E402
import review_fix_run  # noqa: E402
import review_fix_spec  # noqa: E402
import select_lesson_run  # noqa: E402
import smoke_model  # noqa: E402
import task_spec  # noqa: E402
from scripts.json_bounds import JSON_MAX_DEPTH, loads_bounded  # noqa: E402

SECRET = "sk-" + "audit9" + "1234567890"
DEEP = "[" * 100_000 + "]" * 100_000


class LoadsBoundedTest(unittest.TestCase):
    def test_valid_json_and_string_braces(self) -> None:
        self.assertEqual(loads_bounded('{"a": "[{"}'), {"a": "[{"})
        self.assertEqual(loads_bounded("[" * JSON_MAX_DEPTH + "]" * JSON_MAX_DEPTH)[0:0], [])

    def test_rejects_over_depth_non_finite_and_huge_int(self) -> None:
        over = "[" * (JSON_MAX_DEPTH + 1) + "]" * (JSON_MAX_DEPTH + 1)
        for text in (over, DEEP, '{"x": 1e400}', '{"x": Infinity}', '{"x": NaN}', '{"x": 1' + "0" * 5000 + "}"):
            with self.subTest(text=text[:16]):
                with self.assertRaises(ValueError):
                    loads_bounded(text)

    def test_size_limit(self) -> None:
        with self.assertRaises(ValueError):
            loads_bounded(" " * 20, max_chars=10)


class ProgressTest(unittest.TestCase):
    def test_cross_origin_redirect_does_not_leak_bearer(self) -> None:
        seen: list[str | None] = []

        class Target(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                seen.append(self.headers.get("Authorization"))
                body = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                return

        class Redirector(BaseHTTPRequestHandler):
            target_url = ""

            def do_GET(self):  # noqa: N802
                self.send_response(302)
                self.send_header("Location", self.target_url)
                self.end_headers()

            def log_message(self, *args):
                return

        target = HTTPServer(("127.0.0.1", 0), Target)
        threading.Thread(target=target.serve_forever, daemon=True).start()
        self.addCleanup(target.server_close)
        self.addCleanup(target.shutdown)
        Redirector.target_url = f"http://127.0.0.1:{target.server_port}/steal"
        redirector = HTTPServer(("127.0.0.1", 0), Redirector)
        threading.Thread(target=redirector.serve_forever, daemon=True).start()
        self.addCleanup(redirector.server_close)
        self.addCleanup(redirector.shutdown)
        with mock.patch.object(progress, "API", f"http://127.0.0.1:{redirector.server_port}"):
            with self.assertRaises(progress.urllib.error.HTTPError) as ctx:
                progress.api("GET", "/x", SECRET)
        try:
            self.assertEqual(ctx.exception.code, 302)
            self.assertEqual(seen, [])
            self.assertNotIn(SECRET, str(ctx.exception))
        finally:
            ctx.exception.close()

    def test_api_invalid_utf8_body_is_value_error_not_unicode_decode_error(self) -> None:
        class Resp:
            def __init__(self, data: bytes):
                self.data = data

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, n=-1):
                return self.data[:n]

        cases = [
            (b'{"ok": "\xff"}', {"ok": "\ufffd"}),
            (b'{"ok": "\xd0\xb0"}', {"ok": "а"}),
        ]
        for data, expected in cases:
            with self.subTest(data=data):
                with mock.patch.object(progress, "_open", return_value=Resp(data)):
                    self.assertEqual(progress.api("GET", "/x", "tok"), expected)
        with mock.patch.object(
            progress, "_open", return_value=Resp(b"\xff\xfe\x00broken")
        ):
            with self.assertRaises(ValueError) as ctx:
                progress.api("GET", "/x", "tok")
            self.assertNotIsInstance(ctx.exception, UnicodeDecodeError)

    def test_api_reads_bounded_body(self) -> None:
        limits: list[int] = []

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, n=-1):
                limits.append(n)
                return b'{"ok": 1}'

        with mock.patch.object(progress, "_open", return_value=Resp()):
            self.assertEqual(progress.api("GET", "/x", "tok"), {"ok": 1})
        self.assertEqual(limits, [progress.MAX_HTTP_BODY_BYTES + 1])

    def test_api_oversized_or_deep_body_raises_value_error(self) -> None:
        class Resp:
            def __init__(self, data: bytes):
                self.data = data

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, n=-1):
                return self.data[:n]

        for data in (DEEP.encode(), b"{" + b" " * progress.MAX_HTTP_BODY_BYTES + b"}"):
            with self.subTest(size=len(data)):
                with mock.patch.object(progress, "_open", return_value=Resp(data)):
                    with self.assertRaises(ValueError):
                        progress.api("GET", "/x", "tok")

    def test_render_handles_deep_previous_run_chain(self) -> None:
        node: dict = {"agent": {"state": "failed", "detail": "kept-detail"}}
        for _ in range(3000):
            node = {"previous_run": node}
        text = progress.render(node)
        self.assertIn(progress.MARKER, text)
        block = text.split(progress.MARKER, 1)[1]
        self.assertIn("```json", block)
        # Глубина previous_run ограничена MAX_PREVIOUS_RUN_DEPTH (без RecursionError).
        self.assertNotIn("kept-detail", text)
        shallow = {"previous_run": {"previous_run": {"agent": {"state": "failed", "detail": "kept-detail"}}}}
        self.assertIn("kept-detail", progress.render(shallow))


class ProviderSmokeDeepJsonTest(unittest.TestCase):
    def test_extract_model_ids_deep_is_parse_error_not_crash(self) -> None:
        self.assertEqual(
            provider_smoke.extract_model_ids(DEEP.encode()), ([], True)
        )

    def test_check_provider_deep_200_is_ok_with_parse_error(self) -> None:
        class Fake:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, n=-1):
                return DEEP.encode()

        with mock.patch.object(provider_smoke, "http_open", return_value=Fake()):
            result = provider_smoke.check_provider(
                provider_smoke.PROVIDERS["groq"],
                env={"GROQ_API_KEY_1": "gk_test_12345678"},
            )
        self.assertTrue(result["ok"])
        self.assertTrue(result["model_parse_error"])
        self.assertEqual(result["model_ids"], [])


class PublishSmokeDeepJsonTest(unittest.TestCase):
    def test_deep_result_fails_closed(self) -> None:
        routes = model_chains.route_names()
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            for route in routes:
                (results / f"result-{route}.json").write_text(
                    json.dumps({"route": route, "exit": 0}), encoding="utf-8"
                )
            (results / f"result-{routes[0]}.json").write_text(DEEP, encoding="utf-8")
            env = {"GH_TOKEN": "tok", "GITHUB_REPOSITORY": "o/fah-work"}
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                publish_smoke, "set_variable"
            ) as set_variable, redirect_stderr(io.StringIO()):
                code = publish_smoke.main(["--results-dir", str(results)])
        self.assertEqual(code, 1)
        set_variable.assert_not_called()


class ChainAndConfigDeepJsonTest(unittest.TestCase):
    def test_model_chains_deep_is_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_chain.json"
            path.write_text(DEEP, encoding="utf-8")
            with self.assertRaises(ValueError):
                model_chains.load_chain(path)
            with self.assertRaises(ValueError):
                model_chains.route_names(Path(tmp))

    def test_smoke_model_bad_chain_returns_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cases = {
                "deep.json": DEEP,
                "broken.json": "{not json",
                "obj.json": '{"name": "x"}',
                "int.json": "[1]",
            }
            for name, text in cases.items():
                path = Path(tmp) / name
                path.write_text(text, encoding="utf-8")
                with self.subTest(name=name), mock.patch.object(
                    smoke_model, "preflight_route"
                ) as preflight, redirect_stderr(io.StringIO()):
                    rc = smoke_model.main(
                        ["--route", "x", "--chain", str(path), "--preflight"]
                    )
                self.assertEqual(rc, 1)
                preflight.assert_not_called()

    def test_harness2_deep_config_is_harness2error(self) -> None:
        shallow_deep = "[" * (JSON_MAX_DEPTH + 50) + "]" * (JSON_MAX_DEPTH + 50)
        for value in (DEEP, shallow_deep, '{"schema": 1e400}'):
            with self.subTest(value=value[:12]):
                with self.assertRaises(harness2.Harness2Error):
                    harness2.read_config(value)


class SpecAndTaskDeepJsonTest(unittest.TestCase):
    def test_task_spec_readers_reject_deep_and_huge(self) -> None:
        shallow_deep = "[" * (JSON_MAX_DEPTH + 50) + "]" * (JSON_MAX_DEPTH + 50)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "deep.json"
            for text in (DEEP, shallow_deep):
                p.write_text(text, encoding="utf-8")
                with self.subTest(len=len(text)):
                    with self.assertRaises(task_spec.TaskSpecError):
                        task_spec.load_spec_file(p)
                    with self.assertRaises(task_spec.TaskSpecError):
                        task_spec._load_json_object(p, "PR payload")
                    with self.assertRaises(task_spec.TaskSpecError):
                        task_spec.parse_artifact_locator(text)
            p.write_text('{"x": 1' + "0" * 5000 + "}", encoding="utf-8")
            with self.assertRaises(task_spec.TaskSpecError):
                task_spec._load_json_object(p, "PR payload")

    def test_task_spec_json_object_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "huge.json"
            p.write_bytes(b'{"x": "' + b" " * (task_spec.MAX_SPEC_BYTES + 10) + b'"}')
            with self.assertRaises(task_spec.TaskSpecError) as ctx:
                task_spec._load_json_object(p, "PR payload")
            self.assertIn("too large", str(ctx.exception))

    def test_review_fix_run_task_and_chain_reject_hostile_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "deep.json"
            p.write_text(DEEP, encoding="utf-8")
            with self.assertRaises(review_fix_run.ReviewFixRunError):
                review_fix_run.load_task(p)
            with self.assertRaises(review_fix_run.ReviewFixRunError):
                review_fix_run.load_chain(p)
            for text in ('{"x": 1' + "0" * 5000 + "}", "[1]", "[1.5]", "[" * 150 + "]" * 150):
                p.write_text(text, encoding="utf-8")
                with self.subTest(text=text[:12]):
                    with self.assertRaises(review_fix_run.ReviewFixRunError):
                        review_fix_run.load_chain(p)

    def test_review_fix_spec_rejects_deep(self) -> None:
        shallow_deep = "[" * (JSON_MAX_DEPTH + 50) + "]" * (JSON_MAX_DEPTH + 50)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "deep.json"
            for text in (DEEP, shallow_deep):
                p.write_text(text, encoding="utf-8")
                with self.subTest(len=len(text)):
                    with self.assertRaises(review_fix_spec.ReviewFixSpecError):
                        review_fix_spec.load_spec(p)


class ExtractLessonAndGitHubJsonTest(unittest.TestCase):
    def test_parse_lessons_and_read_json_reject_hostile(self) -> None:
        shallow_deep = "[" * (JSON_MAX_DEPTH + 50) + "]" * (JSON_MAX_DEPTH + 50)
        for raw in (DEEP, shallow_deep, '{"lessons": [{"id": 1, "x": 1e400}]}'):
            with self.subTest(raw=raw[:12]):
                with self.assertRaises(extract_lesson.ExtractError):
                    extract_lesson.parse_lessons(raw)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "deep.json"
            for raw in (DEEP, shallow_deep, '{"x": 1' + "0" * 5000 + "}"):
                p.write_text(raw, encoding="utf-8")
                with self.subTest(raw=raw[:12]):
                    with self.assertRaises(extract_lesson.ExtractError):
                        extract_lesson._read_json(p)

    def test_github_api_deep_body_is_extract_error(self) -> None:
        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, n=-1):
                return DEEP.encode()[:n]

        with mock.patch.object(extract_lesson, "_opener") as opener:
            opener.open.return_value = Resp()
            with self.assertRaises(extract_lesson.ExtractError):
                extract_lesson.GitHubAPI("tok").get_run("o/r", "1")

    def test_select_lesson_run_deep_body_is_selection_error(self) -> None:
        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, n=-1):
                return DEEP.encode()[:n]

        with mock.patch.object(select_lesson_run, "_open_github", return_value=Resp()):
            with self.assertRaises(select_lesson_run.SelectionError):
                select_lesson_run.GitHubAPI("tok").get_json("/repos/o/r")

    def test_key_slots_secrets_json_deep(self) -> None:
        for raw in (DEEP, '{"x": 1' + "0" * 5000 + "}"):
            with self.subTest(raw=raw[:12]):
                with self.assertRaises(key_slots.QueueSelectionError):
                    key_slots._parse_secrets_json(raw)


if __name__ == "__main__":
    unittest.main()
