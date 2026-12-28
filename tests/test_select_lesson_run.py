"""Tests for scripts/select_lesson_run.py (P1 lessons auto-chain helper).

Network is not used: GitHub API calls are mocked.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import select_lesson_run as sel  # noqa: E402


class FakeGH(sel.GitHubAPI):
    def __init__(self, *, run=None, runs=None, artifacts_by_run=None):
        self._run = run
        self._runs = runs or []
        self._artifacts_by_run = artifacts_by_run or {}

    def get_run(self, repo: str, run_id: int):  # type: ignore[override]
        if isinstance(self._run, Exception):
            raise self._run
        if self._run is None:
            raise sel.SelectionError(f"run {run_id} not found")
        return self._run

    def list_workflow_runs(self, repo: str, workflow: str, *, per_page: int = 20):  # type: ignore[override]
        return list(self._runs)

    def list_artifacts(self, repo: str, run_id: int):  # type: ignore[override]
        value = self._artifacts_by_run.get(run_id, [])
        if isinstance(value, Exception):
            raise value
        return value


class SelectLessonRunTest(unittest.TestCase):
    def test_validate_run_success_with_artifact(self) -> None:
        gh = FakeGH(
            run={
                "id": 42,
                "status": "completed",
                "conclusion": "success",
                "head_sha": "abc",
                "path": ".github/workflows/agent.yml",
            },
            artifacts_by_run={42: [{"name": "harness-output", "expired": False}]},
        )
        report = sel.validate_run(gh, "o/r", 42, "harness-output")
        self.assertEqual(report["run_id"], 42)
        self.assertTrue(report["artifact_found"])
        self.assertEqual(report["source"], "explicit")

    def test_validate_run_rejects_non_success(self) -> None:
        gh = FakeGH(
            run={
                "id": 42,
                "status": "completed",
                "conclusion": "failure",
                "path": ".github/workflows/agent.yml",
            },
            artifacts_by_run={42: [{"name": "harness-output", "expired": False}]},
        )
        with self.assertRaises(sel.SelectionError) as ctx:
            sel.validate_run(gh, "o/r", 42, "harness-output")
        self.assertIn("not successful", str(ctx.exception))

    def test_validate_run_rejects_missing_artifact(self) -> None:
        gh = FakeGH(
            run={
                "id": 42,
                "status": "completed",
                "conclusion": "success",
                "path": ".github/workflows/agent.yml",
            },
            artifacts_by_run={42: [{"name": "other", "expired": False}]},
        )
        with self.assertRaises(sel.SelectionError) as ctx:
            sel.validate_run(gh, "o/r", 42, "harness-output")
        self.assertIn("no usable artifact", str(ctx.exception))

    def test_validate_run_rejects_expired_artifact(self) -> None:
        gh = FakeGH(
            run={
                "id": 42,
                "status": "completed",
                "conclusion": "success",
                "path": ".github/workflows/agent.yml",
            },
            artifacts_by_run={42: [{"name": "harness-output", "expired": True}]},
        )
        with self.assertRaises(sel.SelectionError):
            sel.validate_run(gh, "o/r", 42, "harness-output")

    def test_validate_run_rejects_incomplete(self) -> None:
        gh = FakeGH(
            run={
                "id": 42,
                "status": "in_progress",
                "conclusion": None,
                "path": ".github/workflows/agent.yml",
            },
            artifacts_by_run={42: [{"name": "harness-output", "expired": False}]},
        )
        with self.assertRaises(sel.SelectionError) as ctx:
            sel.validate_run(gh, "o/r", 42, "harness-output")
        self.assertIn("not completed", str(ctx.exception))

    def test_select_latest_successful_picks_first_with_artifact(self) -> None:
        gh = FakeGH(
            runs=[
                {"id": 100, "status": "completed", "conclusion": "success"},
                {"id": 90, "status": "completed", "conclusion": "success"},
            ],
            artifacts_by_run={
                100: [{"name": "other", "expired": False}],
                90: [{"name": "harness-output", "expired": False}],
            },
        )
        report = sel.select_latest_successful(gh, "o/r", "agent.yml", "harness-output")
        self.assertEqual(report["run_id"], 90)
        self.assertEqual(report["source"], "latest-success")

    def test_select_latest_successful_fails_when_none(self) -> None:
        gh = FakeGH(
            runs=[{"id": 100, "status": "completed", "conclusion": "success"}],
            artifacts_by_run={100: []},
        )
        with self.assertRaises(sel.SelectionError) as ctx:
            sel.select_latest_successful(gh, "o/r", "agent.yml", "harness-output")
        self.assertIn("no successful", str(ctx.exception))

    def test_main_explicit_run_id(self) -> None:
        gh = FakeGH(
            run={
                "id": 7,
                "status": "completed",
                "conclusion": "success",
                "head_sha": "x",
                "path": ".github/workflows/agent.yml",
            },
            artifacts_by_run={7: [{"name": "harness-output", "expired": False}]},
        )
        with mock.patch.object(sel, "GitHubAPI", return_value=gh):
            with mock.patch.dict(os.environ, {"GH_TOKEN": "tok"}):
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = sel.main(["--repo", "o/r", "--run-id", "7"])
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["run_id"], 7)

    def test_main_requires_token(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(sel.SelectionError):
                sel.main(["--repo", "o/r", "--run-id", "7"])

    def test_main_writes_out_file(self) -> None:
        gh = FakeGH(
            run={
                "id": 7,
                "status": "completed",
                "conclusion": "success",
                "path": ".github/workflows/agent.yml",
            },
            artifacts_by_run={7: [{"name": "harness-output", "expired": False}]},
        )
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sel.json"
            with mock.patch.object(sel, "GitHubAPI", return_value=gh):
                with mock.patch.dict(os.environ, {"GH_TOKEN": "tok"}):
                    with mock.patch("sys.stdout", io.StringIO()):
                        rc = sel.main(["--repo", "o/r", "--run-id", "7", "--out", str(out)])
            self.assertEqual(rc, 0)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(saved["run_id"], 7)

    def test_list_workflow_runs_paginates_until_found_on_page_2(self) -> None:
        class PagingGH(sel.GitHubAPI):
            def __init__(self):
                super().__init__("tok")
                self.calls: list[str] = []

            def get_json(self, path: str):  # type: ignore[override]
                self.calls.append(path)
                if path.endswith("&page=1"):
                    return {
                        "workflow_runs": [
                            {"id": 100, "status": "completed", "conclusion": "success"}
                        ]
                    }
                if path.endswith("&page=2"):
                    return {
                        "workflow_runs": [
                            {"id": 90, "status": "completed", "conclusion": "success"}
                        ]
                    }
                if path.endswith("&page=3"):
                    return {"workflow_runs": []}
                raise AssertionError(f"unexpected path {path}")

        gh = PagingGH()
        # per_page=1 forces pagination; page 2 contains the suitable run.
        runs = gh.list_workflow_runs("o/r", "agent.yml", per_page=1)
        self.assertEqual([r["id"] for r in runs], [100, 90])
        self.assertEqual(
            gh.calls,
            [
                "/repos/o/r/actions/workflows/agent.yml/runs?status=success&per_page=1&page=1",
                "/repos/o/r/actions/workflows/agent.yml/runs?status=success&per_page=1&page=2",
                "/repos/o/r/actions/workflows/agent.yml/runs?status=success&per_page=1&page=3",
            ],
        )

        # End-to-end: auto-select picks run 90 from page 2 (run 100 lacks artifact).
        class E2EGH(sel.GitHubAPI):
            def __init__(self):
                super().__init__("tok")
                self.paths: list[str] = []

            def get_json(self, path: str):  # type: ignore[override]
                self.paths.append(path)
                if path.startswith("/repos/o/r/actions/workflows/agent.yml/runs?"):
                    if path.endswith("&page=1"):
                        return {"workflow_runs": [{"id": 100, "status": "completed", "conclusion": "success"}]}
                    if path.endswith("&page=2"):
                        return {"workflow_runs": [{"id": 90, "status": "completed", "conclusion": "success"}]}
                    return {"workflow_runs": []}
                if path.startswith("/repos/o/r/actions/runs/100/artifacts?"):
                    if path.endswith("&page=1"):
                        return {"artifacts": [{"name": "other", "expired": False}]}
                    return {"artifacts": []}
                if path.startswith("/repos/o/r/actions/runs/90/artifacts?"):
                    if path.endswith("&page=1"):
                        return {"artifacts": [{"name": "harness-output", "expired": False}]}
                    return {"artifacts": []}
                raise AssertionError(f"unexpected path {path}")

        gh2 = E2EGH()
        gh2.list_workflow_runs = lambda repo, workflow, *, per_page=20, max_pages=10: sel.GitHubAPI.list_workflow_runs(gh2, repo, workflow, per_page=1, max_pages=max_pages)
        report = sel.select_latest_successful(gh2, "o/r", "agent.yml", "harness-output")
        self.assertEqual(report["run_id"], 90)
        self.assertIn(
            "/repos/o/r/actions/workflows/agent.yml/runs?status=success&per_page=1&page=2",
            gh2.paths,
        )

    def test_list_artifacts_paginates_until_found_on_page_2(self) -> None:
        class PagingGH(sel.GitHubAPI):
            def __init__(self):
                super().__init__("tok")
                self.calls: list[str] = []

            def get_json(self, path: str):  # type: ignore[override]
                self.calls.append(path)
                if path == "/repos/o/r/actions/runs/55/artifacts?per_page=1&page=1":
                    return {"artifacts": [{"name": "other", "expired": False}]}
                if path == "/repos/o/r/actions/runs/55/artifacts?per_page=1&page=2":
                    return {"artifacts": [{"name": "harness-output", "expired": False}]}
                if path == "/repos/o/r/actions/runs/55/artifacts?per_page=1&page=3":
                    return {"artifacts": []}
                raise AssertionError(f"unexpected path {path}")

        gh = PagingGH()
        artifacts = gh.list_artifacts("o/r", 55, per_page=1)
        self.assertEqual([a["name"] for a in artifacts], ["other", "harness-output"])
        # per_page=1 means page 2 looked full, so a final empty page 3 is fetched.
        self.assertEqual(len(gh.calls), 3)

    def test_auto_select_rejects_non_completed_despite_filter(self) -> None:
        gh = FakeGH(
            runs=[
                {"id": 100, "status": "in_progress", "conclusion": "success"},
            ],
            artifacts_by_run={100: [{"name": "harness-output", "expired": False}]},
        )
        with self.assertRaises(sel.SelectionError) as ctx:
            sel.select_latest_successful(gh, "o/r", "agent.yml", "harness-output")
        self.assertIn("not completed", str(ctx.exception))

    def test_auto_select_rejects_non_success_despite_filter(self) -> None:
        gh = FakeGH(
            runs=[
                {"id": 100, "status": "completed", "conclusion": "failure"},
            ],
            artifacts_by_run={100: [{"name": "harness-output", "expired": False}]},
        )
        with self.assertRaises(sel.SelectionError) as ctx:
            sel.select_latest_successful(gh, "o/r", "agent.yml", "harness-output")
        self.assertIn("not successful", str(ctx.exception))

    def test_http_error_body_with_secret_is_redacted(self) -> None:
        """Аудит P4 №4: 300 байт тела HTTP-ошибки GitHub идут через redact().

        Тело ответа внешнее: значение токена (runtime-сентинел из env),
        отражённое в ошибке API, не должно попадать в SelectionError/stderr.
        """
        secret = "ghp_" + "z" * 36
        body = json.dumps({"message": f"bad credential {secret}"}).encode("utf-8")
        error = urllib.error.HTTPError(
            "https://api.github.com/x", 422, "Unprocessable Entity", {}, io.BytesIO(body)
        )
        with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False), \
                mock.patch.object(sel, "_open_github", side_effect=error):
            with self.assertRaises(sel.SelectionError) as ctx:
                sel.GitHubAPI("tok").get_json("/repos/o/r")
        message = str(ctx.exception)
        self.assertIn("GitHub API GET /repos/o/r failed: HTTP 422", message)
        self.assertIn("***", message)
        self.assertNotIn(secret, message)

    def test_http_error_secret_at_300_char_boundary_is_redacted(self) -> None:
        """Нит N1: redact() применяется ДО усечения до 300 символов.

        Секрет, начинающийся около границы 300-го символа, не должен
        оставить сырой префикс в SelectionError.
        """
        secret = "ghp_" + "q" * 36
        # Секрет начинается за 10 символов до границы 300 — старый код
        # (усечение до redact) оставил бы сырой префикс "ghp_qqqqqq".
        body = ("a" * 290 + secret + "tail").encode("utf-8")
        error = urllib.error.HTTPError(
            "https://api.github.com/x", 500, "Server Error", {}, io.BytesIO(body)
        )
        with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False), \
                mock.patch.object(sel, "_open_github", side_effect=error):
            with self.assertRaises(sel.SelectionError) as ctx:
                sel.GitHubAPI("tok").get_json("/repos/o/r")
        message = str(ctx.exception)
        self.assertIn("HTTP 500", message)
        self.assertIn("***", message)
        self.assertNotIn("ghp_", message)
        self.assertNotIn(secret[:8], message)
        self.assertNotIn(secret, message)

    def test_http_error_body_without_secrets_is_kept(self) -> None:
        """Чистое тело ошибки не искажается: сообщение сохраняет суть."""
        body = json.dumps({"message": "Resource not accessible by integration"}).encode("utf-8")
        error = urllib.error.HTTPError(
            "https://api.github.com/x", 403, "Forbidden", {}, io.BytesIO(body)
        )
        with mock.patch.dict(os.environ, {"GH_TOKEN": "x" * 12}, clear=False), \
                mock.patch.object(sel, "_open_github", side_effect=error):
            with self.assertRaises(sel.SelectionError) as ctx:
                sel.GitHubAPI("tok").get_json("/repos/o/r")
        message = str(ctx.exception)
        self.assertIn("HTTP 403", message)
        self.assertIn("Resource not accessible by integration", message)

    def test_cross_origin_redirect_does_not_leak_bearer(self) -> None:
        seen: list[str | None] = []

        class Target(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                seen.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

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
        Redirector.target_url = f"http://127.0.0.1:{target.server_port}/repos/o/r"
        redirector = HTTPServer(("127.0.0.1", 0), Redirector)
        threading.Thread(target=redirector.serve_forever, daemon=True).start()
        self.addCleanup(redirector.server_close)
        self.addCleanup(redirector.shutdown)
        gh = sel.GitHubAPI("ghp_secret_token_123456", api=f"http://127.0.0.1:{redirector.server_port}")
        with self.assertRaises(sel.SelectionError) as ctx:
            gh.get_json("/repos/o/r")
        self.assertIn("HTTP 302", str(ctx.exception))
        self.assertEqual(seen, [], "Bearer не должен уходить на чужой origin")
        self.assertNotIn("ghp_secret_token_123456", str(ctx.exception))

    def test_same_origin_redirect_still_works(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path == "/repos/o/r":
                    self.send_response(302)
                    self.send_header("Location", "/final")
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

            def log_message(self, *args):
                return

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        gh = sel.GitHubAPI("tok", api=f"http://127.0.0.1:{server.server_port}")
        self.assertEqual(gh.get_json("/repos/o/r"), {"ok": True})

    def test_get_json_reads_bounded_body(self) -> None:
        limits: list[int] = []

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

            def read(self, limit=-1):
                limits.append(limit)
                return b'{"id": 1}'

        with mock.patch.object(sel, "_open_github", return_value=Resp()):
            self.assertEqual(sel.GitHubAPI("tok").get_json("/x"), {"id": 1})
        self.assertEqual(limits, [sel.RESPONSE_READ_LIMIT])

    def test_validate_run_rejects_foreign_workflow(self) -> None:
        gh = FakeGH(
            run={
                "id": 42,
                "status": "completed",
                "conclusion": "success",
                "path": ".github/workflows/ci.yml",
            },
            artifacts_by_run={42: [{"name": "harness-output", "expired": False}]},
        )
        with self.assertRaises(sel.SelectionError) as ctx:
            sel.validate_run(gh, "o/r", 42, "harness-output")
        self.assertIn("expected 'agent.yml'", str(ctx.exception))
        self.assertIn("ci.yml", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
