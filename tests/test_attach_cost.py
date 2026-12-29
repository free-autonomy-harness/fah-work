"""Тесты ops-инструмента пересчёта cost (work/scripts/attach_cost.py, P2.3)."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import attach_cost  # noqa: E402

USAGE = {
    "calls": 3,
    "input_tokens": 100,
    "output_tokens": 20,
    "model": "moonshotai/kimi-k3.1-pro",
    "cost_status": "unknown",
}


class AttachCostTest(unittest.TestCase):
    def _artifact(self, tmp: str, *, name: str = "usage-kimi.json") -> Path:
        path = Path(tmp) / name
        path.write_text(json.dumps(USAGE), encoding="utf-8")
        return Path(tmp)

    def test_no_usage_files_reports_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = attach_cost.main([
                    "--issue-repo", "o/core", "--issue", "14",
                    "--artifact-dir", tmp,
                ])
            self.assertEqual(rc, 1)
            data = json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertFalse(data["attached"])
            self.assertIn("usage", data["reason"])

    def test_dry_run_prints_markdown_and_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._artifact(tmp)
            buf = io.StringIO()
            with mock.patch.object(attach_cost.notify, "api") as api, \
                    redirect_stdout(buf):
                rc = attach_cost.main([
                    "--issue-repo", "o/core", "--issue", "14",
                    "--artifact-dir", tmp, "--run-id", "42",
                    "--work-repo", "o/work", "--dry-run",
                ])
                api.assert_not_called()
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Стоимость прогона", out)

    def test_attaches_to_state_comment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._artifact(tmp)
            calls = []

            def fake_api(method, path, token, data=None):
                calls.append((method, path, token, data))
                if method == "GET" and "/comments?" in path:
                    return [{
                        "id": 10,
                        "user": {"login": "free-autonomy-harness-bot[bot]"},
                        "body": "text\n\n" + attach_cost.notify.STATE_MARKER
                        + '\n```json\n{"iteration": 1, "finished": false}\n```\n',
                    }]
                return {"id": 10} if method in ("POST", "PATCH") else None

            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"GH_TOKEN": "t"}), \
                    mock.patch.object(attach_cost.notify, "api", side_effect=fake_api), \
                    redirect_stdout(buf), redirect_stderr(io.StringIO()):
                rc = attach_cost.main([
                    "--issue-repo", "o/core", "--issue", "14",
                    "--artifact-dir", tmp, "--run-id", "42",
                    "--work-repo", "o/work",
                ])
            self.assertEqual(rc, 0)
            patch_calls = [
                c for c in calls
                if c[0] == "PATCH" and c[1].endswith("/issues/comments/10")
            ]
            self.assertEqual(len(patch_calls), 1, calls)
            self.assertEqual(patch_calls[0][2], "t")
            self.assertIn("Стоимость прогона", patch_calls[0][3]["body"])
            self.assertIn(attach_cost.notify.STATE_MARKER, patch_calls[0][3]["body"])
            data = json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertTrue(data["attached"])

    def test_missing_token_fails_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._artifact(tmp)
            env = {k: v for k, v in os.environ.items() if k != "GH_TOKEN"}
            buf = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(attach_cost.notify, "api") as api, \
                    redirect_stdout(buf):
                rc = attach_cost.main([
                    "--issue-repo", "o/core", "--issue", "14",
                    "--artifact-dir", tmp,
                ])
            self.assertEqual(rc, 1)
            api.assert_not_called()

    def test_api_401_reports_not_attached_and_nonzero(self) -> None:
        """notify.api возвращает None на 401/403: attached не должен быть True."""
        with tempfile.TemporaryDirectory() as tmp:
            self._artifact(tmp)
            buf, err = io.StringIO(), io.StringIO()
            with mock.patch.dict(os.environ, {"GH_TOKEN": "t"}), \
                    mock.patch.object(attach_cost.notify, "api", return_value=None), \
                    redirect_stdout(buf), redirect_stderr(err):
                rc = attach_cost.main([
                    "--issue-repo", "o/core", "--issue", "14",
                    "--artifact-dir", tmp,
                ])
            self.assertEqual(rc, 1)
            data = json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertFalse(data["attached"])
            self.assertTrue(data.get("reason"))

    def test_write_failure_reports_not_attached(self) -> None:
        """POST комментария вернул None (403/401): attached=False и rc!=0."""
        with tempfile.TemporaryDirectory() as tmp:
            self._artifact(tmp)
            def fake_api(method, path, token, data=None):
                if method == "GET" and "/comments?" in path:
                    return []
                return None
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"GH_TOKEN": "t"}), \
                    mock.patch.object(attach_cost.notify, "api", side_effect=fake_api), \
                    redirect_stdout(buf), redirect_stderr(io.StringIO()):
                rc = attach_cost.main([
                    "--issue-repo", "o/core", "--issue", "14",
                    "--artifact-dir", tmp,
                ])
            self.assertEqual(rc, 1)
            data = json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertFalse(data["attached"])

    def test_created_comment_when_state_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._artifact(tmp)
            calls = []

            def fake_api(method, path, token, data=None):
                calls.append((method, path, data))
                if method == "GET" and "/comments?" in path:
                    return []
                return {"id": 1} if method == "POST" else None

            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"GH_TOKEN": "t"}), \
                    mock.patch.object(attach_cost.notify, "api", side_effect=fake_api), \
                    redirect_stdout(buf), redirect_stderr(io.StringIO()):
                rc = attach_cost.main([
                    "--issue-repo", "o/core", "--issue", "14",
                    "--artifact-dir", tmp,
                ])
            self.assertEqual(rc, 0)
            posts = [c for c in calls if c[0] == "POST"]
            self.assertEqual(len(posts), 1)
            self.assertTrue(posts[0][1].endswith("/issues/14/comments"))
            body = posts[0][2]["body"]
            self.assertIn("Стоимость прогона", body)
            self.assertIn(attach_cost.notify.STATE_MARKER, body)
            data = json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertTrue(data["attached"])


if __name__ == "__main__":
    unittest.main()
