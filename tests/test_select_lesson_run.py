"""Tests for scripts/select_lesson_run.py (P1 lessons auto-chain helper).

Network is not used: GitHub API calls are mocked.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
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
            run={"id": 42, "status": "completed", "conclusion": "success", "head_sha": "abc"},
            artifacts_by_run={42: [{"name": "harness-output", "expired": False}]},
        )
        report = sel.validate_run(gh, "o/r", 42, "harness-output")
        self.assertEqual(report["run_id"], 42)
        self.assertTrue(report["artifact_found"])
        self.assertEqual(report["source"], "explicit")

    def test_validate_run_rejects_non_success(self) -> None:
        gh = FakeGH(
            run={"id": 42, "status": "completed", "conclusion": "failure"},
            artifacts_by_run={42: [{"name": "harness-output", "expired": False}]},
        )
        with self.assertRaises(sel.SelectionError) as ctx:
            sel.validate_run(gh, "o/r", 42, "harness-output")
        self.assertIn("not successful", str(ctx.exception))

    def test_validate_run_rejects_missing_artifact(self) -> None:
        gh = FakeGH(
            run={"id": 42, "status": "completed", "conclusion": "success"},
            artifacts_by_run={42: [{"name": "other", "expired": False}]},
        )
        with self.assertRaises(sel.SelectionError) as ctx:
            sel.validate_run(gh, "o/r", 42, "harness-output")
        self.assertIn("no usable artifact", str(ctx.exception))

    def test_validate_run_rejects_expired_artifact(self) -> None:
        gh = FakeGH(
            run={"id": 42, "status": "completed", "conclusion": "success"},
            artifacts_by_run={42: [{"name": "harness-output", "expired": True}]},
        )
        with self.assertRaises(sel.SelectionError):
            sel.validate_run(gh, "o/r", 42, "harness-output")

    def test_validate_run_rejects_incomplete(self) -> None:
        gh = FakeGH(
            run={"id": 42, "status": "in_progress", "conclusion": None},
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
            run={"id": 7, "status": "completed", "conclusion": "success", "head_sha": "x"},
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
            run={"id": 7, "status": "completed", "conclusion": "success"},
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


if __name__ == "__main__":
    unittest.main()
