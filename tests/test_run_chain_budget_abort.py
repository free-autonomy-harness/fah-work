"""HARNESS_CHAIN_BUDGET_ABORT: строгий abort вместо публикации partial-патча.

Мягкая остановка по бюджету отдавала exit=0 с patch.diff из незавершённой
работы, и task-runner мог запушить head в PR. Строгий режим (pr-fix) обязан
оставить только диагностический patch-partial-final.patch, без patch.diff.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_chain  # noqa: E402


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args], check=True, text=True, capture_output=True
    )


class BudgetAbortFlagTest(unittest.TestCase):
    def test_flag_parsing(self) -> None:
        for raw in ("1", "true", "YES", " on "):
            self.assertTrue(run_chain.budget_abort_enabled(raw), raw)
        for raw in ("", "0", "false", "no", "off", "garbage"):
            self.assertFalse(run_chain.budget_abort_enabled(raw), raw)

    def test_flag_reads_env_by_default(self) -> None:
        with mock.patch.dict(os.environ, {run_chain.CHAIN_BUDGET_ABORT_ENV: "1"}):
            self.assertTrue(run_chain.budget_abort_enabled())
        with mock.patch.dict(os.environ, {run_chain.CHAIN_BUDGET_ABORT_ENV: "0"}):
            self.assertFalse(run_chain.budget_abort_enabled())


class BudgetAbortNoPublishTest(unittest.TestCase):
    def _run(self, root: Path, *, abort: bool) -> tuple[int, Path, dict]:
        base = root / "base"
        workspace = root / "workspace"
        out = root / "out"
        out.mkdir()
        workspace.mkdir()
        base.mkdir()
        git(base, "init", "-q")
        git(base, "config", "user.name", "test")
        git(base, "config", "user.email", "test@local")
        (base / "README.md").write_text("base\n", encoding="utf-8")
        git(base, "add", "-A")
        git(base, "commit", "-qm", "base")
        # Незавершённая работа модели -- ровно то, что уезжало в patch.diff.
        (workspace / "README.md").write_text("base\nunfinished\n", encoding="utf-8")
        prompt = root / "prompt.txt"
        prompt.write_text("do the task", encoding="utf-8")
        chain = root / "chain.json"
        chain.write_text(
            json.dumps(
                [
                    {
                        "name": "only",
                        "provider": "nvidia",
                        "model": run_chain.NVIDIA_NEMOTRON,
                        "key_env": "NVIDIA_API_KEY",
                        "timeout_seconds": 3600,
                    }
                ]
            ),
            encoding="utf-8",
        )
        argv = [
            "--chain", str(chain), "--prompt", str(prompt),
            "--base", str(base), "--workspace", str(workspace), "--out", str(out),
            "--target", "sandbox", "--issue", "13", "--base-sha", "a" * 40,
        ]
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "secret"}, clear=False), \
                mock.patch.object(run_chain, "CHAIN_BUDGET_SECONDS", 1), \
                mock.patch.object(run_chain, "CHAIN_BUDGET_ABORT", abort), \
                mock.patch.object(run_chain, "preflight_route") as preflight, \
                mock.patch.object(run_chain, "run_route") as runner:
            code = run_chain._main(argv)
        preflight.assert_not_called()
        runner.assert_not_called()
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        return code, out, meta

    def test_strict_abort_does_not_publish_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out, meta = self._run(Path(tmp), abort=True)
            self.assertEqual(code, 1)
            self.assertFalse((out / "patch.diff").exists())
            self.assertEqual(meta["status"], "aborted")
            self.assertTrue(meta["budget_exhausted"])
            self.assertEqual(meta["partial_files"], ["README.md"])
            self.assertTrue((out / meta["partial_patch"]).exists())
            # Накопленная статистика маршрутов не теряется.
            self.assertIn("attempts", meta)

    def test_default_soft_stop_keeps_partial_publish(self) -> None:
        """Issue-режим без флага: прежняя мягкая семантика не меняется."""
        with tempfile.TemporaryDirectory() as tmp:
            code, out, meta = self._run(Path(tmp), abort=False)
            self.assertEqual(code, 0)
            self.assertTrue((out / "patch.diff").exists())
            self.assertEqual(meta["status"], "partial")


if __name__ == "__main__":
    unittest.main()
