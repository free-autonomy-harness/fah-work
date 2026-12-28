"""P3 work-аудит: остаточные print(stderr) notify.py без redact.

Пять путей, где exception (HarnessError/GitHubError с сырым телом API)
печатался в stderr как есть:
- импорт cost_report (top-level except);
- attach_cost_report() («cost report skipped»);
- update_state() («cannot update issue»);
- update_progress() («cannot update issue»);
- kick_core_dispatch() («cannot kick dispatch»).

Сентинелы собираются в runtime из частей: gitleaks сканирует added lines.
"""
from __future__ import annotations

import builtins
import importlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import notify  # noqa: E402


class FakeGitHubError(Exception):
    """Имитация HarnessError/GitHubError с сырым телом API в тексте."""

    pass


class LeftoverStderrRedactTest(unittest.TestCase):
    TOKEN_LIKE = "ghp_" + "x" * 36
    ENV_SECRET = "env-" + "s" * 20

    def test_cost_report_import_failure_is_redacted(self) -> None:
        secret = self.TOKEN_LIKE
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "cost_report":
                raise ImportError(f"broken cost_report: {secret}")
            return real_import(name, *args, **kwargs)

        try:
            with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False):
                with mock.patch.object(builtins, "__import__", side_effect=fake_import):
                    with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                        importlib.reload(notify)
            stderr = fake_err.getvalue()
            self.assertIn("[notify] cost_report import failed:", stderr)
            self.assertIn("broken cost_report", stderr)
            self.assertIn("***", stderr)
            self.assertNotIn(secret, stderr)
        finally:
            importlib.reload(notify)

    def test_attach_cost_report_error_is_redacted(self) -> None:
        secret = self.ENV_SECRET
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            (artifact / "usage-alpha.json").write_text("{}", encoding="utf-8")
            err = FakeGitHubError(f"summarize failed: {secret}")
            with mock.patch.dict(os.environ, {"EXAMPLE_SECRET_KEY": secret}, clear=False):
                with mock.patch.object(notify, "summarize", side_effect=err):
                    with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                        result = notify.attach_cost_report("text", artifact)
        stderr = fake_err.getvalue()
        self.assertEqual(result, "text")
        self.assertIn("[notify] cost report skipped: FakeGitHubError:", stderr)
        self.assertIn("summarize failed", stderr)
        self.assertIn("***", stderr)
        self.assertNotIn(secret, stderr)

    def test_update_state_error_is_redacted(self) -> None:
        secret = self.TOKEN_LIKE
        err = FakeGitHubError(f"api body leak {secret}")
        with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False):
            with mock.patch.object(notify, "fetch_comments", side_effect=err):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    notify.update_state("t", "o/core", 1, {"summary": "x"})
        stderr = fake_err.getvalue()
        self.assertIn("[state] cannot update issue:", stderr)
        self.assertIn("api body leak", stderr)
        self.assertIn("***", stderr)
        self.assertNotIn(secret, stderr)

    def test_update_progress_error_is_redacted(self) -> None:
        secret = self.TOKEN_LIKE
        err = FakeGitHubError(f"api body leak {secret}")
        with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False):
            with mock.patch.object(notify, "fetch_comments", side_effect=err):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    notify.update_progress("t", "o/core", 1, "agent", "failed", "d")
        stderr = fake_err.getvalue()
        self.assertIn("[progress] cannot update issue:", stderr)
        self.assertIn("api body leak", stderr)
        self.assertIn("***", stderr)
        self.assertNotIn(secret, stderr)

    def test_kick_core_dispatch_error_is_redacted(self) -> None:
        secret = self.TOKEN_LIKE
        err = FakeGitHubError(f"api body leak {secret}")
        env = {"GH_TOKEN": secret, "CORE_REPO": "o/core"}
        with mock.patch.dict(os.environ, env, clear=False):
            with mock.patch.object(notify, "api", side_effect=err):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    notify.kick_core_dispatch()
        stderr = fake_err.getvalue()
        self.assertIn("[notify] cannot kick dispatch", stderr)
        self.assertIn("api body leak", stderr)
        self.assertIn("***", stderr)
        self.assertNotIn(secret, stderr)

    def test_clean_error_message_preserved(self) -> None:
        """Без секрета формат сообщения не меняется."""
        err = RuntimeError("boom")
        with mock.patch.dict(os.environ, {"GH_TOKEN": "t", "CORE_REPO": "o/core"}, clear=False):
            with mock.patch.object(notify, "api", side_effect=err):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    notify.kick_core_dispatch()
        self.assertEqual(
            fake_err.getvalue(),
            "[notify] cannot kick dispatch (очередь подхватит cron/events): boom\n",
        )


if __name__ == "__main__":
    unittest.main()
