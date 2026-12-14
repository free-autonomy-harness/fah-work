from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import notify  # noqa: E402

BOT = "free-autonomy-harness-bot[bot]"


def write_event(tmp: Path, *, conclusion: str = "success", run_id: int = 1) -> Path:
    event_path = tmp / "event.json"
    event_path.write_text(
        json.dumps(
            {
                "workflow_run": {
                    "id": run_id,
                    "name": "agent sandbox issue-10",
                    "conclusion": conclusion,
                    "html_url": "https://example.test/run",
                    "repository": {"full_name": "o/harness-work"},
                }
            }
        ),
        encoding="utf-8",
    )
    return event_path


def base_env(artifact: Path, event_path: Path) -> dict[str, str]:
    return {
        "GH_TOKEN": "x" * 12,
        "CORE_REPO": "o/harness-core",
        "WORK_REPO": "o/harness-work",
        "ARTIFACT_DIR": str(artifact),
        "GITHUB_EVENT_PATH": str(event_path),
        "HARNESS_BOT_LOGIN": BOT,
        "INTEGRATIONS_GH_TOKEN": "",
    }


def recording_api(existing: list[dict] | None = None):
    calls: list[tuple[str, str, dict | None]] = []

    def fake_api(method: str, path: str, token: str, data: dict | None = None):
        calls.append((method, path, data))
        if method == "GET" and "/comments?" in path:
            return existing or []
        if method == "GET" and path == "/repos/o/harness-core":
            return {"default_branch": "main"}
        return None

    return fake_api, calls


def comment_bodies(calls: list[tuple[str, str, dict | None]]) -> str:
    return "\n".join(str(data) for _, _, data in calls if data)


class NotifyTest(unittest.TestCase):
    def test_failure_edits_single_progress_comment(self) -> None:
        """Провал агента — изменение комментария, а не новый комментарий."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifact = tmp_path / "artifact"
            artifact.mkdir()
            event_path = tmp_path / "event.json"
            event_path.write_text(
                json.dumps(
                    {
                        "workflow_run": {
                            "id": 46509194121,
                            "name": "agent sandbox issue-10",
                            "conclusion": "failure",
                            "html_url": "https://github.com/o/harness-work/actions/runs/46509194121",
                            "repository": {"full_name": "o/harness-work"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            calls: list[tuple[str, str, dict | None]] = []
            existing = {
                "id": 123,
                "user": {"login": BOT},
                "body": "text\n\n" + notify.MARKER + "\n```json\n{\"agent\":{\"state\":\"running\"}}\n```\n",
            }

            def fake_api(method: str, path: str, token: str, data: dict | None = None):
                calls.append((method, path, data))
                if method == "GET" and "/comments?" in path:
                    return [existing]
                return None

            env = {
                "GH_TOKEN": "x" * 12,
                "CORE_REPO": "o/harness-core",
                "WORK_REPO": "o/harness-work",
                "ARTIFACT_DIR": str(artifact),
                "GITHUB_EVENT_PATH": str(event_path),
                "HARNESS_BOT_LOGIN": BOT,
            }
            with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.dict(
                os.environ, env, clear=False
            ):
                self.assertEqual(notify.main(), 0)

            paths = [(m, p) for m, p, _ in calls]
            self.assertIn(("PATCH", "/repos/o/harness-core/issues/comments/123"), paths)
            self.assertIn(("DELETE", "/repos/o/harness-core/issues/10/labels/harness%3Aactive"), paths)
            self.assertIn(("POST", "/repos/o/harness-core/issues/10/labels"), paths)
            # Никакого отдельного «агент не даст патч»: только состояние/план.
            posted = [d for m, p, d in calls if m == "POST" and p.endswith("/comments")]
            self.assertTrue(posted)
            self.assertTrue(all(notify.STATE_MARKER in str(d.get("body")) for d in posted))
            # Ledger не должен оставаться от предыдущего успешного run.
            self.assertIn('"run_id": "46509194121"', posted[0]["body"])
            self.assertIn('"work_run_url": "https://github.com/o/harness-work/actions/runs/46509194121"', posted[0]["body"])
            self.assertIn('"publish_run_url": ""', posted[0]["body"])

    def test_failure_updates_existing_state_comment(self) -> None:
        """Если state уже есть, его редактируем, а не создаём второй."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifact = tmp_path / "artifact"
            artifact.mkdir()
            event_path = tmp_path / "event.json"
            event_path.write_text(
                json.dumps(
                    {
                        "workflow_run": {
                            "id": 1,
                            "name": "agent sandbox issue-10",
                            "conclusion": "failure",
                            "html_url": "https://example.test/run",
                            "repository": {"full_name": "o/harness-work"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            calls: list[tuple[str, str, dict | None]] = []
            existing = [
                {
                    "id": 9,
                    "user": {"login": BOT},
                    "body": "text\n\n" + notify.MARKER + "\n```json\n{\"agent\":{}}\n```\n",
                },
                {
                    "id": 10,
                    "user": {"login": BOT},
                    "body": (
                        "text\n\n"
                        + notify.STATE_MARKER
                        + "\n```json\n{\"iteration\":1,\"finished\":false,\"plan\":[\"шаг\"]}\n```\n"
                    ),
                },
            ]

            def fake_api(method: str, path: str, token: str, data: dict | None = None):
                calls.append((method, path, data))
                if method == "GET" and "/comments?" in path:
                    return existing
                return None

            env = {
                "GH_TOKEN": "x" * 12,
                "CORE_REPO": "o/harness-core",
                "WORK_REPO": "o/harness-work",
                "ARTIFACT_DIR": str(artifact),
                "GITHUB_EVENT_PATH": str(event_path),
                "HARNESS_BOT_LOGIN": BOT,
            }
            with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.dict(
                os.environ, env, clear=False
            ):
                notify.main()
            patched = [p for m, p, _ in calls if m == "PATCH"]
            self.assertIn("/repos/o/harness-core/issues/comments/10", patched)
            self.assertNotIn(
                "/repos/o/harness-core/issues/comments",
                [p for m, p, _ in calls if m == "POST"],
            )
            state_patch = next(
                d for m, p, d in calls
                if m == "PATCH" and p.endswith("/issues/comments/10")
            )
            self.assertIn('"run_id": "1"', state_patch["body"])
            self.assertIn('"work_run_url": "https://example.test/run"', state_patch["body"])
            self.assertIn('"publish_run_url": ""', state_patch["body"])

    def test_route_diagnostics_usage_redaction_and_compat(self) -> None:
        """429 диагностируется по usage, а не по обрывку prompt из stderr."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            secret = "nvapi-test-secret-123"
            (artifact / "usage-kimi.json").write_text(
                json.dumps(
                    {
                        "failure": f'HTTP 429: {{"status":429}} {secret}',
                        "api_calls": 52,
                        "completed": False,
                        "failed": True,
                        "partial": None,
                        "turn_exit_reason": None,
                    }
                ),
                encoding="utf-8",
            )
            meta = {
                "attempts": [
                    {"kind": "preflight", "route": "kimi", "exit": 0, "duration_s": 0.79},
                    {
                        "kind": "route",
                        "route": "kimi",
                        "model": "moonshotai/kimi-k3.1-pro",
                        "exit": 2,
                        "duration_s": 4222.61,
                        "error": "exit 2: stderr\nPROMPT_SENTINEL must not be published",
                    },
                    {
                        "kind": "route",
                        "route": "mistral",
                        "exit": 0,
                        "duration_s": 840.19,
                        "error": None,
                    },
                ]
            }
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}, clear=False):
                items = notify.route_diagnostics(meta, artifact)
                summary = notify.summarize_routes(items)

            self.assertEqual(len(items), 3)
            self.assertNotIn("usage", items[0])  # usage относится к main call, не preflight.
            self.assertEqual(items[1]["usage"]["api_calls"], 52)
            self.assertTrue(items[1]["usage"]["failed"])
            self.assertIn("HTTP 429", items[1]["error"])
            self.assertIn("после 52 calls / 4223 s", summary)
            self.assertIn("mistral: success / 840 s", summary)
            serialized = json.dumps(items, ensure_ascii=False) + summary
            self.assertNotIn("PROMPT_SENTINEL", serialized)
            self.assertNotIn(secret, serialized)
            self.assertIn("***", serialized)
            # Compat: старый/битый meta не роняет notify.
            self.assertEqual(notify.route_diagnostics(None, artifact), [])
            self.assertEqual(notify.route_diagnostics({"attempts": "old"}, artifact), [])
            self.assertEqual(notify.route_diagnostics({"attempts": ["old"]}, artifact), [])

    def test_success_state_has_route_chain_and_current_ledger(self) -> None:
        """В issue видно «Kimi 429 → Mistral success» именно текущего run."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifact = tmp_path / "artifact"
            artifact.mkdir()
            (artifact / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
            (artifact / "meta.json").write_text(
                json.dumps(
                    {
                        "target": "sandbox",
                        "issue": 10,
                        "status": "success",
                        "route": "mistral",
                        "model": "mistralai/mistral-large-4-1t-a52b",
                        "attempts": [
                            {
                                "kind": "route",
                                "route": "kimi",
                                "exit": 2,
                                "duration_s": 4222.61,
                                "error": "exit 2: PROMPT_SENTINEL\n" + "x" * 500,
                            },
                            {"kind": "route", "route": "mistral", "exit": 0, "duration_s": 840.19},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (artifact / "usage-kimi.json").write_text(
                json.dumps({"failure": "HTTP 429", "api_calls": 52, "failed": True}),
                encoding="utf-8",
            )
            event_path = tmp_path / "event.json"
            event_path.write_text(
                json.dumps(
                    {
                        "workflow_run": {
                            "id": 46509194121,
                            "name": "agent sandbox issue-10",
                            "conclusion": "success",
                            "html_url": "https://example.test/run",
                            "repository": {"full_name": "o/harness-work"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            existing = [
                {
                    "id": 9,
                    "user": {"login": BOT},
                    "body": "text\n\n" + notify.MARKER + "\n```json\n{\"agent\":{}}\n```\n",
                },
                {
                    "id": 10,
                    "user": {"login": BOT},
                    "body": (
                        "text\n\n" + notify.STATE_MARKER
                        + "\n```json\n{\"iteration\":1,\"finished\":false}\n```\n"
                    ),
                },
            ]
            calls: list[tuple[str, str, dict | None]] = []

            def fake_api(method: str, path: str, token: str, data: dict | None = None):
                calls.append((method, path, data))
                if method == "GET" and "/comments?" in path:
                    return existing
                if method == "GET" and path == "/repos/o/harness-core":
                    return {"default_branch": "main"}
                return None

            env = {
                "GH_TOKEN": "x" * 12,
                "CORE_REPO": "o/harness-core",
                "WORK_REPO": "o/harness-work",
                "ARTIFACT_DIR": str(artifact),
                "GITHUB_EVENT_PATH": str(event_path),
                "HARNESS_BOT_LOGIN": BOT,
            }
            with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.object(
                notify, "dispatch_publish", return_value=True
            ), mock.patch.dict(os.environ, env, clear=False):
                self.assertEqual(notify.main(), 0)

            state_patch = next(
                d for m, p, d in calls if m == "PATCH" and p.endswith("/issues/comments/10")
            )
            body = state_patch["body"]
            self.assertIn('"run_id": "46509194121"', body)
            self.assertIn('"work_run_url": "https://example.test/run"', body)
            self.assertIn('"publish_run_url": ""', body)
            self.assertIn('"route_diagnostics"', body)
            self.assertIn("kimi: HTTP 429 после 52 calls / 4223 s", body)
            self.assertIn("mistral: success / 840 s", body)
            self.assertNotIn("PROMPT_SENTINEL", body)

    def test_update_state_preserves_trailing_cost_report(self) -> None:
        """Хвост комментария (cost-отчёт прошлого прогона) не стирается без нового."""
        existing = [
            {
                "id": 10,
                "user": {"login": BOT},
                "body": (
                    "text\n\n"
                    + notify.STATE_MARKER
                    + "\n```json\n{\"iteration\": 2, \"finished\": false}\n```\n"
                    + "\n## Стоимость прогона\n\ncost-table-total-123\n"
                ),
            }
        ]
        calls: list[tuple[str, str, dict | None]] = []

        def fake_api(method, path, token, data=None):
            calls.append((method, path, data))
            if method == "GET" and "/comments?" in path:
                return existing
            return None

        with mock.patch.object(notify, "api", side_effect=fake_api):
            notify.update_state("tok", "o/core", 14, {"summary": "готово"})

        patched = next(
            d for m, p, d in calls
            if m == "PATCH" and p.endswith("/issues/comments/10")
        )
        self.assertIn("cost-table-total-123", patched["body"])
        self.assertIn('"summary": "готово"', patched["body"])

    def test_update_state_replaces_trailing_content_when_new_extra_provided(self) -> None:
        """Новый cost-отчёт (extra_body) заменяет прежний хвост целиком."""
        existing = [
            {
                "id": 10,
                "user": {"login": BOT},
                "body": (
                    "text\n\n"
                    + notify.STATE_MARKER
                    + "\n```json\n{\"iteration\": 2}\n```\n"
                    + "\n## Стоимость прогона\n\ncost-old-total\n"
                ),
            }
        ]
        calls: list[tuple[str, str, dict | None]] = []

        def fake_api(method, path, token, data=None):
            calls.append((method, path, data))
            if method == "GET" and "/comments?" in path:
                return existing
            return None

        with mock.patch.object(notify, "api", side_effect=fake_api):
            notify.update_state(
                "tok", "o/core", 14, {"summary": "s"}, extra_body="## Стоимость\ncost-new-total"
            )

        patched = next(
            d for m, p, d in calls
            if m == "PATCH" and p.endswith("/issues/comments/10")
        )
        self.assertIn("cost-new-total", patched["body"])
        self.assertNotIn("cost-old-total", patched["body"])

    def test_render_state_uses_env_max_iterations(self) -> None:
        with mock.patch.dict(os.environ, {"HARNESS_MAX_CONTINUES_PER_ISSUE": "42"}):
            out = notify.render_state({"iteration": 3})
        self.assertIn("**3** / 42", out)
        with mock.patch.dict(os.environ, {"HARNESS_MAX_CONTINUES_PER_ISSUE": "not-a-number"}):
            out = notify.render_state({"iteration": 3})
        self.assertIn("**3** / 30", out)

    def test_scripts_import_in_script_mode(self) -> None:
        """CI запускает `python scripts/x.py`: корень репозитория не в sys.path."""
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("notify.py", "progress.py", "run_chain.py", "smoke_model.py"):
                proc = subprocess.run(
                    [sys.executable, str(SCRIPTS / name), "--help"],
                    cwd=tmp,
                    env=env,
                    text=True,
                    capture_output=True,
                )
                self.assertNotIn("ModuleNotFoundError", proc.stderr, name)
                self.assertNotIn("Traceback", proc.stderr, name)
                # notify не имеет --help: без GITHUB_EVENT_PATH он честно
                # возвращает 1, но больше не падает на импорте.
                expected = (0, 1) if name == "notify.py" else (0,)
                self.assertIn(proc.returncode, expected, f"{name}: {proc.stderr[-500:]}")


class PublishDispatchTest(unittest.TestCase):
    """C4/L6: publish dispatch'ится только при реальном успехе и по статусу."""

    def _run(
        self,
        tmp: Path,
        *,
        meta: bool = True,
        patch: bool = True,
        dispatch_ok: bool = True,
    ) -> tuple[int, str, list[tuple[str, str, dict | None]], mock.Mock]:
        artifact = tmp / "artifact"
        artifact.mkdir()
        if patch:
            (artifact / "patch.diff").write_text("diff --git a/x b/x\n", encoding="utf-8")
        if meta:
            (artifact / "meta.json").write_text(
                json.dumps(
                    {
                        "target": "sandbox",
                        "issue": 10,
                        "status": "success",
                        "route": "mistral",
                        "model": "m",
                        "attempts": [],
                    }
                ),
                encoding="utf-8",
            )
        event_path = write_event(tmp)
        fake_api, calls = recording_api()
        stdout = io.StringIO()
        with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.object(
            notify, "dispatch_publish", return_value=dispatch_ok
        ) as dispatch, mock.patch.dict(
            os.environ, base_env(artifact, event_path), clear=False
        ), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            code = notify.main()
        return code, stdout.getvalue(), calls, dispatch

    def test_dispatch_failure_is_explicit_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, stdout, calls, dispatch = self._run(Path(tmp), dispatch_ok=False)
        self.assertEqual(code, 1)
        dispatch.assert_called_once()
        self.assertNotIn("dispatched publish", stdout)
        self.assertIn("publish dispatch FAILED", stdout)
        bodies = comment_bodies(calls)
        self.assertIn('"publish": {', bodies)
        self.assertIn('"state": "failed"', bodies)
        # Как и на пути падения агента: active снят, failed поставлен.
        paths = [(method, path) for method, path, _ in calls]
        self.assertIn(
            ("DELETE", "/repos/o/harness-core/issues/10/labels/harness%3Aactive"), paths
        )
        self.assertIn(("POST", "/repos/o/harness-core/issues/10/labels"), paths)

    def test_dispatch_success_reports_dispatched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, stdout, _, dispatch = self._run(Path(tmp), dispatch_ok=True)
        self.assertEqual(code, 0)
        dispatch.assert_called_once()
        self.assertIn("dispatched publish", stdout)

    def test_success_without_meta_does_not_dispatch(self) -> None:
        """L6: conclusion=success, но meta.json нет — publish нечего запускать."""
        with tempfile.TemporaryDirectory() as tmp:
            code, _, calls, dispatch = self._run(Path(tmp), meta=False)
        self.assertEqual(code, 0)  # failure-путь notify остаётся зелёным
        dispatch.assert_not_called()
        self.assertIn("meta.json отсутствует", comment_bodies(calls))

    def test_success_without_patch_does_not_dispatch(self) -> None:
        """L6: meta success, но patch.diff нет — publish не dispatch'ится."""
        with tempfile.TemporaryDirectory() as tmp:
            code, _, calls, dispatch = self._run(Path(tmp), patch=False)
        self.assertEqual(code, 0)
        dispatch.assert_not_called()
        self.assertIn("patch.diff отсутствует", comment_bodies(calls))


class StatePreservationTest(unittest.TestCase):
    """L7: битый state JSON не затирается пустым состоянием."""

    def test_update_state_keeps_broken_json(self) -> None:
        existing = [
            {
                "id": 10,
                "user": {"login": BOT},
                "body": (
                    "text\n\n" + notify.STATE_MARKER
                    + "\n```json\n{ broken\n```\n\nold-note\n"
                ),
            }
        ]
        fake_api, calls = recording_api(existing)
        with mock.patch.object(notify, "api", side_effect=fake_api), contextlib.redirect_stderr(
            io.StringIO()
        ):
            notify.update_state("tok", "o/core", 14, {"summary": "готово"})

        patched = [p for m, p, _ in calls if m == "PATCH"]
        self.assertNotIn("/repos/o/core/issues/comments/10", patched)
        posted = [d for m, p, d in calls if m == "POST" and p.endswith("/issues/14/comments")]
        self.assertEqual(len(posted), 1)
        self.assertIn('"summary": "готово"', posted[0]["body"])


class DispatchPublishStatusTest(unittest.TestCase):
    """C4: helper возвращает реальный статус, а не None-успех api()."""

    def test_http_success_and_error_status(self) -> None:
        class Response:
            status = 204

            def read(self, size: int = -1) -> bytes:
                return b""

            def __enter__(self):
                return self

            def __exit__(self, *args) -> bool:
                return False

        with mock.patch("urllib.request.urlopen", return_value=Response()):
            self.assertTrue(
                notify.dispatch_publish(
                    "o/core", "t", target="sandbox", issue=1, run_id=2, work_repo="o/work"
                )
            )

        def raise_error(*args, **kwargs):
            raise urllib.error.HTTPError(
                "https://api.github.com", 403, "Forbidden", None, io.BytesIO(b"denied")
            )

        with mock.patch("urllib.request.urlopen", side_effect=raise_error), contextlib.redirect_stderr(
            io.StringIO()
        ):
            self.assertFalse(
                notify.dispatch_publish(
                    "o/core", "t", target="sandbox", issue=1, run_id=2, work_repo="o/work"
                )
            )


if __name__ == "__main__":
    unittest.main()
