from __future__ import annotations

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

    def test_issue_less_run_skips_publish_without_inventing_issue(self) -> None:
        """No-issue прогон: publish не диспатчится и issue не выдумывается."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            artifact = tmp_path / "artifact"
            artifact.mkdir()
            (artifact / "meta.json").write_text(
                json.dumps(
                    {
                        "target": "fah-work",
                        "task_kind": "pr-fix",
                        "head_sha": "a" * 40,
                        "status": "success",
                        "route": "subq-savant",
                        "model": "subq-savant-1.4",
                    }
                ),
                encoding="utf-8",
            )
            event_path = tmp_path / "event.json"
            event_path.write_text(
                json.dumps(
                    {
                        "workflow_run": {
                            "id": 7,
                            "name": "agent fah-work task-spec",
                            "conclusion": "success",
                            "html_url": "https://example.test/run",
                            "repository": {"full_name": "o/fah-work"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            calls: list[tuple[str, str, dict | None]] = []

            def fake_api(method: str, path: str, token: str, data: dict | None = None):
                calls.append((method, path, data))
                return None

            env = {
                "GH_TOKEN": "x" * 12,
                "CORE_REPO": "o/fah-core",
                "WORK_REPO": "o/fah-work",
                "ARTIFACT_DIR": str(artifact),
                "GITHUB_EVENT_PATH": str(event_path),
                "HARNESS_BOT_LOGIN": BOT,
            }
            with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.dict(
                os.environ, env, clear=False
            ), mock.patch.object(notify, "kick_core_dispatch"), \
                    mock.patch.object(notify, "kick_integrations"):
                self.assertEqual(notify.main(), 0)
            self.assertEqual(calls, [])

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
            with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.dict(
                os.environ, env, clear=False
            ):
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


class ApiErrorRedactTest(unittest.TestCase):
    """HTTP-ошибка GitHub: тело ответа и сырые исключения не утекают в stderr.

    err_body — тело ответа GitHub, который мог отражать untrusted-данные
    (issue, комментарии). Остальной notify redact'ит detail — здесь то же
    правило, иначе непоследовательность: секрет (например, значение GH_TOKEN),
    отражённый в ошибке API, попадал бы в stderr в открытом виде.
    """

    # Сентинелы собираются в runtime из частей: gitleaks сканирует added
    # lines, секрет-подобных литералов в фикстурах быть не должно. redact
    # матчит значения env *_TOKEN/_KEY/_SECRET — как для реального GH_TOKEN.
    TOKEN_LIKE = "ghp_" + "x" * 36
    SK_LIKE = "sk-" + "a" * 20

    def test_http_error_body_with_secret_is_redacted(self) -> None:
        """Тело с отражённым значением токена печатается без сырого значения."""
        body = json.dumps({"message": f"bad credential {self.TOKEN_LIKE} {self.SK_LIKE}"})
        error = urllib.error.HTTPError(
            "https://api.github.com/x", 422, "Unprocessable Entity", {}, io.BytesIO(body.encode())
        )
        env = {
            "GH_TOKEN": self.TOKEN_LIKE,
            "MODEL_API_KEY": self.SK_LIKE,
        }
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with mock.patch.dict(os.environ, env, clear=False):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    self.assertIsNone(notify.api("GET", "/repos/o/x", "t"))
        stderr = fake_err.getvalue()
        self.assertIn("[notify] api GET /repos/o/x failed: 422", stderr)
        self.assertIn("***", stderr)
        self.assertNotIn(self.TOKEN_LIKE, stderr)
        self.assertNotIn(self.SK_LIKE, stderr)

    def test_http_error_body_without_secrets_is_printed_as_is(self) -> None:
        """Чистое тело не искажается: прежний вывод сохраняется."""
        body = json.dumps({"message": "Resource not accessible by integration"})
        error = urllib.error.HTTPError(
            "https://api.github.com/x", 403, "Forbidden", {}, io.BytesIO(body.encode())
        )
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with mock.patch.dict(os.environ, {"GH_TOKEN": "x" * 12}, clear=False):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    self.assertIsNone(notify.api("GET", "/repos/o/x", "t"))
        stderr = fake_err.getvalue()
        self.assertIn("[notify] api GET /repos/o/x failed: 403", stderr)
        self.assertIn("Resource not accessible by integration", stderr)

    def test_generic_exception_in_api_is_redacted(self) -> None:
        """Сырое {exc} из api() тоже проходит через redact."""
        error = urllib.error.URLError(f"credential {self.TOKEN_LIKE} rejected")
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with mock.patch.dict(os.environ, {"GH_TOKEN": self.TOKEN_LIKE}, clear=False):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    self.assertIsNone(notify.api("GET", "/repos/o/x", "t"))
        stderr = fake_err.getvalue()
        self.assertIn("[notify] api GET /repos/o/x error:", stderr)
        self.assertNotIn(self.TOKEN_LIKE, stderr)


class GitleaksFeedbackTest(unittest.TestCase):
    """Провал агента: gitleaks-находки видны следующему прогону, без секретов.

    Отчёт out/gitleaks.json уезжает артефактом harness-output; notify читает
    его из artifact-каталога и кладёт в state только {rule,file,line}.
    """

    # Sentinel собирается в runtime из частей: этот же PR запрещает
    # секрет-подобные литералы в фикстурах (gitleaks сканирует added lines),
    # поэтому полной строки в исходнике нет.
    SECRET = "-".join(["nvapi", "SENTINEL", "must", "never", "appear", "in", "state"])

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.artifact = self.root / "artifact"
        self.artifact.mkdir()
        self.event_path = self.root / "event.json"
        self.event_path.write_text(
            json.dumps(
                {
                    "workflow_run": {
                        "id": 345,
                        "name": "agent sandbox issue-10",
                        "conclusion": "failure",
                        "html_url": "https://example.test/run",
                        "repository": {"full_name": "o/harness-work"},
                    }
                }
            ),
            encoding="utf-8",
        )

    def write_report(self, payload: object) -> None:
        (self.artifact / "gitleaks.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    def run_notify(
        self, state_comment: str | None = None
    ) -> list[tuple[str, str, dict | None]]:
        """Прогон notify; state_comment — прошлый state-комментарий (update поверх)."""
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
                "body": state_comment
                if state_comment is not None
                else (
                    "text\n\n" + notify.STATE_MARKER
                    + "\n```json\n{\"iteration\":1,\"finished\":false}\n```\n"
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
            "ARTIFACT_DIR": str(self.artifact),
            "GITHUB_EVENT_PATH": str(self.event_path),
            "HARNESS_BOT_LOGIN": BOT,
            "INTEGRATIONS_REPO": "",
        }
        with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.dict(
            os.environ, env, clear=False
        ):
            self.assertEqual(notify.main(), 0)
        return calls

    @staticmethod
    def body_of(calls, comment_id: int) -> str:
        return next(
            str(d.get("body"))
            for m, p, d in calls
            if m == "PATCH" and p.endswith(f"/issues/comments/{comment_id}")
        )

    def test_finding_lands_in_state_and_detail_without_secret(self) -> None:
        self.write_report(
            [
                {
                    "RuleID": "generic-api-key",
                    "File": "tests/unit/test_redaction.py",
                    "StartLine": 3408,
                    "EndLine": 3408,
                    "Match": f"x-api-key: {self.SECRET}",
                    "Secret": self.SECRET,
                }
            ]
        )
        calls = self.run_notify()

        state = self.body_of(calls, 10)
        self.assertIn('"gitleaks"', state)
        self.assertIn('"rule": "generic-api-key"', state)
        self.assertIn('"file": "tests/unit/test_redaction.py"', state)
        self.assertIn('"line": 3408', state)
        self.assertNotIn("Match", state)
        self.assertNotIn("Secret", state)

        progress = self.body_of(calls, 9)
        self.assertIn(
            "gitleaks: generic-api-key tests/unit/test_redaction.py:3408", progress
        )

        # Ни в state, ни в progress, ни в прочих вызовах нет значения секрета.
        serialized = json.dumps(calls, ensure_ascii=False)
        self.assertNotIn(self.SECRET, serialized)

    def test_report_without_usable_findings_writes_empty_field(self) -> None:
        """Пустой список пишется всегда: иначе старые находки не очищаются."""
        cases = {
            "missing": None,
            "empty": [],
            "error-object": {"error": "gitleaks binary not runnable"},
            "null": None,
        }
        for name, payload in cases.items():
            with self.subTest(case=name):
                report = self.artifact / "gitleaks.json"
                if report.exists():
                    report.unlink()
                if name != "missing":
                    self.write_report(payload)
                calls = self.run_notify()
                state = self.body_of(calls, 10)
                self.assertIn('"gitleaks": []', state)
                self.assertNotIn("gitleaks:", self.body_of(calls, 9))

    def test_broken_report_does_not_crash_notify(self) -> None:
        (self.artifact / "gitleaks.json").write_text("{not json", encoding="utf-8")
        calls = self.run_notify()
        state = self.body_of(calls, 10)
        self.assertIn('"gitleaks": []', state)
        # Штатный failure-путь отработал: run_id записан.
        self.assertIn('"run_id": "345"', state)

    def test_non_utf8_report_is_ignored(self) -> None:
        (self.artifact / "gitleaks.json").write_bytes(b"\xff\xfe\x00garbage")
        calls = self.run_notify()
        state = self.body_of(calls, 10)
        self.assertIn('"gitleaks": []', state)
        self.assertIn('"run_id": "345"', state)

    def test_findings_then_clean_run_clears_stale_state(self) -> None:
        """Провал с находками -> следующий прогон без находок: state очищен.

        update_state делает update поверх прошлого состояния, поэтому
        отсутствие ключа (старое поведение) оставляло находки навсегда.
        """
        self.write_report(
            [{"RuleID": "generic-api-key", "File": "a.py", "StartLine": 7}]
        )
        first = self.run_notify()
        previous = self.body_of(first, 10)
        self.assertIn('"file": "a.py"', previous)

        (self.artifact / "gitleaks.json").unlink()
        # Второй прогон видит state, записанный первым.
        second = self.run_notify(state_comment=previous)
        state = self.body_of(second, 10)
        self.assertIn('"gitleaks": []', state)
        self.assertNotIn("generic-api-key", state)

    def test_success_run_clears_findings(self) -> None:
        """Успешный прогон тоже чистит находки прошлого провала."""
        event = json.loads(self.event_path.read_text(encoding="utf-8"))
        event["workflow_run"]["conclusion"] = "success"
        self.event_path.write_text(json.dumps(event), encoding="utf-8")
        previous = (
            "text\n\n" + notify.STATE_MARKER + "\n```json\n"
            + json.dumps(
                {
                    "iteration": 1,
                    "finished": False,
                    "gitleaks": [{"rule": "generic-api-key", "file": "a.py", "line": 7}],
                }
            )
            + "\n```\n"
        )
        state = self.body_of(self.run_notify(state_comment=previous), 10)
        self.assertIn('"gitleaks": []', state)
        self.assertNotIn("generic-api-key", state)

    def test_state_list_is_capped(self) -> None:
        """Список в state ограничен: огромный отчёт не раздувает комментарий."""
        total = notify.GITLEAKS_STATE_LIMIT + 5
        self.write_report(
            [
                {"RuleID": "generic-api-key", "File": f"f{i}.py", "StartLine": i}
                for i in range(total)
            ]
        )
        state = self.body_of(self.run_notify(), 10)
        last = notify.GITLEAKS_STATE_LIMIT - 1
        self.assertIn(f'"file": "f{last}.py"', state)
        self.assertNotIn(f'"file": "f{last + 1}.py"', state)

    def test_detail_caps_list_and_counts_rest(self) -> None:
        total = notify.GITLEAKS_DETAIL_LIMIT + 2
        self.write_report(
            [
                {"RuleID": f"r{i}", "File": f"f{i}.py", "StartLine": i}
                for i in range(total)
            ]
        )
        progress = self.body_of(self.run_notify(), 9)
        self.assertIn("+2 more", progress)
        self.assertNotIn(f"r{notify.GITLEAKS_DETAIL_LIMIT} ", progress)

    def test_env_secret_in_file_is_redacted(self) -> None:
        """File из отчёта проходит redact: секрет в пути не утекает в state."""
        # Собирается в runtime: секрет-подобные литералы в фикстурах запрещены.
        env_secret = "-".join(["sentinel", "env", "secret", "0123456789"])
        self.write_report(
            [
                {
                    "RuleID": "generic-api-key",
                    "File": f"tests/{env_secret}.py",
                    "StartLine": 3,
                }
            ]
        )
        with mock.patch.dict(os.environ, {"HARNESS_TEST_TOKEN": env_secret}):
            calls = self.run_notify()
        serialized = json.dumps(calls, ensure_ascii=False)
        self.assertNotIn(env_secret, serialized)
        self.assertIn('"file": "tests/***.py"', self.body_of(calls, 10))
        self.assertIn("tests/***.py:3", self.body_of(calls, 9))

    def test_bool_start_line_is_not_int(self) -> None:
        self.write_report(
            [{"RuleID": "generic-api-key", "File": "a.py", "StartLine": True}]
        )
        state = self.body_of(self.run_notify(), 10)
        self.assertIn('"line": null', state)

    def test_huge_start_line_is_capped(self) -> None:
        """Огромный int в StartLine не раздувает state выше лимита GitHub 65k."""
        huge = 10**4000
        self.write_report(
            [
                {"RuleID": "generic-api-key", "File": "a.py", "StartLine": huge},
                {"RuleID": "generic-api-key", "File": "b.py", "StartLine": -5},
                {
                    "RuleID": "generic-api-key",
                    "File": "c.py",
                    "StartLine": notify.GITLEAKS_LINE_MAX,
                },
            ]
        )
        calls = self.run_notify()
        state = self.body_of(calls, 10)
        self.assertEqual(state.count('"line": null'), 2)
        self.assertIn(f'"line": {notify.GITLEAKS_LINE_MAX}', state)
        self.assertNotIn("1" + "0" * 99, state)
        self.assertLess(len(state), 65000)

    def test_overlong_int_report_does_not_crash(self) -> None:
        """Число длиннее лимита парсера int: отчёт игнорируется, notify жив."""
        raw = (
            '[{"RuleID": "generic-api-key", "File": "a.py", "StartLine": '
            + "9" * 5000
            + "}]"
        )
        (self.artifact / "gitleaks.json").write_text(raw, encoding="utf-8")
        calls = self.run_notify()
        state = self.body_of(calls, 10)
        self.assertIn('"gitleaks": []', state)
        self.assertIn('"run_id": "345"', state)

    def test_non_dict_entries_are_ignored(self) -> None:
        self.write_report(
            [
                "junk",
                {"RuleID": "", "File": "", "StartLine": 1},
                {"RuleID": "generic-api-key", "File": "a.py", "StartLine": "7"},
            ]
        )
        calls = self.run_notify()
        state = self.body_of(calls, 10)
        self.assertIn('"rule": "generic-api-key"', state)
        self.assertIn('"line": null', state)


class HandlerErrorRedactTest(unittest.TestCase):
    """Fatal-хендлер main() и error-хендлер integrations_dispatch: секрет -> ***.

    Мутационный аудит: снятие redact из этих двух except-веток выживало весь
    test_notify. Сентинелы собираются в runtime из частей (gitleaks сканирует
    added lines), а redact матчит значения env *_TOKEN/_KEY/_SECRET.
    """

    TOKEN_LIKE = "ghp_" + "f" * 36

    def test_fatal_handler_redacts_secret_on_stderr(self) -> None:
        """Исключение из _main() с секретом в тексте: в stderr ***, без секрета."""
        boom = RuntimeError(f"boom secret={self.TOKEN_LIKE}")
        with mock.patch.object(notify, "_main", side_effect=boom), mock.patch.object(
            notify, "kick_core_dispatch"
        ), mock.patch.dict(
            os.environ, {"GH_TOKEN": self.TOKEN_LIKE}, clear=True
        ), mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
            self.assertEqual(notify.main(), 0)
        stderr = fake_err.getvalue()
        self.assertIn("[notify] fatal: RuntimeError: boom secret=", stderr)
        self.assertIn("***", stderr)
        self.assertNotIn(self.TOKEN_LIKE, stderr)

    def test_integrations_dispatch_error_redacts_secret_on_stderr(self) -> None:
        """Сетевая ошибка dispatch с секретом: в stderr ***, без секрета."""
        error = urllib.error.URLError(f"credential {self.TOKEN_LIKE} rejected")
        with mock.patch("urllib.request.urlopen", side_effect=error), mock.patch.dict(
            os.environ, {"INTEGRATIONS_GH_TOKEN": self.TOKEN_LIKE}, clear=False
        ), mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
            self.assertFalse(
                notify.integrations_dispatch(
                    "o/fah-connection", "t", {"event_type": notify.INTEGRATIONS_EVENT_TYPE}
                )
            )
        stderr = fake_err.getvalue()
        self.assertIn("[notify] integrations dispatch error:", stderr)
        self.assertIn("***", stderr)
        self.assertNotIn(self.TOKEN_LIKE, stderr)


class AgentStateMergeTest(unittest.TestCase):
    """harness-state.json из артефакта не затирается дефолтами notify."""

    # Секрет собирается в runtime: в исходнике фикстуры литерала нет.
    SECRET = "-".join(["nvapi", "STATE", "SENTINEL", "must", "not", "leak", "now"])

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.artifact = self.root / "artifact"
        self.artifact.mkdir()
        self.event_path = self.root / "event.json"
        self.event_path.write_text(
            json.dumps(
                {
                    "workflow_run": {
                        "id": 777,
                        "name": "agent sandbox issue-10",
                        "conclusion": "success",
                        "html_url": "https://example.test/run",
                        "repository": {"full_name": "o/harness-work"},
                    }
                }
            ),
            encoding="utf-8",
        )
        (self.artifact / "meta.json").write_text(
            json.dumps(
                {
                    "target": "sandbox",
                    "issue": 10,
                    "status": "success",
                    "route": "r",
                    "model": "m",
                }
            ),
            encoding="utf-8",
        )

    def state_path(self) -> Path:
        return self.artifact / "harness-state.json"

    def run_notify(self) -> list[tuple[str, str, dict | None]]:
        calls: list[tuple[str, str, dict | None]] = []
        existing = [
            {
                "id": 10,
                "user": {"login": BOT},
                "body": (
                    "text\n\n" + notify.STATE_MARKER
                    + "\n```json\n{\"iteration\": 1, \"finished\": false}\n```\n"
                ),
            }
        ]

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
            "ARTIFACT_DIR": str(self.artifact),
            "GITHUB_EVENT_PATH": str(self.event_path),
            "HARNESS_BOT_LOGIN": BOT,
            "INTEGRATIONS_REPO": "",
        }
        with mock.patch.object(notify, "api", side_effect=fake_api), mock.patch.dict(
            os.environ, env, clear=False
        ), mock.patch.object(notify, "kick_core_dispatch"):
            self.assertEqual(notify.main(), 0)
        return calls

    @staticmethod
    def state_body(calls) -> str:
        return next(
            str(d.get("body"))
            for m, p, d in calls
            if m == "PATCH" and p.endswith("/issues/comments/10")
        )

    def test_agent_finished_true_not_overwritten(self) -> None:
        self.state_path().write_text(
            json.dumps(
                {
                    "iteration": 2,
                    "finished": True,
                    "plan": ["a", "b"],
                    "summary": "agent done",
                    "next": "none",
                }
            ),
            encoding="utf-8",
        )
        body = self.state_body(self.run_notify())
        self.assertIn('"finished": true', body)
        self.assertIn('"iteration": 2', body)
        self.assertIn('"summary": "agent done"', body)
        self.assertIn('"next": "none"', body)
        self.assertIn('"plan": [', body)
        # ledger notify сохраняется.
        self.assertIn('"run_id": "777"', body)

    def test_missing_state_keeps_current_behavior(self) -> None:
        body = self.state_body(self.run_notify())
        self.assertIn('"finished": false', body)
        self.assertIn('"run_id": "777"', body)
        self.assertNotIn('"next": "none"', body)

    def test_broken_state_does_not_crash_notify(self) -> None:
        for raw in (b"{not json", b"[1, 2, 3]", b"\xff\xfe"):
            with self.subTest(raw=raw):
                self.state_path().write_bytes(raw)
                body = self.state_body(self.run_notify())
                self.assertIn('"run_id": "777"', body)
                self.assertIn('"finished": false', body)
        self.state_path().unlink()

    def test_secret_inside_state_is_redacted(self) -> None:
        self.state_path().write_text(
            json.dumps(
                {
                    "iteration": 1,
                    "finished": True,
                    "summary": f"token {self.SECRET}",
                    "plan": [f"step {self.SECRET}"],
                }
            ),
            encoding="utf-8",
        )
        calls = self.run_notify()
        body = self.state_body(calls)
        self.assertNotIn(self.SECRET, body)
        self.assertIn("***", body)
        self.assertIn('"finished": true', body)

    def test_nested_out_state_also_merged(self) -> None:
        """Раскладка artifact/out/harness-state.json тоже читается."""
        nested = self.artifact / "out"
        nested.mkdir()
        (nested / "harness-state.json").write_text(
            json.dumps({"finished": True, "summary": "nested"}), encoding="utf-8"
        )
        body = self.state_body(self.run_notify())
        self.assertIn('"finished": true', body)
        self.assertIn('"summary": "nested"', body)


if __name__ == "__main__":
    unittest.main()
