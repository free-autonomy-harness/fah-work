from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fetch_issue  # noqa: E402
from issue_summary import SUMMARY_END, SUMMARY_START  # noqa: E402


class FetchIssueTest(unittest.TestCase):
    def test_known_models_uses_exact_chain_ids(self) -> None:
        text = fetch_issue.known_models()
        # Все модели из scripts/model_chain.json обязаны быть в списке
        # (единственный источник — сам chain).
        chain = json.loads(
            (Path(fetch_issue.__file__).with_name("model_chain.json")).read_text(encoding="utf-8")
        )
        for route in chain:
            self.assertIn(route["model"], text, route["name"])
        self.assertIn("nvidia/nemotron-3-ultra-550b-a55b", text)
        for retired in (
            "subq-savant-1.4",
            "thinkingmachines/inkling-2-small",
            "z-ai/glm-5.3-flash",
            "minimaxai/minimax-m3.1-flash",
            "mistral-large-4",
            "moonshotai/kimi-k3.1-pro",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
        ):
            self.assertNotIn(retired, text)

    def test_verify_checks_renders_commands(self) -> None:
        text = fetch_issue.verify_checks(
            json.dumps([{"name": "readme-exists", "run": "test -s README.md"}])
        )
        self.assertIn("readme-exists", text)
        self.assertIn("test -s README.md", text)
        self.assertIn("проверок в манифесте нет", fetch_issue.verify_checks(""))

    def test_verify_checks_dict_payload_adds_node_app_hints(self) -> None:
        """Живой баг lab issue-16: агент не знал про node-app требования."""
        payload = json.dumps(
            {
                "checks": [{"name": "readme-exists", "run": "test -s README.md"}],
                "profiles": ["node-app"],
            }
        )
        text = fetch_issue.verify_checks(payload)
        self.assertIn("readme-exists", text)
        self.assertIn("Профиль `node-app`", text)
        self.assertIn("@vitest/coverage-v8", text)
        self.assertIn("@playwright/test", text)
        self.assertIn("package-lock.json", text)

    def test_verify_checks_legacy_node_vite_profile_keeps_hints(self) -> None:
        """Историческое имя профиля `node-vite` — тот же node-app."""
        payload = json.dumps(
            {
                "checks": [{"name": "readme-exists", "run": "test -s README.md"}],
                "profiles": ["node-vite"],
            }
        )
        text = fetch_issue.verify_checks(payload)
        self.assertIn("Профиль `node-app`", text)
        self.assertIn("@vitest/coverage-v8", text)

    def test_verify_checks_static_site_profile_hint(self) -> None:
        """Статический сайт: npm ci не требуется (профиль static-site)."""
        payload = json.dumps({"checks": [], "profiles": ["static-site"]})
        text = fetch_issue.verify_checks(payload)
        self.assertNotIn("проверок в манифесте нет", text)
        self.assertIn("Профиль `static-site`", text)
        self.assertIn("npm ci` НЕ требуется", text)
        self.assertNotIn("@vitest/coverage-v8", text)

    def test_verify_checks_profile_only_payload_still_renders_hints(self) -> None:
        """Профиль без явных команд не должен прятать свои требования."""
        payload = json.dumps({"checks": [], "profiles": ["node-app"]})
        text = fetch_issue.verify_checks(payload)
        self.assertNotIn("проверок в манифесте нет", text)
        self.assertIn("Профиль `node-app`", text)
        self.assertIn("@vitest/coverage-v8", text)

    def test_verify_checks_unknown_profile_ignored(self) -> None:
        payload = json.dumps({"checks": [], "profiles": ["unknown-x"]})
        self.assertIn("проверок в манифесте нет", fetch_issue.verify_checks(payload))

    def test_verify_checks_list_payload_still_supported(self) -> None:
        text = fetch_issue.verify_checks(
            json.dumps([{"name": "unit", "run": "pytest"}])
        )
        self.assertIn("pytest", text)
        self.assertNotIn("Профиль", text)

    def test_memory_disabled_does_not_read_snapshot(self) -> None:
        env = {
            "HARNESS_MEMORY_ENABLED": "false",
            "HARNESS_MEMORY_SHADOW": "false",
            "HARNESS_MEMORY_PLAYBOOK": "false",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            with mock.patch.object(fetch_issue.structured_memory, "load_snapshot") as loader:
                section, report = fetch_issue.memory_context(
                    target="sandbox", issue=10, title="Task", body="Body"
                )
        loader.assert_not_called()
        self.assertEqual(section, "")
        self.assertFalse(report["enabled"])
        self.assertFalse(report["playbook"])

    def test_memory_enabled_and_shadow_use_same_retrieval(self) -> None:
        lesson = {
            "id": "pages-source-only",
            "target": "sandbox",
            "task_type": "general",
            "language": "",
            "symptom": "Production Loading after Vite deploy",
            "cause": "Source index published instead of dist",
            "action": "Verify production HTML and browser before merge",
            "verify_evidence": "Source fixture failed and built fixture passed",
            "source_run": "run-1",
            "source_issue": 10,
            "created_at": "2026-12-02T00:00:00Z",
            "status": "published",
        }
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "memory.json"
            snapshot.write_text(json.dumps({"version": "v1", "lessons": [lesson]}))
            env = {
                "HARNESS_MEMORY_ENABLED": "true",
                "HARNESS_MEMORY_PLAYBOOK": "false",
                "HARNESS_MEMORY_SNAPSHOT": str(snapshot),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                section, report = fetch_issue.memory_context(
                    target="sandbox", issue=11, title="Vite production Loading", body="dist"
                )
            self.assertIn("pages-source-only", section)
            self.assertEqual(report["lesson_ids"], ["pages-source-only"])
            with mock.patch.dict(
                os.environ,
                {
                    "HARNESS_MEMORY_ENABLED": "false",
                    "HARNESS_MEMORY_SHADOW": "true",
                    "HARNESS_MEMORY_PLAYBOOK": "false",
                    "HARNESS_MEMORY_SNAPSHOT": str(snapshot),
                },
                clear=False,
            ):
                shadow, shadow_report = fetch_issue.memory_context(
                    target="sandbox", issue=11, title="Vite production Loading", body="dist"
                )
            self.assertEqual(shadow, "")
            self.assertEqual(shadow_report["lesson_ids"], ["pages-source-only"])

    def test_memory_full_gives_playbook_and_lessons(self) -> None:
        """full = playbook + retrieved: обе секции, полный и валидный отчёт."""
        lesson = {
            "id": "pages-source-only",
            "target": "sandbox",
            "task_type": "general",
            "language": "",
            "symptom": "Production Loading after Vite deploy",
            "cause": "Source index published instead of dist",
            "action": "Verify production HTML and browser before merge",
            "verify_evidence": "Source fixture failed and built fixture passed",
            "source_run": "run-1",
            "source_issue": 10,
            "created_at": "2026-12-02T00:00:00Z",
            "status": "published",
        }
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "snapshot.json"
            snapshot.write_text(json.dumps({"version": "v1", "lessons": [lesson]}))
            env = {
                "HARNESS_MEMORY_MODE": "full",
                "HARNESS_MEMORY_ENABLED": "true",
                "HARNESS_MEMORY_SHADOW": "false",
                "HARNESS_MEMORY_PLAYBOOK": "true",
                "HARNESS_MEMORY_STRICT": "true",
                "HARNESS_MEMORY_SNAPSHOT": str(snapshot),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                section, report = fetch_issue.memory_context(
                    target="sandbox",
                    issue=11,
                    title="Vite production Loading",
                    body="dist",
                )
        self.assertIn("## Playbook (общие правила работы)", section)
        self.assertIn("## Structured memory (reference only)", section)
        self.assertIn("pages-source-only", section)
        self.assertTrue(report["enabled"])
        self.assertFalse(report["shadow"])
        self.assertTrue(report["playbook"])
        self.assertEqual(report["lesson_ids"], ["pages-source-only"])
        self.assertTrue(report["playbook_sha256"])
        self.assertTrue(report["snapshot_sha256"])
        self.assertIsNone(report["error"])

    def test_render_replaces_all_placeholders(self) -> None:
        text = fetch_issue.render(
            "A={{A}} B={{B}}", {"A": "x", "B": "y"}
        )
        self.assertEqual(text, "A=x B=y")

    def test_prompt_template_has_no_hardcoded_iteration_limit(self) -> None:
        """Живой баг аудита CAPABILITIES: шаблон показывал агенту «/ 7» при
        реальном лимите 30 (MAX_ITERATIONS) — агент мог завершиться раньше."""
        template = (SCRIPTS / "prompt.md").read_text(encoding="utf-8")
        self.assertNotIn("/ 7", template)
        self.assertIn("{{MAX_ITERATIONS}}", template)
        with mock.patch.dict(os.environ, {"HARNESS_MAX_CONTINUES_PER_ISSUE": "30"}):
            rendered = fetch_issue.render(
                template, {"ITERATION": 2, "MAX_ITERATIONS": os.environ["HARNESS_MAX_CONTINUES_PER_ISSUE"]}
            )
        self.assertIn("Iteration: 2 / 30", rendered)

    def test_load_state_reads_latest_marker(self) -> None:
        calls: list[str] = []

        def fake_get(path: str, token: str) -> dict:
            calls.append(path)
            if path.endswith("/comments?per_page=100&page=1"):
                return [
                    {
                        "user": {"login": "free-autonomy-harness-bot[bot]"},
                        "body": fetch_issue.STATE_MARKER
                        + "\n```json\n"
                        + json.dumps({"iteration": 1, "finished": False})
                        + "\n```\n",
                    },
                    {
                        "user": {"login": "attacker"},
                        "body": fetch_issue.STATE_MARKER
                        + "\n```json\n"
                        + json.dumps({"iteration": 99, "finished": True})
                        + "\n```\n",
                    },
                ]
            return {}

        with mock.patch.object(fetch_issue, "api_get", fake_get):
            state = fetch_issue.load_state(
                "token",
                "org/harness-core",
                3,
                bot_login="free-autonomy-harness-bot[bot]",
            )
        self.assertEqual(state, {"iteration": 1, "finished": False})
        self.assertEqual(
            calls, ["/repos/org/harness-core/issues/3/comments?per_page=100&page=1"]
        )


def summary_block(inner: str = "## Harness: текущее состояние\n- Продолжение: **3**") -> str:
    return f"{SUMMARY_START}\n{inner}\n{SUMMARY_END}"


class FetchIssueSummaryBlockTest(unittest.TestCase):
    """Сводка прошлого прогона (harness-summary в теле issue) не попадает
    в `## Task` prompt'а: это состояние прогона, а не постановка задачи."""

    def run_main(
        self, body: str, tmp: Path, extra_env: dict[str, str] | None = None
    ) -> tuple[int, str, Path]:
        template = tmp / "prompt.md"
        template.write_text(
            "TITLE={{TITLE}}\nBODY={{BODY}}\nMEMORY={{MEMORY_SECTION}}\n",
            encoding="utf-8",
        )
        out_dir = tmp / "out"
        issue = {"number": 7, "title": "Задача", "body": body, "labels": []}

        def fake_get(path: str, token: str) -> dict:
            if path.endswith("/issues/7"):
                return issue
            if path.endswith("/comments?per_page=100&page=1"):
                return []
            return {}

        env = {
            "GH_TOKEN": "t",
            "HARNESS_MEMORY_ENABLED": "false",
            "HARNESS_MEMORY_SHADOW": "false",
            "HARNESS_MEMORY_PLAYBOOK": "false",
            "HARNESS_BOT_LOGIN": "free-autonomy-harness-bot[bot]",
        }
        env.update(extra_env or {})
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
            fetch_issue, "api_get", fake_get
        ), contextlib.redirect_stderr(stderr):
            code = fetch_issue.main(
                [
                    "--repo", "org/harness-core",
                    "--issue", "7",
                    "--target", "sandbox",
                    "--base-sha", "abc",
                    "--template", str(template),
                    "--out-dir", str(out_dir),
                ]
            )
        return code, stderr.getvalue(), out_dir

    def test_prompt_excludes_closed_summary_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, _, out_dir = self.run_main(
                "Сделай X.\n\n" + summary_block("- Следующий шаг: продолжить"),
                Path(tmp),
            )
            self.assertEqual(code, 0)
            prompt = (out_dir / "prompt.txt").read_text(encoding="utf-8")
            self.assertIn("Сделай X.", prompt)
            self.assertNotIn("harness-summary", prompt)
            self.assertNotIn("Продолжение", prompt)
            self.assertNotIn("Следующий шаг", prompt)
            # issue.json — сырое тело: core (ab_report) вырезает сводку сам.
            issue_json = json.loads((out_dir / "issue.json").read_text(encoding="utf-8"))
            self.assertIn(SUMMARY_START, issue_json["body"])

    def test_prompt_excludes_unclosed_summary_block(self) -> None:
        body = "Сделай X.\n\n" + SUMMARY_START + "\n- Продолжение: **4**\n"
        with tempfile.TemporaryDirectory() as tmp:
            code, _, out_dir = self.run_main(body, Path(tmp))
            self.assertEqual(code, 0)
            prompt = (out_dir / "prompt.txt").read_text(encoding="utf-8")
            self.assertIn("Сделай X.", prompt)
            self.assertNotIn("Продолжение", prompt)

    def test_body_only_summary_fails_loud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, err, out_dir = self.run_main(
                summary_block() + "\n", Path(tmp)
            )
            self.assertEqual(code, 1)
            self.assertIn("harness-summary", err)
            self.assertIn("org/harness-core#7", err)
            self.assertFalse((out_dir / "prompt.txt").exists())

    def test_memory_retrieval_gets_clean_body(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(fetch_issue, "memory_context") as memory:
                memory.return_value = ("", {"enabled": False})
                code, _, _ = self.run_main(
                    "Сделай X.\n\n" + summary_block(), Path(tmp)
                )
            self.assertEqual(code, 0)
            self.assertEqual(memory.call_args.kwargs["body"], "Сделай X.")

    def test_main_writes_features_json_with_actual_flags(self) -> None:
        """features.json фиксирует фактические флаги arm'а, а не подписи inputs."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            playbook = root / "playbook.md"
            playbook.write_text("- Проверяй каждый пункт Done when.\n", encoding="utf-8")
            snapshot = root / "snapshot.json"
            snapshot.write_text(json.dumps({"version": "v1", "lessons": []}))
            code, err, out_dir = self.run_main(
                "Сделай X.",
                root,
                {
                    "HARNESS_MEMORY_MODE": "full",
                    "HARNESS_MEMORY_ENABLED": "true",
                    "HARNESS_MEMORY_SHADOW": "false",
                    "HARNESS_MEMORY_PLAYBOOK": "true",
                    "HARNESS_MEMORY_STRICT": "true",
                    "HARNESS_MEMORY_PLAYBOOK_PATH": str(playbook),
                    "HARNESS_MEMORY_SNAPSHOT": str(snapshot),
                    "EN_PROMPT_RU_RESPONSE": "0",
                    "HARNESS_COMPLEXITY_GRADING": "1",
                },
            )
            self.assertEqual(code, 0, err)
            features = json.loads(
                (out_dir / "features.json").read_text(encoding="utf-8")
            )
        self.assertEqual(
            features,
            {
                "memory_mode": "full",
                "memory": {
                    "enabled": True,
                    "shadow": False,
                    "playbook": True,
                    "strict": True,
                },
                "en_prompt_ru_response": False,
                "complexity_grading": True,
            },
        )

    def test_main_memory_json_reports_full_arm(self) -> None:
        """memory.json full-прогона: обе секции загружены, ошибок нет."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            playbook = root / "playbook.md"
            playbook.write_text("- Проверяй каждый пункт Done when.\n", encoding="utf-8")
            snapshot = root / "snapshot.json"
            snapshot.write_text(json.dumps({"version": "v1", "lessons": []}))
            code, err, out_dir = self.run_main(
                "Сделай X.",
                root,
                {
                    "HARNESS_MEMORY_MODE": "full",
                    "HARNESS_MEMORY_ENABLED": "true",
                    "HARNESS_MEMORY_SHADOW": "false",
                    "HARNESS_MEMORY_PLAYBOOK": "true",
                    "HARNESS_MEMORY_STRICT": "true",
                    "HARNESS_MEMORY_PLAYBOOK_PATH": str(playbook),
                    "HARNESS_MEMORY_SNAPSHOT": str(snapshot),
                },
            )
            self.assertEqual(code, 0, err)
            report = json.loads(
                (out_dir / "memory.json").read_text(encoding="utf-8")
            )
            prompt = (out_dir / "prompt.txt").read_text(encoding="utf-8")
        self.assertTrue(report["enabled"])
        self.assertFalse(report["shadow"])
        self.assertTrue(report["playbook"])
        self.assertTrue(report["playbook_sha256"])
        self.assertTrue(report["snapshot_sha256"])
        self.assertIsNone(report["error"])
        self.assertIn("## Playbook (общие правила работы)", prompt)
        self.assertIn("## Structured memory (reference only)", prompt)

    def test_invalid_repo_rejected_before_api_call(self) -> None:
        """Невалидный --repo (path/query/fragment injection) отклоняется до api_get (exit 1)."""
        bad_repos = (
            "owner/..",
            "../repo",
            "./repo",
            "owner/.",
            "owner/a..b",
            "a..b/repo",
            "owner/repo?foo=bar",
            "owner/repo#frag",
            "just-repo",
            "",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / "prompt.md"
            template.write_text("TITLE={{TITLE}}\n", encoding="utf-8")
            out_dir = root / "out"
            for bad in bad_repos:
                with self.subTest(repo=bad):
                    stderr = io.StringIO()
                    with mock.patch.dict(
                        os.environ, {"GH_TOKEN": "t"}, clear=False
                    ), mock.patch.object(
                        fetch_issue, "api_get"
                    ) as api_get_mock, contextlib.redirect_stderr(stderr):
                        code = fetch_issue.main(
                            [
                                "--repo", bad,
                                "--issue", "7",
                                "--target", "sandbox",
                                "--base-sha", "abc",
                                "--template", str(template),
                                "--out-dir", str(out_dir),
                            ]
                        )
                    self.assertEqual(code, 1)
                    self.assertIn("invalid --repo", stderr.getvalue())
                    api_get_mock.assert_not_called()

    def test_stderr_redacts_secrets_in_cli_and_issue_errors(self) -> None:
        """Ошибки CLI/labels/шаблона в stderr проходят через redact().

        Аудит P4 №4: значения args и текст исключений (лейбл issue —
        untrusted-данные) не должны утекать сырыми; канон репо — redact().
        Сентинелы собираются в runtime: gitleaks не должен видеть литерал.
        """
        secret = "ghp_" + "y" * 36
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / "prompt.md"
            template.write_text("TITLE={{TITLE}}\n", encoding="utf-8")
            out_dir = root / "out"
            base_args = [
                "--target", "sandbox",
                "--base-sha", "abc",
                "--template", str(template),
                "--out-dir", str(out_dir),
            ]

            # 1) невалидный --repo со значением секрета в аргументе.
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False), \
                    contextlib.redirect_stderr(stderr):
                code = fetch_issue.main(
                    ["--repo", f"../{secret}", "--issue", "7", *base_args]
                )
            self.assertEqual(code, 1)
            self.assertIn("invalid --repo", stderr.getvalue())
            self.assertIn("***", stderr.getvalue())
            self.assertNotIn(secret, stderr.getvalue())

            # 2) отсутствующий EN-шаблон со значением секрета в пути.
            stderr = io.StringIO()
            with mock.patch.dict(
                os.environ,
                {"GH_TOKEN": secret, "EN_PROMPT_RU_RESPONSE": "1"},
                clear=False,
            ), contextlib.redirect_stderr(stderr):
                code = fetch_issue.main(
                    [
                        "--repo", "org/harness-core",
                        "--issue", "7",
                        *base_args[:4],
                        "--template", str(root / f"{secret}.md"),
                        "--out-dir", str(out_dir),
                    ]
                )
            self.assertEqual(code, 1)
            self.assertIn("EN-шаблон не найден", stderr.getvalue())
            self.assertIn("***", stderr.getvalue())
            self.assertNotIn(secret, stderr.getvalue())

            # 3) битый complexity-лейбл issue (untrusted) со значением секрета.
            def fake_get(path: str, token: str) -> dict:
                if path.endswith("/issues/7"):
                    return {
                        "number": 7,
                        "title": "Задача",
                        "body": "Сделай X.",
                        "labels": [{"name": f"complexity:{secret}"}],
                    }
                return {}

            stderr = io.StringIO()
            with mock.patch.dict(
                os.environ, {"GH_TOKEN": secret, "HARNESS_MEMORY_ENABLED": "false"}, clear=False
            ), mock.patch.object(fetch_issue, "api_get", fake_get), \
                    contextlib.redirect_stderr(stderr):
                code = fetch_issue.main(
                    ["--repo", "org/harness-core", "--issue", "7", *base_args]
                )
            self.assertEqual(code, 1)
            self.assertIn("complexity label must be", stderr.getvalue())
            self.assertIn("***", stderr.getvalue())
            self.assertNotIn(secret, stderr.getvalue())

    def test_double_run_is_stable(self) -> None:
        """Идемпотентность: два прогона на одном теле дают один prompt."""
        body = "Сделай X.\n\n" + summary_block()
        with tempfile.TemporaryDirectory() as tmp:
            first = self.run_main(body, Path(tmp))
            second = self.run_main(body, Path(tmp))
            self.assertEqual(first[0], 0)
            self.assertEqual(second[0], 0)
            self.assertEqual(
                (first[2] / "prompt.txt").read_bytes(),
                (second[2] / "prompt.txt").read_bytes(),
            )


class _CountingBody(io.BytesIO):
    """Тело со счётчиком прочитанных байт (проверка капа чтения)."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.bytes_read = 0

    def read(self, n: int = -1) -> bytes:
        chunk = super().read(n)
        self.bytes_read += len(chunk)
        return chunk


class _FakeResponse:
    """Потоковый ответ: помнит максимальный read() и отдаёт тело порциями."""

    def __init__(self, body: bytes, *, content_length: int | None = None) -> None:
        self._body = io.BytesIO(body)
        self.headers: dict[str, str] = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        self.max_read_request: int | None = None

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            self.max_read_request = -1
        else:
            self.max_read_request = max(self.max_read_request or 0, n)
        return self._body.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FetchIssueHttpCapsRedactTest(unittest.TestCase):
    """P4 аудит: api_get не читает тело без лимита, а HTTP-ошибки/URLError
    и ошибки memory.json идут в сообщение только через redact()."""

    def test_http_error_body_token_redacted_and_bounded(self) -> None:
        secret = "ghp_" + "y" * 36
        stream = _CountingBody(
            json.dumps({"message": f"Bad credentials {secret}"}).encode("utf-8")
        )
        error = urllib.error.HTTPError(
            "https://api.github.com/x", 401, "Unauthorized", {}, stream
        )
        with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False), \
                mock.patch.object(fetch_issue, "_open", side_effect=error):
            with self.assertRaises(fetch_issue.FetchIssueError) as ctx:
                fetch_issue.api_get("/repos/o/r/issues/1", secret)
        message = str(ctx.exception)
        self.assertIn("HTTP 401", message)
        self.assertIn("***", message)
        self.assertNotIn(secret, message)
        self.assertLessEqual(stream.bytes_read, fetch_issue.MAX_HTTP_ERROR_BYTES)

    def test_http_error_huge_body_is_capped_before_redact(self) -> None:
        secret = "ghp_" + "q" * 36
        body = (
            b"a" * 100
            + secret.encode()
            + b"b" * (fetch_issue.MAX_HTTP_ERROR_BYTES * 4)
        )
        stream = _CountingBody(body)
        error = urllib.error.HTTPError(
            "https://api.github.com/x", 500, "Server Error", {}, stream
        )
        with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False), \
                mock.patch.object(fetch_issue, "_open", side_effect=error):
            with self.assertRaises(fetch_issue.FetchIssueError) as ctx:
                fetch_issue.api_get("/repos/o/r/issues/1", secret)
        message = str(ctx.exception)
        self.assertIn("HTTP 500", message)
        self.assertIn("***", message)
        self.assertNotIn(secret, message)
        self.assertLessEqual(stream.bytes_read, fetch_issue.MAX_HTTP_ERROR_BYTES)
        self.assertLessEqual(len(message), 400)

    def test_http_error_secret_at_300_boundary_redacted(self) -> None:
        secret = "ghp_" + "w" * 36
        stream = _CountingBody(("a" * 290 + secret + "tail").encode("utf-8"))
        error = urllib.error.HTTPError(
            "https://api.github.com/x", 502, "Bad Gateway", {}, stream
        )
        with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False), \
                mock.patch.object(fetch_issue, "_open", side_effect=error):
            with self.assertRaises(fetch_issue.FetchIssueError) as ctx:
                fetch_issue.api_get("/repos/o/r/issues/1", secret)
        message = str(ctx.exception)
        self.assertNotIn(secret, message)
        # Срез 300 режет секрет на offset 290: при redact ПОСЛЕ среза в
        # сообщении останется «ghp_wwwwww» без полного секрета и без «***».
        # Поэтому проверяем и маркер, и отсутствие префикса секрета.
        self.assertIn("***", message)
        self.assertNotIn(secret[:12], message)

    def test_urlerror_reason_redacted(self) -> None:
        secret = "ghp_" + "e" * 36
        error = urllib.error.URLError(f"proxy fb {secret}")
        with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False), \
                mock.patch.object(fetch_issue, "_open", side_effect=error):
            with self.assertRaises(fetch_issue.FetchIssueError) as ctx:
                fetch_issue.api_get("/repos/o/r/issues/1", secret)
        message = str(ctx.exception)
        self.assertIn("failed:", message)
        self.assertNotIn(secret, message)
        self.assertIn("***", message)

    def test_invalid_json_redacted(self) -> None:
        secret = "ghp_" + "r" * 36
        resp = _FakeResponse(f'{{"bad": {secret}}}'.encode("utf-8"))
        with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False), \
                mock.patch.object(fetch_issue, "_open", return_value=resp):
            with self.assertRaises(fetch_issue.FetchIssueError) as ctx:
                fetch_issue.api_get("/repos/o/r/issues/1", secret)
        message = str(ctx.exception)
        self.assertIn("invalid JSON", message)
        self.assertNotIn(secret, message)

    def test_response_declared_too_large_fails_closed(self) -> None:
        resp = _FakeResponse(b"{}", content_length=fetch_issue.MAX_HTTP_BODY_BYTES + 1)
        with mock.patch.object(fetch_issue, "_open", return_value=resp):
            with self.assertRaises(fetch_issue.FetchIssueError) as ctx:
                fetch_issue.api_get("/repos/o/r/issues/1", "tok")
        self.assertIn("declares", str(ctx.exception))
        self.assertEqual(resp._body.tell(), 0)

    def test_response_stream_over_cap_fails_closed_without_unbounded_read(self) -> None:
        resp = _FakeResponse(b"x" * (fetch_issue.MAX_HTTP_BODY_BYTES + 1024))
        with mock.patch.object(fetch_issue, "_open", return_value=resp):
            with self.assertRaises(fetch_issue.FetchIssueError) as ctx:
                fetch_issue.api_get("/repos/o/r/issues/1", "tok")
        self.assertIn("exceeds", str(ctx.exception))
        self.assertIsNotNone(resp.max_read_request)
        self.assertGreater(resp.max_read_request, 0)
        self.assertLessEqual(resp.max_read_request, 1 << 20)

    def test_normal_json_response_still_parsed(self) -> None:
        resp = _FakeResponse(json.dumps({"number": 7}).encode("utf-8"))
        with mock.patch.object(fetch_issue, "_open", return_value=resp):
            data = fetch_issue.api_get("/repos/o/r/issues/7", "tok")
        self.assertEqual(data, {"number": 7})

    def test_main_http_error_redacted_exit_1(self) -> None:
        secret = "ghp_" + "m" * 36
        stream = _CountingBody(f"boom {secret}".encode("utf-8"))
        error = urllib.error.HTTPError(
            "https://api.github.com/x", 401, "Unauthorized", {}, stream
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / "prompt.md"
            template.write_text("TITLE={{TITLE}}\n", encoding="utf-8")
            out_dir = root / "out"
            stderr = io.StringIO()
            with mock.patch.dict(
                os.environ,
                {"GH_TOKEN": secret, "HARNESS_MEMORY_ENABLED": "false"},
                clear=False,
            ), mock.patch.object(fetch_issue, "_open", side_effect=error), \
                    contextlib.redirect_stderr(stderr):
                code = fetch_issue.main(
                    [
                        "--repo", "org/harness-core",
                        "--issue", "7",
                        "--target", "sandbox",
                        "--base-sha", "abc",
                        "--template", str(template),
                        "--out-dir", str(out_dir),
                    ]
                )
        err = stderr.getvalue()
        self.assertEqual(code, 1)
        self.assertIn("GitHub API GET", err)
        self.assertNotIn(secret, err)
        self.assertIn("***", err)

    def test_memory_report_error_redacted(self) -> None:
        secret = "ghp_" + "t" * 36
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "snapshot.json"
            snapshot.write_text(json.dumps({"version": "v1", "lessons": []}))
            with mock.patch.dict(
                os.environ,
                {
                    "HARNESS_MEMORY_ENABLED": "true",
                    "HARNESS_MEMORY_SHADOW": "false",
                    "HARNESS_MEMORY_PLAYBOOK": "false",
                    "HARNESS_MEMORY_STRICT": "false",
                    "HARNESS_MEMORY_SNAPSHOT": str(snapshot),
                    "GH_TOKEN": secret,
                },
                clear=False,
            ), mock.patch.object(
                fetch_issue.structured_memory,
                "load_snapshot",
                side_effect=ValueError(f"bad snapshot {secret}"),
            ):
                section, report = fetch_issue.memory_context(
                    target="sandbox", issue=11, title="t", body="b"
                )
        self.assertEqual(section, "")
        self.assertNotIn(secret, str(report["error"]))
        self.assertIn("***", str(report["error"]))


class FetchIssueBoundedLocalReadsTest(unittest.TestCase):
    """Локальные файлы fetch_issue читаются bounded и без симлинков."""

    def test_template_oversize_and_symlink_fail_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = root / "prompt.md"
            at_limit = "A" * fetch_issue.MAX_TEMPLATE_BYTES
            template.write_text(at_limit, encoding="utf-8")
            out_dir = root / "out"
            issue = {"number": 7, "title": "T", "body": "B", "labels": []}

            def fake_get(path: str, token: str) -> dict:
                if path.endswith("/issues/7"):
                    return issue
                return {}

            env = {
                "GH_TOKEN": "t",
                "HARNESS_MEMORY_ENABLED": "false",
                "HARNESS_MEMORY_SHADOW": "false",
                "HARNESS_MEMORY_PLAYBOOK": "false",
            }
            args = [
                "--repo", "org/harness-core", "--issue", "7", "--target", "sandbox",
                "--base-sha", "abc", "--template", str(template),
                "--out-dir", str(out_dir),
            ]
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                fetch_issue, "api_get", fake_get
            ):
                # Ровно на лимите: шаблон читается и prompt пишется.
                self.assertEqual(fetch_issue.main(args), 0)
                self.assertIn(at_limit, (out_dir / "prompt.txt").read_text(encoding="utf-8"))

                # На байт больше: чистый exit 1 через redacted stderr, без traceback.
                template.write_text(at_limit + "A", encoding="utf-8")
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = fetch_issue.main(args)
                self.assertEqual(code, 1)
                self.assertIn("limit is", stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())

                # Симлинк шаблона наружу не разыменовывается.
                (out_dir / "prompt.txt").unlink()
                victim = root / "victim.md"
                victim.write_text("SECRET-VICTIM-CONTENT", encoding="utf-8")
                template.unlink()
                template.symlink_to(victim)
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = fetch_issue.main(args)
                self.assertEqual(code, 1)
                self.assertNotIn("SECRET-VICTIM-CONTENT", stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())
                self.assertFalse((out_dir / "prompt.txt").exists())

    def test_playbook_oversize_and_symlink_not_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            playbook = root / "playbook.md"
            good = "PLAYBOOK OK"
            playbook.write_text(good, encoding="utf-8")
            digest, text = fetch_issue.load_playbook(playbook)
            self.assertEqual(text, good)
            self.assertEqual(len(digest), 64)

            playbook.write_text("A" * (fetch_issue.MAX_PLAYBOOK_BYTES + 1), encoding="utf-8")
            with self.assertRaises(OSError):
                fetch_issue.load_playbook(playbook)

            victim = root / "victim.md"
            victim.write_text(good, encoding="utf-8")
            link = root / "link.md"
            link.symlink_to(victim)
            with self.assertRaises(OSError):
                fetch_issue.load_playbook(link)


if __name__ == "__main__":
    unittest.main()
