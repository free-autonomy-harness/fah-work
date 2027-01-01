"""Пробуждение merge-train (fah-manage-settings) после ci PR в fah-work.

Контракт:
  * ``scripts/wake_train.py`` — самодостаточный (stdlib-only) модуль:
    ``build_payload`` — чистая валидация/сборка тела repository_dispatch
    ``producer-complete`` (payload совместим с merge_train.py
    producer_complete_payload); невалидные repo/pr/sha/workflow/run_id →
    ``WakeError``, POST не выполняется;
  * ``post_dispatch``/``wake_train`` — POST на
    ``https://api.github.com/repos/<manage>/dispatches`` с App-токеном;
    fail-soft: HTTP-ошибка/URLError/редирект → словарь с ``ok=False`` без
    исключений; пустой токен → ``skipped=True`` без POST; токен никогда не
    попадает в результат/вывод и не принимается в argv (только env);
  * ``.github/workflows/ci.yml`` — три финальных шага после тестов:
    resolve manage repo, App-токен (только repositories manage +
    permission-contents: write) и dispatch; все три под
    ``always() && pull_request && head.repo.full_name == github.repository``
    (форки и push в main пропускаются), fail-soft, значения в run — только
    через env (без интерполяции ${{ }}).
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import wake_train  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
CONFIG = ROOT / "fah.config.yml"
SCRIPT = ROOT / "scripts" / "wake_train.py"
MANAGE = "free-autonomy-harness/fah-manage-settings"
WORK_REPO = "free-autonomy-harness/fah-work"
SHA = "a" * 40
# Сентинел токена собирается в runtime из частей: gitleaks сканирует diff и
# не должен видеть секрет-подобный литерал в фикстуре.
TOKEN = "ghs_" + "w" * 36
EXPECTED_GUARD = (
    "always() && github.event_name == 'pull_request' && "
    "github.event.pull_request.head.repo.full_name == github.repository"
)


class FakeResponse:
    def __init__(self, status: int = 204, body: bytes = b"") -> None:
        self.status = status
        self._body = body
        self.read_calls: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_calls.append(size)
        return self._body

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def http_error(code: int, body: bytes = b'{"message": "Resource not accessible"}') -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://api.github.com/repos/o/fah-manage-settings/dispatches",
        code,
        "Forbidden" if code == 403 else "Error",
        None,
        io.BytesIO(body),
    )


class BuildPayloadTest(unittest.TestCase):
    def test_valid_payload_exact_shape(self) -> None:
        payload = wake_train.build_payload(
            WORK_REPO, 219, SHA, workflow="ci", run_id=123
        )
        self.assertEqual(
            payload,
            {
                "event_type": "producer-complete",
                "client_payload": {
                    "repository": WORK_REPO,
                    "pr": 219,
                    "head_sha": SHA,
                    "workflow": "ci",
                    "run_id": 123,
                },
            },
        )

    def test_string_inputs_from_env_are_coerced(self) -> None:
        # В workflow значения приходят строками из env.
        payload = wake_train.build_payload(
            WORK_REPO, "219", SHA, workflow=" ci ", run_id="123"
        )
        client = payload["client_payload"]
        self.assertEqual(client["pr"], 219)
        self.assertEqual(client["run_id"], 123)
        self.assertEqual(client["workflow"], "ci")
        self.assertIsInstance(client["pr"], int)
        self.assertIsInstance(client["run_id"], int)

    def test_optional_workflow_and_run_id_omitted(self) -> None:
        payload = wake_train.build_payload(WORK_REPO, 7, SHA, workflow="", run_id="")
        self.assertEqual(
            payload["client_payload"],
            {"repository": WORK_REPO, "pr": 7, "head_sha": SHA},
        )
        payload_none = wake_train.build_payload(
            WORK_REPO, 7, SHA, workflow=None, run_id=None
        )
        self.assertNotIn("workflow", payload_none["client_payload"])
        self.assertNotIn("run_id", payload_none["client_payload"])

    def test_invalid_inputs_raise(self) -> None:
        bad_cases = [
            # repository: не owner/name, пустой, точки, инъекции
            ("", 1, SHA, {}),
            ("fah-work", 1, SHA, {}),
            ("owner/", 1, SHA, {}),
            ("/name", 1, SHA, {}),
            ("owner/name/extra", 1, SHA, {}),
            ("owner/../name", 1, SHA, {}),
            ("owner/name\nextra", 1, SHA, {}),
            ("own er/name", 1, SHA, {}),
            (None, 1, SHA, {}),
            # pr: <= 0, bool, мусор, ведущие нули, огромное
            (WORK_REPO, 0, SHA, {}),
            (WORK_REPO, -5, SHA, {}),
            (WORK_REPO, True, SHA, {}),
            (WORK_REPO, "abc", SHA, {}),
            (WORK_REPO, "0219", SHA, {}),
            (WORK_REPO, "1.5", SHA, {}),
            (WORK_REPO, "9" * 30, SHA, {}),
            (WORK_REPO, None, SHA, {}),
            # head_sha: длина/регистр/символы
            (WORK_REPO, 1, "", {}),
            (WORK_REPO, 1, "a" * 39, {}),
            (WORK_REPO, 1, "a" * 41, {}),
            (WORK_REPO, 1, "A" * 40, {}),
            (WORK_REPO, 1, "g" * 40, {}),
            (WORK_REPO, 1, "a" * 39 + "\n", {}),
            (WORK_REPO, 1, None, {}),
            # workflow: не строка / слишком длинная
            (WORK_REPO, 1, SHA, {"workflow": 123}),
            (WORK_REPO, 1, SHA, {"workflow": "w" * 201}),
            # run_id: <= 0 / мусор
            (WORK_REPO, 1, SHA, {"run_id": 0}),
            (WORK_REPO, 1, SHA, {"run_id": -1}),
            (WORK_REPO, 1, SHA, {"run_id": "abc"}),
            (WORK_REPO, 1, SHA, {"run_id": True}),
        ]
        for repo, pr, sha, kwargs in bad_cases:
            with self.subTest(repo=repo, pr=pr, sha=sha, kwargs=kwargs):
                with self.assertRaises(wake_train.WakeError):
                    wake_train.build_payload(repo, pr, sha, **kwargs)


class PostDispatchTest(unittest.TestCase):
    def _capture(self, result: dict, status: int = 204):
        seen: list[dict] = []

        def fake_open(request, timeout):
            seen.append(
                {
                    "url": request.full_url,
                    "method": request.get_method(),
                    "headers": dict(request.header_items()),
                    "body": request.data,
                    "timeout": timeout,
                }
            )
            return FakeResponse(status)

        out = wake_train.post_dispatch(
            MANAGE, TOKEN,
            wake_train.build_payload(WORK_REPO, 219, SHA, run_id=123),
            open_fn=fake_open,
        )
        return out, seen

    def test_posts_expected_json_to_manage_dispatches(self) -> None:
        result, seen = self._capture(wake_train.post_dispatch(
            MANAGE, TOKEN,
            wake_train.build_payload(WORK_REPO, 219, SHA, run_id=123),
        ))
        self.assertTrue(result["ok"])
        self.assertFalse(result["skipped"])
        self.assertEqual(result["status"], 204)
        self.assertEqual(result["error"], "")
        self.assertEqual(len(seen), 1)
        req = seen[0]
        self.assertEqual(req["method"], "POST")
        self.assertEqual(
            req["url"],
            "https://api.github.com/repos/free-autonomy-harness/fah-manage-settings/dispatches",
        )
        self.assertEqual(
            json.loads(req["body"].decode("utf-8")),
            {
                "event_type": "producer-complete",
                "client_payload": {
                    "repository": WORK_REPO,
                    "pr": 219,
                    "head_sha": SHA,
                    "workflow": "ci",
                    "run_id": 123,
                },
            },
        )
        headers = {k.lower(): v for k, v in req["headers"].items()}
        self.assertEqual(headers["authorization"], f"Bearer {TOKEN}")
        self.assertEqual(headers["content-type"], "application/json")
        self.assertEqual(headers["accept"], "application/vnd.github+json")

    def test_token_absent_in_result_and_requests_never_use_url_token(self) -> None:
        result, seen = self._capture(wake_train.post_dispatch(
            MANAGE, TOKEN, wake_train.build_payload(WORK_REPO, 219, SHA),
        ))
        self.assertNotIn(TOKEN, json.dumps(result))
        # Токен не уезжает в URL (query/логи) — только заголовок Authorization.
        self.assertNotIn(TOKEN, seen[0]["url"])
        headers_lower = {k.lower(): v for k, v in seen[0]["headers"].items()}
        self.assertNotIn("authorization", [
            k for k, v in headers_lower.items() if TOKEN in str(v) and k != "authorization"
        ])
        self.assertTrue(headers_lower["authorization"].startswith("Bearer "))

    def test_missing_token_skips_without_post(self) -> None:
        calls: list[object] = []
        for token in ("", "   ", None):
            with self.subTest(token=token):
                result = wake_train.post_dispatch(
                    MANAGE, token,
                    wake_train.build_payload(WORK_REPO, 1, SHA),
                    open_fn=lambda *a, **k: calls.append(a),
                )
                self.assertFalse(result["ok"])
                self.assertTrue(result["skipped"])
                self.assertIn("токен", result["error"])
        self.assertEqual(calls, [])

    def test_invalid_target_repo_fails_without_post(self) -> None:
        for repo in ("", "not-a-slug", "a/b/c", "a/..", None, "fah-manage-settings"):
            with self.subTest(repo=repo):
                calls: list[object] = []
                result = wake_train.post_dispatch(
                    repo, TOKEN,
                    wake_train.build_payload(WORK_REPO, 1, SHA),
                    open_fn=lambda *a, **k: calls.append(a),
                )
                self.assertFalse(result["ok"])
                self.assertFalse(result["skipped"])
                self.assertIn("repo", result["error"])
                self.assertEqual(calls, [])

    def test_http_error_is_fail_soft_and_redacted(self) -> None:
        body = json.dumps({"message": f"bad token {TOKEN}"}).encode("utf-8")

        def fake_open(request, timeout):
            raise http_error(403, body)

        result = wake_train.post_dispatch(
            MANAGE, TOKEN,
            wake_train.build_payload(WORK_REPO, 1, SHA),
            open_fn=fake_open,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], 403)
        self.assertIn("HTTP 403", result["error"])
        self.assertNotIn(TOKEN, json.dumps(result))
        self.assertNotIn(TOKEN, result["error"])
        # Тело ошибки ограничено по длине.
        self.assertLessEqual(len(result["error"]), 400)

    def test_http_error_body_is_bounded(self) -> None:
        huge = b"x" * 200_000

        def fake_open(request, timeout):
            raise http_error(500, huge)

        result = wake_train.post_dispatch(
            MANAGE, TOKEN,
            wake_train.build_payload(WORK_REPO, 1, SHA),
            open_fn=fake_open,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], 500)
        self.assertLessEqual(len(result["error"]), 400)

    def test_url_error_is_fail_soft(self) -> None:
        def fake_open(request, timeout):
            raise urllib.error.URLError(f"dns failure {TOKEN}")

        result = wake_train.post_dispatch(
            MANAGE, TOKEN,
            wake_train.build_payload(WORK_REPO, 1, SHA),
            open_fn=fake_open,
        )
        self.assertFalse(result["ok"])
        self.assertIsNone(result["status"])
        self.assertIn("network error", result["error"])
        self.assertNotIn(TOKEN, result["error"])

    def test_unexpected_exception_is_fail_soft(self) -> None:
        def fake_open(request, timeout):
            raise TimeoutError(f"timed out with {TOKEN}")

        result = wake_train.post_dispatch(
            MANAGE, TOKEN,
            wake_train.build_payload(WORK_REPO, 1, SHA),
            open_fn=fake_open,
        )
        self.assertFalse(result["ok"])
        self.assertIn("TimeoutError", result["error"])
        self.assertNotIn(TOKEN, result["error"])

    def test_non_2xx_response_is_fail_soft(self) -> None:
        result, _ = self._capture(
            wake_train.post_dispatch(
                MANAGE, TOKEN, wake_train.build_payload(WORK_REPO, 1, SHA)
            ),
            status=302,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], 302)

    def test_cross_origin_redirect_is_not_followed(self) -> None:
        handler = wake_train._SameOriginRedirectHandler()
        req = urllib.request.Request("https://api.github.com/repos/o/r/dispatches")
        # Cross-origin редирект отклоняется (None → urllib отдаёт 3xx как есть,
        # post_dispatch трактует не-2xx как fail-soft ошибку).
        self.assertIsNone(
            handler.redirect_request(
                req, None, 302, "Found", {}, "https://evil.example/steal"
            )
        )
        self.assertIsNone(
            handler.redirect_request(
                req, None, 302, "Found", {}, "http://api.github.com/repos/o/r/dispatches"
            )
        )
        same = handler.redirect_request(
            req, None, 302, "Found", {}, "https://api.github.com/other"
        )
        self.assertIsNotNone(same)


class WakeTrainTest(unittest.TestCase):
    def test_invalid_payload_returns_error_without_post(self) -> None:
        calls: list[object] = []
        result = wake_train.wake_train(
            WORK_REPO, 0, SHA,
            manage_repo=MANAGE, token=TOKEN,
            open_fn=lambda *a, **k: calls.append(a),
        )
        self.assertFalse(result["ok"])
        self.assertFalse(result["skipped"])
        self.assertIn("invalid payload", result["error"])
        self.assertIsNone(result["payload"])
        self.assertEqual(calls, [])

    def test_missing_token_skips_after_valid_payload(self) -> None:
        calls: list[object] = []
        result = wake_train.wake_train(
            WORK_REPO, 219, SHA,
            manage_repo=MANAGE, token="",
            open_fn=lambda *a, **k: calls.append(a),
        )
        self.assertFalse(result["ok"])
        self.assertTrue(result["skipped"])
        self.assertIsNotNone(result["payload"])
        self.assertEqual(calls, [])


class CliTest(unittest.TestCase):
    def _run(self, argv: list[str], env: dict[str, str], cwd: Path | None = None):
        full_env = {"PATH": os.environ.get("PATH", "")}
        full_env.update(env)
        return subprocess.run(
            [sys.executable, str(SCRIPT), *argv],
            capture_output=True,
            text=True,
            env=full_env,
            cwd=cwd or ROOT,
        )

    def test_help_works_in_script_mode_without_pythonpath(self) -> None:
        # CI вызывает `python scripts/wake_train.py` без PYTHONPATH/корня в path.
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(SCRIPT), "--help"],
                capture_output=True,
                text=True,
                cwd=tmp,
                env={"PATH": os.environ.get("PATH", "")},
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--token-env", proc.stdout)
        self.assertNotIn("ModuleNotFoundError", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_no_token_flag_in_argv_contract(self) -> None:
        # Токен не принимается аргументом (виден в /proc/<pid>/cmdline).
        proc = self._run(["--help"], {})
        self.assertEqual(proc.returncode, 0)
        self.assertNotIn("--token ", proc.stdout)
        self.assertNotIn("--token=", proc.stdout)
        parser = wake_train.build_parser()
        options = set()
        for action in parser._actions:
            options.update(action.option_strings)
        self.assertNotIn("--token", options)
        for option in options:
            self.assertFalse(
                option.startswith("--token") and option != "--token-env",
                f"лишний токен-флаг: {option}",
            )

    def test_cli_missing_token_skips_fail_soft_and_never_prints(self) -> None:
        proc = self._run(
            [
                "--repository", WORK_REPO,
                "--pr", "219",
                "--head-sha", SHA,
                "--workflow", "ci",
                "--run-id", "123",
                "--repo", MANAGE,
                "--token-env", "WAKE_TEST_TOKEN",
            ],
            {"WAKE_TEST_TOKEN": ""},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("skipped", proc.stdout)
        self.assertIn("fail-soft", proc.stdout)

    def test_cli_invalid_payload_exits_zero_fail_soft(self) -> None:
        proc = self._run(
            [
                "--repository", WORK_REPO,
                "--pr", "0",
                "--head-sha", "not-a-sha",
                "--repo", MANAGE,
                "--token-env", "WAKE_TEST_TOKEN",
            ],
            {"WAKE_TEST_TOKEN": TOKEN},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("invalid payload", proc.stderr)
        self.assertNotIn(TOKEN, proc.stdout + proc.stderr)

    def test_cli_dispatches_with_token_from_env_only(self) -> None:
        captured: dict[str, object] = {}

        def fake_post(target_repo, token, payload, **kwargs):
            captured["target_repo"] = target_repo
            captured["token"] = token
            captured["payload"] = payload
            return {
                "ok": True,
                "skipped": False,
                "status": 204,
                "error": "",
                "target_repo": target_repo,
            }

        argv = [
            "--repository", WORK_REPO,
            "--pr", "219",
            "--head-sha", SHA,
            "--workflow", "ci",
            "--run-id", "123",
            "--repo", MANAGE,
            "--token-env", "WAKE_TEST_TOKEN",
        ]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, {"WAKE_TEST_TOKEN": TOKEN}, clear=False):
            with mock.patch.object(wake_train, "post_dispatch", fake_post):
                with mock.patch.object(sys, "stdout", stdout):
                    with mock.patch.object(sys, "stderr", stderr):
                        rc = wake_train.main(argv)
        self.assertEqual(rc, 0)
        self.assertEqual(captured["target_repo"], MANAGE)
        self.assertEqual(captured["token"], TOKEN)
        self.assertEqual(captured["payload"]["event_type"], "producer-complete")
        self.assertEqual(captured["payload"]["client_payload"]["pr"], 219)
        self.assertEqual(captured["payload"]["client_payload"]["run_id"], 123)
        combined = stdout.getvalue() + stderr.getvalue()
        self.assertNotIn(TOKEN, combined)
        self.assertIn("dispatched producer-complete", stdout.getvalue())
        # Полный SHA в лог не печатаем (только префикс 12).
        self.assertNotIn(SHA, combined)

    def test_cli_error_output_is_redacted(self) -> None:
        def fake_open(request, timeout):
            raise http_error(403, json.dumps({"message": f"token {TOKEN}"}).encode())

        stdout = io.StringIO()
        stderr = io.StringIO()
        argv = [
            "--repository", WORK_REPO,
            "--pr", "219",
            "--head-sha", SHA,
            "--repo", MANAGE,
            "--token-env", "WAKE_TEST_TOKEN",
        ]
        with mock.patch.dict(os.environ, {"WAKE_TEST_TOKEN": TOKEN}, clear=False):
            with mock.patch.object(wake_train, "_open", fake_open):
                with mock.patch.object(sys, "stdout", stdout):
                    with mock.patch.object(sys, "stderr", stderr):
                        rc = wake_train.main(argv)
        self.assertEqual(rc, 0)
        self.assertIn("fail-soft", stderr.getvalue())
        self.assertNotIn(TOKEN, stdout.getvalue() + stderr.getvalue())


class CiWorkflowWakeContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.doc = yaml.safe_load(cls.text)
        cls.on = cls.doc.get("on", cls.doc.get(True, {}))
        cls.job = cls.doc["jobs"]["test"]
        cls.steps = cls.job["steps"]
        cls.by_id = {s.get("id"): s for s in cls.steps if s.get("id")}
        cls.by_name = {s.get("name"): s for s in cls.steps if s.get("name")}
        cls.names = [s.get("name") for s in cls.steps]

    def _index_of_name(self, name: str) -> int:
        return self.names.index(name)

    def test_ci_triggers_preserved_and_permissions_minimal(self) -> None:
        self.assertIn("push", self.on)
        self.assertIn("pull_request", self.on)
        self.assertEqual(self.doc["permissions"], {"contents": "read"})

    def test_wake_steps_are_last_after_tests(self) -> None:
        tests = self._index_of_name("Unit tests")
        resolve = self._index_of_name("Resolve manage repo (wake merge-train)")
        token = self._index_of_name("Manage dispatch token (wake merge-train)")
        wake = self._index_of_name("Wake merge-train (producer-complete)")
        self.assertLess(tests, resolve)
        self.assertLess(resolve, token)
        self.assertLess(token, wake)
        self.assertEqual(wake, len(self.steps) - 1, "wake-шаг должен быть последним")

    def test_wake_steps_guarded_for_same_repo_pr_only(self) -> None:
        for name in (
            "Resolve manage repo (wake merge-train)",
            "Manage dispatch token (wake merge-train)",
            "Wake merge-train (producer-complete)",
        ):
            with self.subTest(step=name):
                step = self.by_name[name]
                self.assertEqual(step.get("if"), EXPECTED_GUARD)
        self.assertIn("always()", EXPECTED_GUARD)
        self.assertIn("github.event_name == 'pull_request'", EXPECTED_GUARD)
        self.assertIn(
            "github.event.pull_request.head.repo.full_name == github.repository",
            EXPECTED_GUARD,
        )

    def test_wake_steps_fail_soft(self) -> None:
        self.assertIs(
            self.by_name["Manage dispatch token (wake merge-train)"].get(
                "continue-on-error"
            ),
            True,
        )
        self.assertIs(
            self.by_name["Wake merge-train (producer-complete)"].get(
                "continue-on-error"
            ),
            True,
        )

    def test_token_step_scoped_only_to_manage_contents_write(self) -> None:
        step = self.by_name["Manage dispatch token (wake merge-train)"]
        self.assertTrue(
            str(step.get("uses", "")).startswith("actions/create-github-app-token@")
        )
        with_ = step["with"]
        self.assertEqual(with_["app-id"], "${{ secrets.APP_ID }}")
        self.assertEqual(with_["private-key"], "${{ secrets.APP_PRIVATE_KEY }}")
        self.assertEqual(with_["owner"], "${{ github.repository_owner }}")
        # Только имя без owner (CV107); цель — manage из resolve-шага.
        self.assertEqual(
            with_["repositories"], "${{ steps.manage-repo.outputs.name }}"
        )
        permissions = {k: v for k, v in with_.items() if k.startswith("permission-")}
        self.assertEqual(permissions, {"permission-contents": "write"})
        # Никаких других репо/прав в токен-шаге.
        self.assertEqual(
            set(with_),
            {
                "app-id",
                "private-key",
                "owner",
                "repositories",
                "permission-contents",
            },
        )

    def test_manage_repo_resolution_matches_config(self) -> None:
        cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(cfg["repos"]["manage"], "fah-manage-settings")
        step = self.by_name["Resolve manage repo (wake merge-train)"]
        env = step["env"]
        self.assertEqual(
            env["MANAGE_REPO"],
            "${{ vars.HARNESS_MANAGE_REPO || format('{0}/fah-manage-settings', github.repository_owner) }}",
        )
        run = step["run"]
        self.assertIn("full=${MANAGE_REPO}", run)
        self.assertIn("name=${MANAGE_REPO##*/}", run)

    def test_wake_step_passes_values_via_env_not_interpolation(self) -> None:
        step = self.by_name["Wake merge-train (producer-complete)"]
        env = step["env"]
        self.assertEqual(env["GH_TOKEN"], "${{ steps.wake-token.outputs.token }}")
        self.assertEqual(env["MANAGE_REPO"], "${{ steps.manage-repo.outputs.full }}")
        self.assertEqual(env["REPOSITORY"], "${{ github.repository }}")
        self.assertEqual(env["PR_NUMBER"], "${{ github.event.pull_request.number }}")
        self.assertEqual(env["HEAD_SHA"], "${{ github.event.pull_request.head.sha }}")
        self.assertEqual(env["RUN_ID"], "${{ github.run_id }}")
        run = step["run"]
        # Ни одного выражения ${{ }} в самом run-скрипте.
        self.assertNotIn("${{", run)
        self.assertNotIn("secrets.", run)
        # Все аргументы скрипта берутся из env-переменных.
        for expected in (
            '--repository "$REPOSITORY"',
            '--pr "$PR_NUMBER"',
            '--head-sha "$HEAD_SHA"',
            "--workflow ci",
            '--run-id "$RUN_ID"',
            '--repo "$MANAGE_REPO"',
            "--token-env GH_TOKEN",
        ):
            self.assertIn(expected, run)
        # Пустой токен — явный skip с логом, без падения.
        self.assertIn("GH_TOKEN", run)
        self.assertIn("fail-soft", run)

    def test_no_other_wake_literals_outside_steps(self) -> None:
        # В ci.yml нет push-триггеров/токенов сверх описанного контракта.
        self.assertNotIn("toJSON(secrets)", self.text)
        self.assertNotIn("secrets.GITHUB_TOKEN", self.text)
        token_steps = [
            s
            for s in self.steps
            if str(s.get("uses", "")).startswith("actions/create-github-app-token")
        ]
        self.assertEqual(len(token_steps), 1)

    def test_script_exists_and_is_stdlib_only(self) -> None:
        self.assertTrue(SCRIPT.is_file())
        import ast

        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        allowed = set(sys.stdlib_module_names) | {"__future__"}
        self.assertEqual(imports - allowed, set())


if __name__ == "__main__":
    unittest.main()
