"""Focused tests for error redaction and memory_gate fail-closed in test_user.py."""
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

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import test_user as tu  # noqa: E402
import test_user_memory as tum  # noqa: E402
import test_user_requests as tur  # noqa: E402
from test_user_requests import DuplicateResult  # noqa: E402

SECRET = "ghp_super_secret_token_1234567890"


def _guarded_escalation() -> DuplicateResult:
    """DuplicateResult с recreate_guard+escalation (доходит до get_comments)."""
    return DuplicateResult(
        key="k",
        reason="open_key",
        duplicate_of="o/core#1",
        recreate_guard=True,
        escalation=True,
    )


class _FakeGH:
    def __init__(self) -> None:
        self.comment_bodies: list[str] = []
        self.open_issues: list[dict] = []

    def get_file(self, repo: str, path: str, ref: str = "main") -> str | None:
        return None

    def get_issue(self, repo: str, number: int) -> dict:
        return {"title": "parent", "body": "parent", "state": "open", "labels": []}

    def get_comments(self, repo: str, number: int) -> list[dict]:
        return []

    def get_open_issues(self, repo: str) -> list[dict]:
        return list(self.open_issues)

    def get_issues(self, repo: str, *, state: str = "all") -> list[dict]:
        return list(self.open_issues)

    def comment(self, repo: str, number: int, body: str) -> dict:
        self.comment_bodies.append(body)
        return {}


class TestUserRedactHelpersTest(unittest.TestCase):
    def test_fetch_url_redacts_secret_in_stderr(self) -> None:
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            mock.patch.object(
                tu.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError(f"proxy auth failed: {SECRET}"),
            ),
            contextlib.redirect_stderr(stderr),
        ):
            status, body = tu.fetch_url(f"https://example.test/?token={SECRET}")
        self.assertEqual((status, body), (0, b""))
        err = stderr.getvalue()
        self.assertNotIn(SECRET, err)
        self.assertIn("***", err)

    def test_collect_screenshots_redacts_exception_and_stderr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            stderr_exc = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
                mock.patch.object(
                    tu.subprocess,
                    "run",
                    side_effect=OSError(f"exec failed with {SECRET}"),
                ),
                contextlib.redirect_stderr(stderr_exc),
            ):
                shots = tu.collect_screenshots(out_dir, "https://example.test/")
            self.assertEqual(shots, [])
            self.assertNotIn(SECRET, stderr_exc.getvalue())
            self.assertIn("***", stderr_exc.getvalue())

            stderr_rc = io.StringIO()
            proc = subprocess.CompletedProcess(
                args=["python3"], returncode=1, stdout="", stderr=f"playwright err: {SECRET}"
            )
            with (
                mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
                mock.patch.object(tu.subprocess, "run", return_value=proc),
                contextlib.redirect_stderr(stderr_rc),
            ):
                shots = tu.collect_screenshots(out_dir, "https://example.test/")
            self.assertEqual(shots, [])
            self.assertNotIn(SECRET, stderr_rc.getvalue())
            self.assertIn("***", stderr_rc.getvalue())

    def test_witness_comment_fetcher_redacts_secret(self) -> None:
        gh = mock.Mock()
        gh.get_comments.side_effect = RuntimeError(f"bad header {SECRET}")
        fetcher = tu.WitnessCommentFetcher(gh)
        rec = mock.Mock(ref="o/core#1", repo="o/core", issue=1)
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            contextlib.redirect_stderr(stderr),
        ):
            res = fetcher.comments_for(rec)
        self.assertIsNone(res)
        self.assertNotIn(SECRET, stderr.getvalue())
        self.assertIn("***", stderr.getvalue())

    def test_github_add_sub_issue_redacts_secret(self) -> None:
        gh = tu.GitHub("tok")
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            mock.patch.object(
                gh, "_request", side_effect=RuntimeError(f"sub_issue err {SECRET}")
            ),
            contextlib.redirect_stderr(stderr),
        ):
            res = gh.add_sub_issue("o/core", 1, 2)
        self.assertIsNone(res)
        self.assertNotIn(SECRET, stderr.getvalue())
        self.assertIn("***", stderr.getvalue())


class MemoryGateFailClosedTest(unittest.TestCase):
    TASK = {
        "title": "Fix login button alignment",
        "details": "Button is shifted right on mobile",
        "priority": "medium",
    }

    def test_match_memory_exception_blocks_in_enforce_mode(self) -> None:
        created: list = []
        stderr = io.StringIO()
        ledger = tur.reconcile_request_ledger(
            [], repo="o/core", alias="console", parent_issue=13, parent_repo="o/core"
        )
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            mock.patch.object(
                tu.tum,
                "match_memory",
                side_effect=RuntimeError(f"matcher boom {SECRET}"),
            ),
            contextlib.redirect_stderr(stderr),
        ):
            findings = tu.annotate_findings(
                {"verdict": "new_tasks", "tasks": [dict(self.TASK)]},
                ledger,
                dry_run=False,
                alias="console",
                memory=tum.MemoryContext(),
                repo_exists_value=False,
                memory_mode="enforce",
                create_issue_cb=lambda *a: created.append(a),
            )
        self.assertEqual(created, [])
        task_findings = [f for f in findings if f.kind == "task"]
        self.assertEqual(len(task_findings), 1)
        self.assertEqual(task_findings[0].status, "create_blocked")
        self.assertEqual(task_findings[0].reason, "memory_gate_blocked")
        self.assertNotIn(SECRET, stderr.getvalue())
        self.assertIn("***", stderr.getvalue())

    def test_match_memory_exception_does_not_block_in_shadow_mode(self) -> None:
        stderr = io.StringIO()
        ledger = tur.reconcile_request_ledger(
            [], repo="o/core", alias="console", parent_issue=13, parent_repo="o/core"
        )
        with (
            mock.patch.object(
                tu.tum, "match_memory", side_effect=RuntimeError("matcher boom")
            ),
            contextlib.redirect_stderr(stderr),
        ):
            findings = tu.annotate_findings(
                {"verdict": "new_tasks", "tasks": [dict(self.TASK)]},
                ledger,
                dry_run=True,
                alias="console",
                memory=tum.MemoryContext(),
                repo_exists_value=False,
                memory_mode="shadow",
            )
        task_findings = [f for f in findings if f.kind == "task"]
        self.assertEqual(len(task_findings), 1)
        self.assertEqual(task_findings[0].status, "would_create")


class MainErrorRedactionTest(unittest.TestCase):
    def _run_main(
        self,
        tmp: str,
        gh: _FakeGH,
        *,
        env: dict[str, str] | None = None,
        extra_args: list[str] | None = None,
        review_side_effect=None,
        review_return=None,
    ) -> tuple[int | None, str]:
        base_env = {
            "GH_TOKEN": "ghp_dummy_token_0000",
            "NVIDIA_API_KEY": "nvapi-dummy-key-0000",
            "TEST_SECRET_TOKEN": SECRET,
            "HARNESS_MEMORY_MODE": "enforce",
        }
        if env:
            base_env.update(env)
        stderr = io.StringIO()
        stdout = io.StringIO()
        review_patch = (
            mock.patch.object(tu, "review_with_fallback", side_effect=review_side_effect)
            if review_side_effect is not None
            else mock.patch.object(tu, "review_with_fallback", return_value=review_return)
        )
        with (
            mock.patch.dict(os.environ, base_env, clear=False),
            mock.patch.object(tu, "GitHub", return_value=gh),
            mock.patch.object(tu, "repo_exists", return_value=False),
            mock.patch.object(tu, "fetch_url", return_value=(200, b"<html>ok</html>")),
            mock.patch.object(tu, "collect_screenshots", return_value=[]),
            review_patch,
            contextlib.redirect_stderr(stderr),
            contextlib.redirect_stdout(stdout),
        ):
            rc = tu.main([
                "--live-url", "https://x.test/",
                "--issue-repo", "o/core",
                "--issue", "13",
                "--out-dir", tmp,
                "--target-alias", "console",
                *(extra_args or []),
            ])
        return rc, stderr.getvalue()

    def test_main_redacts_fetch_url_memory_ctx_and_ledger_error(self) -> None:
        gh = _FakeGH()
        gh.get_issues = mock.Mock(side_effect=RuntimeError(f"ledger err {SECRET}"))  # type: ignore[method-assign]
        verdict = json.dumps({"verdict": "done", "summary": "ok", "tasks": []})
        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            stdout = io.StringIO()
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "GH_TOKEN": "ghp_dummy_token_0000",
                        "NVIDIA_API_KEY": "nvapi-dummy-key-0000",
                        "TEST_SECRET_TOKEN": SECRET,
                    },
                    clear=False,
                ),
                mock.patch.object(tu, "GitHub", return_value=gh),
                mock.patch.object(tu, "repo_exists", return_value=False),
                mock.patch.object(
                    tu, "fetch_url", side_effect=RuntimeError(f"fetch err {SECRET}")
                ),
                mock.patch.object(tu, "collect_screenshots", return_value=[]),
                mock.patch.object(
                    tu, "review_with_fallback", return_value=(verdict, "m", [])
                ),
                contextlib.redirect_stderr(stderr),
                contextlib.redirect_stdout(stdout),
            ):
                rc = tu.main([
                    "--live-url", "https://x.test/",
                    "--issue-repo", "o/core",
                    "--issue", "13",
                    "--out-dir", tmp,
                    "--target-alias", "console",
                ])
            self.assertEqual(rc, 0)
            self.assertNotIn(SECRET, stderr.getvalue())
            ledger_json = (Path(tmp) / "test-user-ledger.json").read_text(encoding="utf-8")
            findings_json = (Path(tmp) / "test-user-findings.json").read_text(encoding="utf-8")
            self.assertNotIn(SECRET, ledger_json)
            self.assertNotIn(SECRET, findings_json)
            self.assertIn("***", ledger_json)

    def test_main_redacts_memory_context_exception(self) -> None:
        gh = _FakeGH()
        verdict = json.dumps({"verdict": "done", "summary": "ok", "tasks": []})
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(
                tu.tum,
                "build_memory_context",
                side_effect=RuntimeError(f"memctx err {SECRET}"),
            ):
                rc, err = self._run_main(
                    tmp, gh, review_return=(verdict, "m", [])
                )
            self.assertEqual(rc, 0)
            self.assertNotIn(SECRET, err)
            self.assertIn("***", err)

    def test_main_redacts_review_errors_txt_and_run_error(self) -> None:
        gh = _FakeGH()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                self._run_main(
                    tmp,
                    gh,
                    review_side_effect=RuntimeError(f"llm failed {SECRET}"),
                )
            review_errors = (Path(tmp) / "review-errors.txt").read_text(encoding="utf-8")
            findings_json = (Path(tmp) / "test-user-findings.json").read_text(encoding="utf-8")
            self.assertNotIn(SECRET, review_errors)
            self.assertNotIn(SECRET, findings_json)
            self.assertIn("***", review_errors)
            self.assertIn("***", findings_json)

    def test_main_redacts_spec_merge_error(self) -> None:
        gh = _FakeGH()
        verdict = json.dumps({"verdict": "done", "summary": "ok", "tasks": []})
        manage_secret = "ghp_manage_secret_987654321"
        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(
                    tu, "create_spec_pr", return_value={"pr": 42, "branch": "spec-b"}
                ),
                mock.patch.object(
                    tu,
                    "dispatch_spec_merge",
                    side_effect=RuntimeError(f"merge boom {manage_secret}"),
                ),
            ):
                rc, _ = self._run_main(
                    tmp,
                    gh,
                    env={"TARGET_TOKEN": "ghp_target_0000", "MANAGE_TOKEN": manage_secret},
                    extra_args=["--spec-repo", "o/app", "--merge-spec"],
                    review_return=(verdict, "m", []),
                )
            self.assertEqual(rc, 0)
            joined_comments = "\n".join(gh.comment_bodies)
            self.assertNotIn(manage_secret, joined_comments)
            self.assertIn("***", joined_comments)


class StderrTailRedactionTest(unittest.TestCase):
    """Redact-аудит №2 (2026-12-26): хвосты print(..., file=sys.stderr) без
    redact() вокруг сырого {exc}. Текст исключения может содержать ключ
    (URL прокси, тело ответа API), поэтому каждая точка обёрнута."""

    def test_collect_evidence_redacts_get_comments_error(self) -> None:
        gh = mock.Mock()
        gh.get_comments.side_effect = RuntimeError(f"comments err {SECRET}")
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            contextlib.redirect_stderr(stderr),
        ):
            res = tu.collect_evidence(gh, "o/core", 1)
        self.assertEqual(res, "")
        self.assertNotIn(SECRET, stderr.getvalue())
        self.assertIn("***", stderr.getvalue())

    def test_verdict_comment_exists_redacts_api_error(self) -> None:
        gh = mock.Mock()
        gh.get_comments.side_effect = RuntimeError(f"api err {SECRET}")
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            contextlib.redirect_stderr(stderr),
        ):
            res = tu.verdict_comment_exists(gh, "o/core", 1, "verdict body")
        self.assertIs(res, False)
        self.assertNotIn(SECRET, stderr.getvalue())
        self.assertIn("***", stderr.getvalue())

    def test_diary_note_exists_redacts_api_error(self) -> None:
        gh = mock.Mock()
        gh.get_comments.side_effect = RuntimeError(f"diary err {SECRET}")
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            contextlib.redirect_stderr(stderr),
        ):
            res = tu.diary_note_exists(gh, "o/core", 1, alias="console", date_iso="2026-12-26")
        self.assertIs(res, False)
        self.assertNotIn(SECRET, stderr.getvalue())
        self.assertIn("***", stderr.getvalue())

    def test_post_recreate_guard_comments_redacts_api_error(self) -> None:
        gh = mock.Mock()
        gh.get_comments.side_effect = RuntimeError(f"guard err {SECRET}")
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            contextlib.redirect_stderr(stderr),
        ):
            res = tu.post_recreate_guard_comments(
                gh, "o/core", 1, results=[_guarded_escalation()]
            )
        self.assertEqual(res, 1)
        gh.comment.assert_called_once()
        self.assertNotIn(SECRET, gh.comment.call_args[0][2])
        self.assertNotIn(SECRET, stderr.getvalue())
        self.assertIn("***", stderr.getvalue())

    def test_reopen_parent_redacts_read_and_comment_errors(self) -> None:
        stderr = io.StringIO()
        gh = mock.Mock()
        gh.get_issue.side_effect = RuntimeError(f"parent read err {SECRET}")
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            contextlib.redirect_stderr(stderr),
        ):
            res = tu.reopen_parent_for_child(gh, "o/core", 13)
        self.assertIs(res, False)
        self.assertNotIn(SECRET, stderr.getvalue())
        self.assertIn("***", stderr.getvalue())

        stderr2 = io.StringIO()
        gh2 = mock.Mock()
        gh2.get_issue.return_value = {"state": "closed"}
        gh2.comment.side_effect = RuntimeError(f"parent comment err {SECRET}")
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            contextlib.redirect_stderr(stderr2),
        ):
            res2 = tu.reopen_parent_for_child(gh2, "o/core", 13)
        self.assertIs(res2, True)
        self.assertNotIn(SECRET, stderr2.getvalue())
        self.assertIn("***", stderr2.getvalue())

    def test_memory_lessons_redacts_exception(self) -> None:
        stderr = io.StringIO()
        import structured_memory

        with (
            mock.patch.dict(
                os.environ,
                {"TEST_SECRET_TOKEN": SECRET, tum.MEMORY_LESSONS_ENV: "1"},
            ),
            mock.patch.object(
                structured_memory,
                "load_snapshot",
                side_effect=RuntimeError(f"lessons boom {SECRET}"),
            ),
            contextlib.redirect_stderr(stderr),
        ):
            lessons = tu._memory_lessons("console", "some issue text")
        self.assertEqual(lessons, [])
        self.assertNotIn(SECRET, stderr.getvalue())
        self.assertIn("***", stderr.getvalue())

    def test_write_run_artifacts_redacts_oserror(self) -> None:
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET})
        ):
            out = Path(tmp)
            unwritable = out / "nope" / "missing"
            with mock.patch.object(
                Path, "mkdir", side_effect=OSError(f"disk full {SECRET}")
            ), contextlib.redirect_stderr(stderr):
                ledger, dedup, findings = tu._write_run_artifacts(
                    unwritable,
                    parent_repo="o/core",
                    ledger_view=None,
                )
            self.assertEqual(ledger, unwritable / "test-user-ledger.json")
            self.assertEqual(dedup, unwritable / "test-user-dedup.json")
            self.assertEqual(findings, unwritable / "test-user-findings.json")
            # OSError-печати ledger/dedup/findings (scripts/test_user.py
            # request ledger / request dedup / findings artifact) проходят
            # через redact(): секрет из env замаскирован, сырого значения нет.
            self.assertIn("***", stderr.getvalue())
            self.assertNotIn(SECRET, stderr.getvalue())


class FetchUrlSchemeGuardTest(unittest.TestCase):
    """P2 №10: fetch_url/collect_screenshots принимают только http(s).

    file:// (и прочие схемы) не читаются и не уходят в LLM-промпт.
    """

    def test_file_url_rejected_without_reading(self) -> None:
        stderr = io.StringIO()
        with (
            mock.patch.object(
                tu.urllib.request,
                "urlopen",
                side_effect=AssertionError("urlopen must not be called"),
            ),
            contextlib.redirect_stderr(stderr),
        ):
            status, body = tu.fetch_url("file:///etc/passwd")
        self.assertEqual((status, body), (0, b""))
        self.assertIn("rejected", stderr.getvalue())
        self.assertIn("file:///etc/passwd", stderr.getvalue())

    def test_non_http_schemes_and_hostless_rejected(self) -> None:
        for url in (
            "ftp://example.test/x",
            "data:text/plain,secret",
            "javascript:alert(1)",
            "https:///no-host",
            "",
        ):
            with self.subTest(url=url):
                with mock.patch.object(
                    tu.urllib.request,
                    "urlopen",
                    side_effect=AssertionError("urlopen must not be called"),
                ), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(tu.fetch_url(url), (0, b""))

    def test_http_schemes_pass_through(self) -> None:
        for url in ("https://example.test/", "http://example.test/page"):
            with self.subTest(url=url):
                class _Resp:
                    status = 200

                    def __enter__(self):
                        return self

                    def __exit__(self, *exc):
                        return False

                    def geturl(self):
                        return url

                    def read(self, limit):
                        return b"<html>ok</html>"

                with mock.patch.object(
                    tu.urllib.request, "urlopen", return_value=_Resp()
                ) as opened:
                    self.assertEqual(
                        tu.fetch_url(url), (200, b"<html>ok</html>")
                    )
                opened.assert_called_once()

    def test_redirect_to_file_scheme_discarded(self) -> None:
        class _Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def geturl(self):
                return "file:///etc/passwd"

            def read(self, limit):
                return b"root:x:0:0"

        stderr = io.StringIO()
        with (
            mock.patch.object(tu.urllib.request, "urlopen", return_value=_Resp()),
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(tu.fetch_url("https://example.test/"), (0, b""))
        self.assertIn("rejected after redirect", stderr.getvalue())

    def test_collect_screenshots_rejects_non_http_without_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            stderr = io.StringIO()
            with (
                mock.patch.object(
                    tu.subprocess,
                    "run",
                    side_effect=AssertionError("subprocess must not be called"),
                ),
                contextlib.redirect_stderr(stderr),
            ):
                shots = tu.collect_screenshots(out_dir, "file:///etc/passwd")
            self.assertEqual(shots, [])
            self.assertFalse((out_dir / "_shoot.py").exists())
            self.assertIn("skipped", stderr.getvalue())


class ResidualRedactionTest(unittest.TestCase):
    """P2 №9: unparseable verdict / parse_verdict / review RuntimeError redacted.

    Redact применяется ДО среза [:150]/[:200]: секрет на границе не должен
    утечь даже частично (например, префиксом ghp_s).
    """

    def test_unparseable_verdict_note_redacted_before_slice(self) -> None:
        # Секрет начинается на позиции 145: старый content[:150] отдал бы
        # "ghp_s" в errors/исключение.
        content = "x" * 145 + SECRET + "y" * 200
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            mock.patch.object(
                tu, "nvidia_vision_call", return_value=content
            ),
            mock.patch.object(tu, "_sleep"),
            contextlib.redirect_stderr(stderr),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                tu.review_with_fallback(
                    "key",
                    prompt="p",
                    issue_text="i",
                    screenshots=[],
                    html=b"",
                    models=["m"],
                    is_valid=lambda text: False,
                    preflight=False,
                    budget_seconds=200,
                )
            # ошибка в fallback stderr и в исключении — redacted
            self.assertNotIn(SECRET, stderr.getvalue())
            self.assertNotIn(SECRET, str(ctx.exception))
            self.assertIn("unparseable verdict", str(ctx.exception))
            self.assertIn("***", str(ctx.exception))

    def test_unparseable_verdict_returned_errors_redacted(self) -> None:
        content = "oops " + SECRET
        with (
            mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}),
            mock.patch.object(
                tu,
                "nvidia_vision_call",
                side_effect=[content, '{"verdict": "done", "tasks": []}'],
            ),
        ):
            raw, used, errors = tu.review_with_fallback(
                "key",
                prompt="p",
                issue_text="i",
                screenshots=[],
                html=b"",
                models=["a", "b"],
                is_valid=tu.verdict_is_parseable,
                preflight=False,
            )
        self.assertEqual(used, "b")
        self.assertTrue(any("unparseable verdict" in e for e in errors))
        for e in errors:
            self.assertNotIn(SECRET, e)
            self.assertNotIn("ghp_", e)
            self.assertIn("***", e)

    def test_parse_verdict_error_redacted_before_slice(self) -> None:
        # Секрет на границе [:200]: старый raw[:200] утёк бы префиксом.
        raw = "z" * 195 + SECRET + "tail"
        with mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}):
            with self.assertRaises(ValueError) as ctx:
                tu.parse_verdict(raw)
        message = str(ctx.exception)
        self.assertNotIn(SECRET, message)
        self.assertNotIn("ghp_", message)
        self.assertIn("***", message)
        self.assertIn("verdict has no JSON object", message)

    def test_parse_verdict_unknown_verdict_redacted(self) -> None:
        with mock.patch.dict(os.environ, {"TEST_SECRET_TOKEN": SECRET}):
            with self.assertRaises(ValueError) as ctx:
                tu.parse_verdict(
                    json.dumps({"verdict": SECRET, "tasks": []})
                )
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertNotIn("ghp_", str(ctx.exception))
        self.assertIn("***", str(ctx.exception))

    def test_main_review_runtime_error_message_redacted(self) -> None:
        gh = _FakeGH()
        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            with self.assertRaises(RuntimeError) as ctx:
                with mock.patch.dict(
                    os.environ,
                    {
                        "GH_TOKEN": "ghp_dummy_token_0000",
                        "NVIDIA_API_KEY": "nvapi-dummy-key-0000",
                        "TEST_SECRET_TOKEN": SECRET,
                    },
                    clear=False,
                ), mock.patch.object(tu, "GitHub", return_value=gh), \
                        mock.patch.object(tu, "repo_exists", return_value=False), \
                        mock.patch.object(
                            tu, "fetch_url", return_value=(200, b"<html>ok</html>")
                        ), \
                        mock.patch.object(
                            tu, "collect_screenshots", return_value=[]
                        ), \
                        mock.patch.object(
                            tu,
                            "review_with_fallback",
                            side_effect=RuntimeError(f"chain failed {SECRET}"),
                        ), \
                        contextlib.redirect_stderr(stderr), \
                        contextlib.redirect_stdout(io.StringIO()):
                    tu.main([
                        "--live-url", "https://x.test/",
                        "--issue-repo", "o/core",
                        "--issue", "13",
                        "--out-dir", tmp,
                        "--target-alias", "console",
                    ])
            self.assertNotIn(SECRET, str(ctx.exception))
            self.assertNotIn(SECRET, stderr.getvalue())
            self.assertIn("***", str(ctx.exception))
            self.assertIn("***", stderr.getvalue())
            findings_json = (Path(tmp) / "test-user-findings.json").read_text(
                encoding="utf-8"
            )
            self.assertNotIn(SECRET, findings_json)

    def test_main_parse_verdict_failure_redacted_no_raise(self) -> None:
        gh = _FakeGH()
        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            with mock.patch.dict(
                os.environ,
                {
                    "GH_TOKEN": "ghp_dummy_token_0000",
                    "NVIDIA_API_KEY": "nvapi-dummy-key-0000",
                    "TEST_SECRET_TOKEN": SECRET,
                },
                clear=False,
            ), mock.patch.object(tu, "GitHub", return_value=gh), \
                    mock.patch.object(tu, "repo_exists", return_value=False), \
                    mock.patch.object(
                        tu, "fetch_url", return_value=(200, b"<html>ok</html>")
                    ), \
                    mock.patch.object(tu, "collect_screenshots", return_value=[]), \
                    mock.patch.object(
                        tu,
                        "review_with_fallback",
                        return_value=("no json " + SECRET, "m", []),
                    ), \
                    contextlib.redirect_stderr(stderr), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = tu.main([
                    "--live-url", "https://x.test/",
                    "--issue-repo", "o/core",
                    "--issue", "13",
                    "--out-dir", tmp,
                    "--target-alias", "console",
                ])
            self.assertEqual(rc, 1)
            self.assertNotIn(SECRET, stderr.getvalue())
            self.assertIn("***", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
