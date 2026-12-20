"""Тесты issue-less review-fix entrypoint (scripts/review_fix_run.py).

Фейковый LLM -- подмена run_chain.run_streaming: настоящий run_route делает
reset workspace, сборку docker-команды и запись route-*.md/jsonl, а транспорт
только «отвечает» моделью. Никакой сети/docker в тестах нет.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import review_fix_run, run_chain  # noqa: E402


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        check=True,
    )


def make_route(name: str, model: str = run_chain.NVIDIA_GLM53_FLASH) -> dict:
    return {
        "name": name,
        "provider": "nvidia",
        "model": model,
        "key_env": "NVIDIA_API_KEY",
        "timeout_seconds": 60,
    }


class FakeTransport:
    """Фейковый LLM: вместо docker отвечает событиями stream-json.

    Повторяет поведение run_streaming (stdout JSONL + returncode), правит
    workspace только в implement-фазе и пишет answer через настоящий
    run_chain.write_route_outputs (его вызывает run_route).
    """

    def __init__(
        self,
        *,
        workspace: Path,
        plan: str | None = "# Plan\n- fix README",
        implement_answer: str = "changed README",
        implement=None,
        fail_calls: set[int] | None = None,
        empty_calls: set[int] | None = None,
        no_edit_calls: set[int] | None = None,
    ) -> None:
        self.workspace = workspace
        self.plan = plan
        self.implement_answer = implement_answer
        self.implement = implement
        self.fail_calls = fail_calls or set()
        self.empty_calls = empty_calls or set()
        self.no_edit_calls = no_edit_calls or set()
        self.calls: list[dict] = []

    def __call__(self, cmd, **kwargs):
        prompt = ""
        for arg in cmd:
            if isinstance(arg, str) and arg.startswith("# Review-fix"):
                prompt = arg
                break
        phase = "plan" if "Phase 1/2: plan" in prompt else "implement"
        index = len(self.calls)
        self.calls.append({"phase": phase, "prompt": prompt})
        init = {
            "type": "system",
            "subtype": "init",
            "model": "fake-model",
            "session_id": "fake-session",
        }
        if index in self.fail_calls:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=1,
                stdout=json.dumps(init) + "\n",
                stderr="boom",
            )
        if index in self.empty_calls:
            # exit=0 без событий/ответа: run_route повторит legacy-режим,
            # answer-файла не появится.
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout="", stderr=""
            )
        if phase == "plan":
            answer = self.plan
        else:
            if self.implement is not None and index not in self.no_edit_calls:
                self.implement(self.workspace)
            answer = self.implement_answer
        if answer is None:
            # Пустой ответ без событий: run_route повторит legacy-режим,
            # но answer-файла не появится.
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout="", stderr=""
            )
        result = {
            "type": "result",
            "session_id": "fake-session",
            "exit_code": 0,
            "text": answer,
        }
        stdout = "\n".join([json.dumps(init), json.dumps(result)]) + "\n"
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=stdout, stderr=""
        )


class ReviewFixRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        self.base.mkdir()
        git(self.base, "init", "-q")
        git(self.base, "config", "user.name", "test")
        git(self.base, "config", "user.email", "test@local")
        (self.base / "README.md").write_text("base\n", encoding="utf-8")
        git(self.base, "add", "-A")
        git(self.base, "commit", "-qm", "base")
        self.head = git(self.base, "rev-parse", "HEAD").stdout.strip()
        self.workspace = self.root / "workspace"
        self.out = self.root / "out"
        self.chain = self.root / "chain.json"
        self.chain.write_text(
            json.dumps([make_route("fake-route")]), encoding="utf-8"
        )

    # -- helpers ---------------------------------------------------------

    def make_task(self, **overrides) -> dict:
        task = {
            "version": 1,
            "kind": "review-fix-task",
            "repo": "free-autonomy-harness/fah-work",
            "pr": 80,
            "head_ref": "feat/review-fix-run",
            "head_sha": self.head,
            "same_sha_forbidden": True,
            "phases": [
                {"name": "plan", "order": 1, "goal": "Read the review and plan."},
                {"name": "implement", "order": 2, "goal": "Apply the plan."},
                {
                    "name": "new-head",
                    "order": 3,
                    "goal": "Commit and push.",
                    "requires_new_head": True,
                    "forbid_head_sha": self.head,
                },
            ],
            "review": {
                "title": "reject: bug in README",
                "summary": "Fix the README bug.",
                "points": ["Point A", "Point B"],
            },
            "instruction": "Do not repeat the reviewed SHA.",
        }
        task.update(overrides)
        return task

    def run_main(
        self,
        task,
        *,
        transport: FakeTransport | None = None,
        extra: tuple[str, ...] = (),
        chain: Path | None = None,
    ) -> tuple[int, FakeTransport]:
        task_path = self.root / "task.json"
        task_path.write_text(
            task if isinstance(task, str) else json.dumps(task),
            encoding="utf-8",
        )
        fake = transport or FakeTransport(workspace=self.workspace)
        argv = [
            "--task",
            str(task_path),
            "--base",
            str(self.base),
            "--workspace",
            str(self.workspace),
            "--out",
            str(self.out),
            "--chain",
            str(chain or self.chain),
            "--image",
            "fake-image",
            *extra,
        ]
        env = {"NVIDIA_API_KEY": "test-secret-key-value"}
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(run_chain, "run_streaming", fake):
            code = review_fix_run.main(argv)
        return code, fake

    def result(self) -> dict:
        return json.loads(
            (self.out / "review-fix-result.json").read_text(encoding="utf-8")
        )

    def patch_text(self) -> str:
        return (self.out / "patch.diff").read_text(encoding="utf-8")

    def success_transport(self, **kwargs) -> FakeTransport:
        def implement(workspace: Path) -> None:
            (workspace / "README.md").write_text("fixed\n", encoding="utf-8")

        kwargs.setdefault("implement", implement)
        return FakeTransport(workspace=self.workspace, **kwargs)

    def two_route_chain(self) -> Path:
        chain = self.root / "chain-two.json"
        chain.write_text(
            json.dumps(
                [
                    make_route("first-route", run_chain.NVIDIA_GLM53_FLASH),
                    make_route("second-route", run_chain.NVIDIA_MINIMAX_M31_FLASH),
                ]
            ),
            encoding="utf-8",
        )
        return chain

    # -- happy path ------------------------------------------------------

    def test_issue_less_plan_then_implement_produces_patch(self) -> None:
        def implement(workspace: Path) -> None:
            (workspace / "README.md").write_text("fixed\n", encoding="utf-8")

        transport = FakeTransport(
            workspace=self.workspace,
            plan="# Plan\n1. edit README",
            implement=implement,
        )
        code, fake = self.run_main(self.make_task(), transport=transport)

        self.assertEqual(code, 0)
        result = self.result()
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["kind"], "review-fix-result")
        self.assertEqual(result["head_sha"], self.head)
        self.assertEqual(result["repo"], "free-autonomy-harness/fah-work")
        self.assertEqual(result["pr"], 80)
        self.assertEqual(result["patch"], "patch.diff")
        self.assertEqual(result["files"], ["README.md"])
        self.assertFalse(result["committed"])
        self.assertFalse(result["pushed"])
        self.assertIsNone(result["error"])
        self.assertEqual(
            result["patch_sha256"], run_chain.sha256(self.out / "patch.diff")
        )
        self.assertIn("+fixed", self.patch_text())
        # План сохранён и передан во вторую фазу.
        plan_md = (self.out / "plan.md").read_text(encoding="utf-8")
        self.assertIn("1. edit README", plan_md)
        self.assertEqual([c["phase"] for c in fake.calls], ["plan", "implement"])
        self.assertIn(self.head, fake.calls[0]["prompt"])
        self.assertIn("1. edit README", fake.calls[1]["prompt"])
        self.assertIn("Phase 2/2: implement", fake.calls[1]["prompt"])
        # Issue-less: в промпте нет требования читать issue, только запрет.
        self.assertIn("issue-less", fake.calls[0]["prompt"])
        self.assertEqual(
            [p["name"] for p in result["phases"]], ["plan", "implement"]
        )

    def test_no_issue_requests_and_no_commit_or_push(self) -> None:
        """Fake GH: 0 вызовов /issues; git commit/push не выполняются."""
        real_run = subprocess.run
        subprocess_calls: list[list[str]] = []

        def spy(cmd, *args, **kwargs):
            subprocess_calls.append(list(cmd))
            return real_run(cmd, *args, **kwargs)

        url_calls: list[str] = []

        def fake_urlopen(request, *args, **kwargs):
            url_calls.append(getattr(request, "full_url", str(request)))
            raise AssertionError("network is not expected in review-fix run")

        with mock.patch("subprocess.run", side_effect=spy), \
                mock.patch("urllib.request.urlopen", fake_urlopen):
            code, _ = self.run_main(
                self.make_task(), transport=self.success_transport()
            )

        self.assertEqual(code, 0)
        self.assertEqual(url_calls, [])
        self.assertFalse(
            [url for url in url_calls if "/issues" in url],
            "runner must not call the issues API",
        )
        for cmd in subprocess_calls:
            self.assertNotEqual(Path(cmd[0]).name, "gh", cmd)
            joined = " ".join(str(part) for part in cmd)
            self.assertNotIn("issues", joined)
            self.assertNotIn("git push", joined)
            self.assertNotIn("git commit", joined)

    # -- exact head ------------------------------------------------------

    def test_checkout_not_at_reviewed_head_is_rejected(self) -> None:
        task = self.make_task(head_sha="b" * 40)
        code, fake = self.run_main(task)

        self.assertEqual(code, 1)
        self.assertEqual(fake.calls, [])
        result = self.result()
        self.assertEqual(result["status"], "failed")
        self.assertIn("checkout HEAD", result["error"])
        self.assertIn("reviewed head", result["error"])
        self.assertIsNone(result["patch"])
        self.assertFalse((self.out / "patch.diff").exists())

    def test_expected_live_head_mismatch_is_rejected(self) -> None:
        task = self.make_task()
        code, fake = self.run_main(task, extra=("--expected-head", "c" * 40))

        self.assertEqual(code, 1)
        self.assertEqual(fake.calls, [])
        self.assertIn("live PR head", self.result()["error"])

    def test_expected_live_head_match_allows_run(self) -> None:
        code, fake = self.run_main(
            self.make_task(),
            transport=self.success_transport(),
            extra=("--expected-head", self.head),
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(fake.calls), 2)

    def test_short_or_uppercase_head_is_rejected(self) -> None:
        for bad in ("abc123", self.head.upper(), self.head + "\n"):
            with self.subTest(head=bad):
                code, fake = self.run_main(self.make_task(head_sha=bad))
                self.assertEqual(code, 1)
                self.assertEqual(fake.calls, [])
                self.assertIn("exact 40-hex", self.result()["error"])

    def test_expected_base_sha_mismatch_is_rejected(self) -> None:
        task = self.make_task(base_sha="d" * 40)
        code, fake = self.run_main(
            task, extra=("--expected-base-sha", "e" * 40)
        )
        self.assertEqual(code, 1)
        self.assertEqual(fake.calls, [])
        self.assertIn("base_sha", self.result()["error"])

    def test_expected_base_sha_without_task_base_is_fail_closed(self) -> None:
        """Нет base_sha в task -- не записываем expected в результат молча."""
        code, fake = self.run_main(
            self.make_task(), extra=("--expected-base-sha", "d" * 40)
        )
        self.assertEqual(code, 1)
        self.assertEqual(fake.calls, [])
        result = self.result()
        self.assertIn("no base_sha", result["error"])
        self.assertIsNone(result["base_sha"])

    def test_expected_base_sha_match_is_recorded(self) -> None:
        task = self.make_task(base_sha="d" * 40)
        code, _ = self.run_main(
            task,
            transport=self.success_transport(),
            extra=("--expected-base-sha", "d" * 40),
        )
        self.assertEqual(code, 0)
        self.assertEqual(self.result()["base_sha"], "d" * 40)

    # -- garbage / capped ------------------------------------------------

    def test_garbage_task_is_rejected_without_model_call(self) -> None:
        task = self.make_task()
        del task["phases"]
        payloads = [
            "{not json",
            {"kind": "review-fix-spec"},
            self.make_task(version=2),
            task,
            self.make_task(head_sha="z" * 40),
        ]
        for payload in payloads:
            with self.subTest(payload=str(payload)[:60]):
                self.out = self.root / f"out-{abs(hash(str(payload)))}"
                code, fake = self.run_main(payload)
                self.assertEqual(code, 1)
                self.assertEqual(fake.calls, [])
                result = self.result()
                self.assertEqual(result["status"], "failed")
                self.assertIsNotNone(result["error"])
                self.assertIsNone(result["patch"])

    def test_capped_task_is_refused(self) -> None:
        for override in ({"capped": True}, {"action": "cap-reached"}):
            with self.subTest(override=override):
                self.out = self.root / f"out-{list(override)[0]}"
                code, fake = self.run_main(self.make_task(**override))
                self.assertEqual(code, 1)
                self.assertEqual(fake.calls, [])
                self.assertIn("cap", self.result()["error"])

    def test_oversized_task_is_rejected_before_read(self) -> None:
        oversized = self.root / "oversized.json"
        oversized.write_bytes(
            b"{" + b" " * (review_fix_run.MAX_TASK_BYTES + 10) + b"}"
        )
        with mock.patch.object(
            Path,
            "open",
            side_effect=AssertionError("oversized task must not be read"),
        ):
            with self.assertRaises(review_fix_run.ReviewFixRunError) as ctx:
                review_fix_run.load_task(oversized)
        self.assertIn("too large", str(ctx.exception))

    def test_forbidden_secret_form_is_not_echoed(self) -> None:
        token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0" + "KLMNOP"
        task = self.make_task()
        task["review"]["summary"] = f"leaked {token} in logs"
        code, _ = self.run_main(task)
        self.assertEqual(code, 1)
        result_text = (
            self.out / "review-fix-result.json"
        ).read_text(encoding="utf-8")
        self.assertNotIn(token, result_text)
        self.assertIn("github-token", result_text)

    # -- patch extraction ------------------------------------------------

    def test_no_edits_means_no_patch(self) -> None:
        code, fake = self.run_main(self.make_task())
        self.assertEqual(code, 1)
        self.assertEqual([c["phase"] for c in fake.calls], ["plan", "implement"])
        result = self.result()
        self.assertEqual(result["status"], "failed")
        self.assertIn("empty patch", result["error"])
        self.assertIsNone(result["patch"])
        self.assertFalse((self.out / "patch.diff").exists())

    def test_empty_answer_falls_back_to_next_route(self) -> None:
        """exit=0 без answer -- не успех: план уходит на следующий маршрут."""
        transport = self.success_transport(empty_calls={0, 1})
        code, fake = self.run_main(
            self.make_task(), transport=transport, chain=self.two_route_chain()
        )

        self.assertEqual(code, 0)
        phases = self.result()["phases"]
        self.assertEqual(phases[0]["route"], "second-route")
        self.assertEqual(len(phases[0]["attempts"]), 2)
        self.assertEqual(phases[0]["attempts"][0]["exit"], 0)
        self.assertIn("no final answer", phases[0]["attempts"][0]["error"])

    def test_empty_patch_falls_back_to_next_route(self) -> None:
        """exit=0 без patch -- не успех: implement уходит на следующий маршрут."""
        transport = self.success_transport(no_edit_calls={1})
        code, _ = self.run_main(
            self.make_task(), transport=transport, chain=self.two_route_chain()
        )

        self.assertEqual(code, 0)
        phases = self.result()["phases"]
        self.assertEqual(phases[1]["route"], "second-route")
        self.assertEqual(len(phases[1]["attempts"]), 2)
        self.assertIn("empty patch", phases[1]["attempts"][0]["error"])
        self.assertIn("+fixed", self.patch_text())

    def test_plan_without_answer_stops_before_implement(self) -> None:
        transport = FakeTransport(workspace=self.workspace, plan=None)
        code, fake = self.run_main(self.make_task(), transport=transport)
        self.assertEqual(code, 1)
        # run_route повторяет legacy-режим, но implement не стартует.
        self.assertTrue(fake.calls)
        self.assertEqual({c["phase"] for c in fake.calls}, {"plan"})
        self.assertIn("no final answer", self.result()["error"])

    # -- fallback --------------------------------------------------------

    def test_fallback_route_gets_handoff(self) -> None:
        chain = self.root / "chain2.json"
        chain.write_text(
            json.dumps(
                [
                    make_route("first-route", run_chain.NVIDIA_GLM53_FLASH),
                    make_route("second-route", run_chain.NVIDIA_MINIMAX_M31_FLASH),
                ]
            ),
            encoding="utf-8",
        )
        transport = self.success_transport(fail_calls={0})
        code, fake = self.run_main(
            self.make_task(), transport=transport, chain=chain
        )

        self.assertEqual(code, 0)
        self.assertEqual(
            [c["phase"] for c in fake.calls],
            ["plan", "plan", "implement"],
        )
        self.assertIn("Harness route handoff", fake.calls[1]["prompt"])
        phases = self.result()["phases"]
        self.assertEqual(phases[0]["route"], "second-route")
        self.assertEqual(len(phases[0]["attempts"]), 2)
        self.assertEqual(phases[0]["attempts"][0]["exit"], 1)

    # -- leaks -----------------------------------------------------------

    def test_secret_from_env_is_not_written_to_artifacts(self) -> None:
        secret = "tok-super-secret-value-123"
        transport = self.success_transport(
            plan=f"# Plan\nuse {secret} carefully",
            implement_answer=f"done with {secret}",
        )
        with mock.patch.dict(os.environ, {"LEAKY_TOKEN": secret}, clear=False):
            code, _ = self.run_main(self.make_task(), transport=transport)

        self.assertEqual(code, 0)
        plan_md = (self.out / "plan.md").read_text(encoding="utf-8")
        result_text = (
            self.out / "review-fix-result.json"
        ).read_text(encoding="utf-8")
        self.assertNotIn(secret, plan_md)
        self.assertNotIn(secret, result_text)
        self.assertIn("***", plan_md)

    def test_result_never_contains_prompt_text(self) -> None:
        code, _ = self.run_main(
            self.make_task(), transport=self.success_transport()
        )
        self.assertEqual(code, 0)
        result_text = (
            self.out / "review-fix-result.json"
        ).read_text(encoding="utf-8")
        self.assertNotIn("Point A", result_text)
        self.assertNotIn("Fix the README bug", result_text)


if __name__ == "__main__":
    unittest.main()
