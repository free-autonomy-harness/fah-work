"""Task-spec: валидация, совместимость с review-fix и отсутствие утечек.

Контракт единого JSON task-spec (issue / pr-fix / meta-review) и его
reusable workflow. Тесты сознательно не печатают значения: каждое сообщение
об ошибке проверяется на то, что оно НЕ содержит отвергнутый текст.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
TASK_RUNNER = WORKFLOWS / "task-runner.yml"
sys.path.insert(0, str(SCRIPTS))

import task_spec  # noqa: E402

BASE_SHA = "1" * 40
HEAD_SHA = "2" * 40
OTHER_SHA = "3" * 40
REPO = "free-autonomy-harness/fah-work"
OWNER = "free-autonomy-harness"


def review_spec(**overrides: object) -> dict:
    spec = {
        "title": "Fix the retry loop",
        "summary": "Meta-review rejected the PR: the retry loop is wrong.",
        "points": ["handle 429", "add a regression test"],
        "instruction": "Do not repeat the same SHA.",
        "capped": False,
        "review_run_id": 12345,
        "details_url": (
            "https://github.com/free-autonomy-harness/fah-work/actions/runs/12345"
        ),
    }
    spec.update(overrides)
    return spec


def issue_payload(**overrides: object) -> dict:
    payload = {"kind": "issue", "repo": REPO, "issue": 42, "base_sha": BASE_SHA}
    payload.update(overrides)
    return payload


def pr_payload(kind: str = "pr-fix", **overrides: object) -> dict:
    payload = {
        "kind": kind,
        "repo": REPO,
        "pr": 7,
        "base_sha": BASE_SHA,
        "head_sha": HEAD_SHA,
        "head_ref": "fix/retry",
        "spec": review_spec(),
    }
    payload.update(overrides)
    return payload


def flat_review_fix(**overrides: object) -> dict:
    """Плоская спека merger'а (fah-manage-settings#138) как есть."""
    payload = {
        "version": 1,
        "kind": "review-fix-spec",
        "emitted": True,
        "repo": REPO,
        "pr": 7,
        "head_sha": HEAD_SHA,
        "head_ref": "fix/retry",
        "review_run_id": 12345,
        "review_details_url": (
            "https://github.com/free-autonomy-harness/fah-work/actions/runs/12345"
        ),
        "title": "Fix the retry loop",
        "summary": "Meta-review rejected the PR: the retry loop is wrong.",
        "points": ["handle 429", "add a regression test"],
        "signal_ordinal": 1,
        "cap": 2,
        "capped": False,
        "instruction": "Do not repeat the same SHA.",
        "action": "spec-only",
    }
    payload.update(overrides)
    return payload


class ValidSpecTest(unittest.TestCase):
    def test_issue_minimal_gets_defaults(self) -> None:
        spec = task_spec.normalize_task_spec(issue_payload())
        self.assertEqual(spec["kind"], "issue")
        self.assertEqual(spec["issue"], 42)
        self.assertIsNone(spec["pr"])
        self.assertIsNone(spec["head_sha"])
        self.assertIsNone(spec["head_ref"])
        self.assertIsNone(spec["spec"])
        self.assertEqual(spec["base_sha"], BASE_SHA)
        self.assertEqual(
            spec["constraints"], {"no_repeat_sha": False, "max_attempts": 1}
        )
        self.assertEqual(
            spec["token_scope"],
            {"contents": "read", "pull_requests": "read", "actions": "read"},
        )

    def test_issue_with_spec_and_expected_owner(self) -> None:
        spec = task_spec.normalize_task_spec(
            issue_payload(spec=review_spec()), expected_owner=OWNER
        )
        self.assertEqual(spec["spec"]["title"], "Fix the retry loop")
        self.assertEqual(len(spec["spec"]["points"]), 2)

    def test_pr_fix_full(self) -> None:
        spec = task_spec.normalize_task_spec(
            pr_payload(
                constraints={"no_repeat_sha": True, "max_attempts": 2},
                token_scope={
                    "contents": "write",
                    "pull_requests": "read",
                    "actions": "read",
                },
            )
        )
        self.assertEqual(spec["kind"], "pr-fix")
        self.assertEqual(spec["pr"], 7)
        self.assertEqual(spec["head_sha"], HEAD_SHA)
        self.assertEqual(spec["head_ref"], "fix/retry")
        self.assertEqual(spec["constraints"]["max_attempts"], 2)
        self.assertEqual(spec["token_scope"]["contents"], "write")

    def test_meta_review_without_head_ref_and_pr_write(self) -> None:
        spec = task_spec.normalize_task_spec(
            pr_payload(
                "meta-review",
                head_ref=None,
                token_scope={"pull_requests": "write"},
            )
        )
        self.assertEqual(spec["kind"], "meta-review")
        self.assertIsNone(spec["head_ref"])
        self.assertEqual(spec["token_scope"]["pull_requests"], "write")
        self.assertEqual(spec["token_scope"]["contents"], "read")

    def test_meta_review_full_contract(self) -> None:
        """Полный meta-review payload из verify-producer'а проходит как есть."""
        spec = task_spec.normalize_task_spec(
            pr_payload(
                "meta-review",
                constraints={"no_repeat_sha": True, "max_attempts": 2},
                token_scope={
                    "contents": "read",
                    "pull_requests": "write",
                    "actions": "read",
                },
            )
        )
        self.assertEqual(spec["kind"], "meta-review")
        self.assertIsNone(spec["issue"])
        self.assertEqual(spec["pr"], 7)
        self.assertEqual(spec["base_sha"], BASE_SHA)
        self.assertEqual(spec["head_sha"], HEAD_SHA)
        self.assertEqual(spec["head_ref"], "fix/retry")
        self.assertEqual(spec["spec"]["review_run_id"], 12345)
        self.assertEqual(
            spec["spec"]["details_url"],
            "https://github.com/free-autonomy-harness/fah-work/actions/runs/12345",
        )
        self.assertEqual(
            spec["constraints"], {"no_repeat_sha": True, "max_attempts": 2}
        )
        self.assertEqual(
            spec["token_scope"],
            {"contents": "read", "pull_requests": "write", "actions": "read"},
        )

    def test_meta_review_render_is_the_same_task_context(self) -> None:
        """Meta-review рендерится тем же task_spec-форматом, что и pr-fix."""
        meta = task_spec.normalize_task_spec(pr_payload("meta-review"))
        fix = task_spec.normalize_task_spec(pr_payload())
        meta_ctx = task_spec.build_context(meta)
        fix_ctx = task_spec.build_context(fix)
        self.assertEqual(set(meta_ctx), set(fix_ctx))
        self.assertEqual(set(meta_ctx["task"]), set(fix_ctx["task"]))
        self.assertEqual(meta_ctx["task"]["kind"], "meta-review")
        self.assertEqual(meta_ctx["task"]["pr"], 7)
        self.assertEqual(meta_ctx["task"]["head_sha"], HEAD_SHA)
        # Те же секции prompt'а из тех же провалидированных полей.
        for expected in (
            "# Задача: Fix the retry loop",
            "- kind: meta-review",
            "- PR: #7",
            f"- base: {BASE_SHA}",
            f"- head: {HEAD_SHA} (fix/retry)",
            "## Summary",
            "## Points",
            "1. handle 429",
            "## Instruction",
        ):
            self.assertIn(expected, meta_ctx["prompt"])
        # Meta-review ничего не пушит (contents: read): фрагмент честный и
        # минимальный, pr-fix-обещание про новый head не дублируется.
        self.assertIn("Это meta-review по PR", meta_ctx["prompt"])
        self.assertIn("token_scope.contents=read", meta_ctx["prompt"])
        self.assertNotIn("новый head должен", meta_ctx["prompt"])
        self.assertIn("новый head должен", fix_ctx["prompt"])

    def test_no_repeat_defaults_to_true_when_head_present(self) -> None:
        spec = task_spec.normalize_task_spec(pr_payload())
        self.assertTrue(spec["constraints"]["no_repeat_sha"])

    def test_failed_pr_alias_is_pr_fix(self) -> None:
        """План T128 зовёт стадию failed-PR: alias канонизируется в pr-fix."""
        aliased = task_spec.normalize_task_spec(pr_payload("failed-pr"))
        canonical = task_spec.normalize_task_spec(pr_payload())
        self.assertEqual(aliased["kind"], "pr-fix")
        self.assertEqual(aliased, canonical)
        # Рендер prompt'а тоже одинаков: alias не второй формат.
        self.assertEqual(
            task_spec.build_context(aliased), task_spec.build_context(canonical)
        )


class ReviewFixCompatTest(unittest.TestCase):
    def test_flat_merger_spec_is_pr_fix(self) -> None:
        spec = task_spec.normalize_task_spec(flat_review_fix())
        self.assertEqual(spec["kind"], "pr-fix")
        self.assertIsNone(spec["base_sha"])
        self.assertEqual(spec["spec"]["review_run_id"], 12345)
        self.assertEqual(
            spec["spec"]["details_url"],
            "https://github.com/free-autonomy-harness/fah-work/actions/runs/12345",
        )
        self.assertTrue(spec["constraints"]["no_repeat_sha"])
        self.assertEqual(spec["token_scope"]["contents"], "read")

    def test_zero_review_run_id_is_null(self) -> None:
        spec = task_spec.normalize_task_spec(flat_review_fix(review_run_id=0))
        self.assertIsNone(spec["spec"]["review_run_id"])

    def test_nested_dispatch_payload_is_pr_fix(self) -> None:
        payload = {
            "repo": REPO,
            "pr": 7,
            "head_sha": HEAD_SHA,
            "head_ref": "fix/retry",
            "base_sha": BASE_SHA,
            "spec": review_spec(),
        }
        spec = task_spec.normalize_task_spec(payload)
        self.assertEqual(spec["kind"], "pr-fix")
        self.assertEqual(spec["base_sha"], BASE_SHA)

    def test_wrapper_review_fix_spec_is_pr_fix(self) -> None:
        spec = task_spec.normalize_task_spec(
            {"review_fix_spec": flat_review_fix(), "repo": REPO}
        )
        self.assertEqual(spec["kind"], "pr-fix")
        self.assertEqual(spec["repo"], REPO)

    def test_emitted_false_rejected(self) -> None:
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.normalize_task_spec(flat_review_fix(emitted=False))
        self.assertIn("emitted", str(ctx.exception))

    def test_capped_rejected(self) -> None:
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.normalize_task_spec(flat_review_fix(capped=True))
        self.assertIn("capped", str(ctx.exception))

    def test_action_cap_reached_rejected_even_without_capped(self) -> None:
        # Контракт merger'а (#80): action=cap-reached -- тоже отказ.
        for payload in (
            flat_review_fix(action="cap-reached", capped=False),
            flat_review_fix(action="cap-reached"),
        ):
            with self.subTest(action=payload.get("action")):
                with self.assertRaises(task_spec.TaskSpecError) as ctx:
                    task_spec.normalize_task_spec(payload)
                self.assertIn("capped", str(ctx.exception))

    def test_action_cap_reached_in_envelope_rejected(self) -> None:
        payload = {
            "repo": REPO,
            "pr": 7,
            "head_sha": HEAD_SHA,
            "head_ref": "fix/retry",
            "base_sha": BASE_SHA,
            "spec": review_spec(capped=False),
            "action": "cap-reached",
        }
        with self.assertRaises(task_spec.TaskSpecError):
            task_spec.normalize_task_spec(payload)

    def test_emitted_must_be_true(self) -> None:
        for bad in (0, False, "false", "true", 1):
            with self.subTest(bad=bad):
                with self.assertRaises(task_spec.TaskSpecError):
                    task_spec.normalize_task_spec(flat_review_fix(emitted=bad))

    def test_extra_envelope_fields_ignored_in_compat(self) -> None:
        payload = flat_review_fix(artifact_run_id=99, artifact_name="result")
        self.assertEqual(task_spec.normalize_task_spec(payload)["kind"], "pr-fix")


class FromReviewFixTest(unittest.TestCase):
    """W1: review-fix payload -> канонический pr-fix task-spec."""

    CANONICAL_FIELDS = {
        "kind",
        "repo",
        "issue",
        "pr",
        "base_sha",
        "head_sha",
        "head_ref",
        "spec",
        "constraints",
        "token_scope",
    }

    def assert_canonical(self, spec: dict) -> None:
        self.assertEqual(set(spec), self.CANONICAL_FIELDS)
        self.assertEqual(spec["kind"], "pr-fix")
        self.assertEqual(spec["repo"], REPO)
        self.assertIsNone(spec["issue"])
        self.assertEqual(spec["pr"], 7)
        self.assertEqual(spec["base_sha"], BASE_SHA)
        self.assertEqual(spec["head_sha"], HEAD_SHA)
        self.assertEqual(spec["head_ref"], "fix/retry")
        self.assertEqual(
            spec["token_scope"],
            {"contents": "write", "pull_requests": "read", "actions": "read"},
        )
        self.assertEqual(
            spec["constraints"], {"no_repeat_sha": True, "max_attempts": 1}
        )
        inner = spec["spec"]
        self.assertEqual(inner["title"], "Fix the retry loop")
        self.assertEqual(
            inner["summary"], "Meta-review rejected the PR: the retry loop is wrong."
        )
        self.assertEqual(
            inner["points"], ["handle 429", "add a regression test"]
        )
        self.assertEqual(inner["instruction"], "Do not repeat the same SHA.")
        self.assertEqual(inner["review_run_id"], 12345)
        self.assertEqual(
            inner["details_url"],
            "https://github.com/free-autonomy-harness/fah-work/actions/runs/12345",
        )

    def test_flat_merger_spec(self) -> None:
        self.assert_canonical(
            task_spec.from_review_fix(flat_review_fix(), base_sha=BASE_SHA)
        )

    def test_canonical_core_payload(self) -> None:
        payload = {
            "repo": REPO,
            "pr": 7,
            "head_sha": HEAD_SHA,
            "head_ref": "fix/retry",
            "base_sha": BASE_SHA,
            "spec": review_spec(),
        }
        self.assert_canonical(task_spec.from_review_fix(payload))

    def test_already_normalized_spec(self) -> None:
        import review_fix_spec

        normalized = review_fix_spec.validate_spec(flat_review_fix())
        self.assert_canonical(
            task_spec.from_review_fix(normalized, base_sha=BASE_SHA)
        )

    def test_idempotent(self) -> None:
        first = task_spec.from_review_fix(flat_review_fix(), base_sha=BASE_SHA)
        self.assertEqual(task_spec.from_review_fix(first), first)

    def test_base_from_payload_wins_when_no_argument(self) -> None:
        payload = pr_payload()
        self.assertEqual(task_spec.from_review_fix(payload)["base_sha"], BASE_SHA)

    def test_base_argument_is_used_when_payload_has_none(self) -> None:
        spec = task_spec.from_review_fix(flat_review_fix(), base_sha=OTHER_SHA)
        self.assertEqual(spec["base_sha"], OTHER_SHA)

    def test_base_conflict_rejected_without_values(self) -> None:
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.from_review_fix(pr_payload(), base_sha=OTHER_SHA)
        message = str(ctx.exception)
        self.assertIn("base_sha", message)
        self.assertNotIn(BASE_SHA, message)
        self.assertNotIn(OTHER_SHA, message)

    def test_base_required(self) -> None:
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.from_review_fix(flat_review_fix())
        self.assertIn("base_sha is required", str(ctx.exception))

    def test_bad_base_argument_rejected_without_echo(self) -> None:
        bad = "z" * 40
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.from_review_fix(flat_review_fix(), base_sha=bad)
        self.assertIn("base_sha", str(ctx.exception))
        self.assertNotIn(bad, str(ctx.exception))

    def test_non_pr_fix_kind_rejected(self) -> None:
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.from_review_fix(
                {"kind": "issue", "repo": REPO, "issue": 4, "base_sha": BASE_SHA}
            )
        self.assertIn("pr-fix", str(ctx.exception))

    def test_capped_and_cap_reached_rejected(self) -> None:
        for payload in (
            flat_review_fix(capped=True),
            flat_review_fix(action="cap-reached"),
            flat_review_fix(emitted=False),
        ):
            with self.subTest(payload=payload.get("action")):
                with self.assertRaises(task_spec.TaskSpecError):
                    task_spec.from_review_fix(payload, base_sha=BASE_SHA)

    def test_token_scope_overrides(self) -> None:
        spec = task_spec.from_review_fix(
            flat_review_fix(),
            base_sha=BASE_SHA,
            token_scope={"contents": "read", "pull_requests": "write"},
        )
        self.assertEqual(
            spec["token_scope"],
            {"contents": "read", "pull_requests": "write", "actions": "read"},
        )

    def test_token_scope_garbage_rejected_without_echo(self) -> None:
        for bad in ({"contents": "admin"}, {"actions": "write"}, {"bogus": "x"}):
            with self.subTest(bad=sorted(bad)):
                with self.assertRaises(task_spec.TaskSpecError) as ctx:
                    task_spec.from_review_fix(
                        flat_review_fix(), base_sha=BASE_SHA, token_scope=bad
                    )
                self.assertNotIn("admin", str(ctx.exception))

    def test_secret_form_in_text_rejected_without_echo(self) -> None:
        token = "ghp_" + "A" * 36
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.from_review_fix(
                flat_review_fix(summary=f"leak {token}"),
                base_sha=BASE_SHA,
            )
        self.assertIn("github-token", str(ctx.exception))
        self.assertNotIn(token, str(ctx.exception))

    def test_foreign_owner_is_rejected_via_cli_only(self) -> None:
        # from_review_fix не принимает owner: CLI валидирует входную форму.
        with self.assertRaises(task_spec.TaskSpecError):
            task_spec.normalize_task_spec(flat_review_fix(), expected_owner="evil")


class FromReviewFixCliTest(unittest.TestCase):
    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = task_spec.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def write_spec(self, directory: Path, payload: object) -> Path:
        path = directory / "spec.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_writes_task_spec_and_validate_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = self.write_spec(root, flat_review_fix())
            rc, stdout, _ = self.run_cli(
                [
                    "from-review-fix",
                    "--spec",
                    str(spec_path),
                    "--out-dir",
                    str(root / "out"),
                    "--base-sha",
                    BASE_SHA,
                    "--expected-owner",
                    OWNER,
                    "--contents",
                    "write",
                    "--pull-requests",
                    "read",
                ]
            )
            self.assertEqual(rc, 0)
            written = json.loads(
                (root / "out" / "task-spec.json").read_text(encoding="utf-8")
            )
            # Те же key=value, что у validate на этой же спеке.
            validate_out = io.StringIO()
            with contextlib.redirect_stdout(validate_out):
                task_spec._print_task_outputs(written)
            self.assertEqual(stdout, validate_out.getvalue())
            for key in (
                "kind=pr-fix",
                "repo_name=fah-work",
                "pr=7",
                f"base_sha={BASE_SHA}",
                f"head_sha={HEAD_SHA}",
                "contents=write",
                "pull_requests=read",
                "checkout_ref=fix/retry",
            ):
                self.assertIn(key, stdout)

    def test_capped_failure_creates_no_task_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = self.write_spec(root, flat_review_fix(capped=True))
            rc, stdout, stderr = self.run_cli(
                [
                    "from-review-fix",
                    "--spec",
                    str(spec_path),
                    "--out-dir",
                    str(root / "out"),
                    "--base-sha",
                    BASE_SHA,
                ]
            )
            self.assertEqual(rc, 2)
            self.assertFalse((root / "out" / "task-spec.json").exists())
            self.assertIn("task_spec:", stderr)

    def test_foreign_owner_fails_without_task_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = self.write_spec(root, flat_review_fix())
            rc, _, stderr = self.run_cli(
                [
                    "from-review-fix",
                    "--spec",
                    str(spec_path),
                    "--out-dir",
                    str(root / "out"),
                    "--base-sha",
                    BASE_SHA,
                    "--expected-owner",
                    "evil",
                ]
            )
            self.assertEqual(rc, 2)
            self.assertFalse((root / "out" / "task-spec.json").exists())
            self.assertNotIn("evil", stderr)


class GarbageTest(unittest.TestCase):
    def assert_rejected(self, payload: object, *, contains: str = "") -> str:
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.normalize_task_spec(payload, expected_owner=OWNER)
        message = str(ctx.exception)
        if contains:
            self.assertIn(contains, message)
        return message

    def test_bad_sha_forms(self) -> None:
        for bad in (
            "z" * 40,
            "A" * 40,
            "1" * 39,
            "1" * 41,
            " " + "1" * 40,
            "0" * 40,
            123,
            None,
        ):
            with self.subTest(bad=type(bad).__name__):
                message = self.assert_rejected(issue_payload(base_sha=bad))
                self.assertNotIn("z" * 40, message)
                self.assertNotIn("A" * 40, message)

    def test_foreign_repo(self) -> None:
        message = self.assert_rejected(issue_payload(repo="evil/fah-work"))
        self.assertNotIn("evil", message)

    def test_bad_repo_formats(self) -> None:
        for bad in ("no-slash", "a/b/c", "", "owner/", "/name", "own er/name"):
            with self.subTest(bad=bad):
                self.assert_rejected(issue_payload(repo=bad))

    def test_repo_dot_components(self) -> None:
        for bad in ("owner/.", "owner/..", "owner/../x"):
            with self.subTest(bad=bad):
                self.assert_rejected(issue_payload(repo=bad))

    def test_ref_component_with_trailing_dot(self) -> None:
        for bad in ("fix./x", "fix/x./y"):
            with self.subTest(bad=bad):
                self.assert_rejected(pr_payload(head_ref=bad))

    def test_negative_or_non_int_pr(self) -> None:
        for bad in (-1, 0, "7", True, 7.0):
            with self.subTest(bad=bad):
                self.assert_rejected(pr_payload(pr=bad))

    def test_capped_oversized_spec(self) -> None:
        self.assert_rejected(pr_payload(spec=review_spec(capped=True)), contains="capped")
        self.assert_rejected(
            pr_payload(spec=review_spec(summary="x" * 2001)), contains="2000"
        )
        self.assert_rejected(
            pr_payload(spec=review_spec(points=[f"p{i}" for i in range(21)])),
            contains="20",
        )
        self.assert_rejected(
            pr_payload(spec=review_spec(instruction="y" * 4001)), contains="4000"
        )

    def test_empty_point_rejected(self) -> None:
        for bad in ("", "   ", "\n"):
            with self.subTest(bad=bad):
                self.assert_rejected(
                    pr_payload(spec=review_spec(points=[bad])), contains="points[0]"
                )

    def test_secret_like_texts_rejected_without_echo(self) -> None:
        token = "ghp_" + "A" * 36
        message = self.assert_rejected(
            pr_payload(spec=review_spec(summary=f"leaked {token}")),
            contains="github-token",
        )
        self.assertNotIn(token, message)
        self.assertNotIn("ghp_", message)

        key = "nvapi-" + "B" * 24
        message = self.assert_rejected(
            pr_payload(spec=review_spec(points=[f"NVIDIA_API_KEY={key}"]))
        )
        self.assertNotIn(key, message)
        self.assertNotIn("nvapi-", message)

    def test_wrong_kind(self) -> None:
        message = self.assert_rejected({"kind": "sentinel-kind-xyz", "repo": REPO})
        self.assertNotIn("sentinel-kind-xyz", message)

    def test_issue_and_pr_together_rejected(self) -> None:
        """Контракт {issue/pr}: оба сразу -- неоднозначность, не «PR к issue»."""
        self.assert_rejected(pr_payload(issue=5), contains="issue must be null")
        self.assert_rejected(issue_payload(pr=7), contains="pr must be null")

    def test_extra_write_token(self) -> None:
        self.assert_rejected(
            issue_payload(token_scope={"contents": "write"}), contains="contents"
        )
        self.assert_rejected(
            pr_payload("meta-review", token_scope={"contents": "write"}),
            contains="contents",
        )
        self.assert_rejected(
            pr_payload(token_scope={"actions": "write"}), contains="actions"
        )
        self.assert_rejected(
            issue_payload(token_scope={"pull_requests": "write"}),
            contains="pull_requests",
        )

    def test_unknown_token_scope_value(self) -> None:
        self.assert_rejected(pr_payload(token_scope={"contents": "admin"}))

    def test_no_repeat_false_with_head(self) -> None:
        self.assert_rejected(
            pr_payload(constraints={"no_repeat_sha": False}),
            contains="no_repeat_sha",
        )

    def test_missing_spec_for_pr_kinds(self) -> None:
        self.assert_rejected(pr_payload(spec=None), contains="spec")
        self.assert_rejected(pr_payload("meta-review", spec=None), contains="spec")

    def test_issue_requires_issue_and_rejects_pr_fields(self) -> None:
        self.assert_rejected(issue_payload(issue=None), contains="issue")
        self.assert_rejected(issue_payload(pr=3), contains="pr")
        self.assert_rejected(issue_payload(head_sha=HEAD_SHA), contains="head_sha")

    def test_pr_fix_requires_head_ref(self) -> None:
        self.assert_rejected(pr_payload(head_ref=None), contains="head_ref")

    def test_meta_review_requires_head_sha(self) -> None:
        self.assert_rejected(
            pr_payload("meta-review", head_sha=None), contains="head_sha"
        )

    def test_meta_review_requires_pr_and_base_sha(self) -> None:
        self.assert_rejected(pr_payload("meta-review", pr=None), contains="pr")
        self.assert_rejected(
            pr_payload("meta-review", base_sha=None), contains="base_sha"
        )

    def test_meta_review_base_sha_must_be_exact(self) -> None:
        for bad in ("abc", "A" * 40, "0" * 40, BASE_SHA + "\n", 123):
            with self.subTest(bad=type(bad).__name__):
                self.assert_rejected(
                    pr_payload("meta-review", base_sha=bad), contains="base_sha"
                )

    def test_meta_review_extra_fields_rejected(self) -> None:
        """Лишнее поле -- отказ, а не тихое игнорирование (канон строгий)."""
        self.assert_rejected(
            pr_payload("meta-review", extra="x"), contains="extra"
        )
        self.assert_rejected(
            pr_payload("meta-review", title="duplicate"), contains="title"
        )
        self.assert_rejected(
            pr_payload("meta-review", spec=review_spec(unknown="x")),
            contains="unknown",
        )

    def test_meta_review_invalid_head_ref_rejected(self) -> None:
        for bad in ("bad ref", "a..b", ".hidden", "a//b", "x.lock", ""):
            with self.subTest(bad=bad):
                self.assert_rejected(
                    pr_payload("meta-review", head_ref=bad), contains="head_ref"
                )
        # Опционален, но валидная ветка принимается как есть.
        spec = task_spec.normalize_task_spec(
            pr_payload("meta-review", head_ref="fix/retry-2")
        )
        self.assertEqual(spec["head_ref"], "fix/retry-2")

    def test_meta_review_issue_and_pr_together_rejected(self) -> None:
        self.assert_rejected(
            pr_payload("meta-review", issue=5), contains="issue must be null"
        )

    def test_meta_review_token_scope_ceiling(self) -> None:
        # Единственная write-зона meta-review -- pull_requests.
        self.assert_rejected(
            pr_payload("meta-review", token_scope={"contents": "write"}),
            contains="contents",
        )
        self.assert_rejected(
            pr_payload("meta-review", token_scope={"actions": "write"}),
            contains="actions",
        )
        allowed = task_spec.normalize_task_spec(
            pr_payload("meta-review", token_scope={"pull_requests": "write"})
        )
        self.assertEqual(allowed["token_scope"]["pull_requests"], "write")
        self.assertEqual(allowed["token_scope"]["contents"], "read")

    def test_meta_review_incomplete_spec_rejected(self) -> None:
        self.assert_rejected(pr_payload("meta-review", spec={}), contains="spec")
        for field in (
            "title",
            "summary",
            "points",
            "instruction",
            "review_run_id",
            "details_url",
        ):
            with self.subTest(field=field):
                partial = {
                    key: value
                    for key, value in review_spec().items()
                    if key != field
                }
                self.assert_rejected(
                    pr_payload("meta-review", spec=partial), contains=field
                )

    def test_meta_review_without_findings_rejected(self) -> None:
        empty = review_spec(title="", summary="", points=[])
        self.assert_rejected(
            pr_payload("meta-review", spec=empty), contains="no findings"
        )
        # Любой один источник findings уже достаточен.
        for key, value in (
            ("title", "t"),
            ("summary", "s"),
            ("points", ["p"]),
        ):
            with self.subTest(field=key):
                sparse = review_spec(title="", summary="", points=[])
                sparse[key] = value
                spec = task_spec.normalize_task_spec(
                    pr_payload("meta-review", spec=sparse)
                )
                self.assertEqual(spec["kind"], "meta-review")

    def test_meta_review_capped_rejected(self) -> None:
        self.assert_rejected(
            pr_payload("meta-review", spec=review_spec(capped=True)),
            contains="capped",
        )

    def test_meta_review_secret_not_echoed(self) -> None:
        token = "ghp_" + "A" * 36
        message = self.assert_rejected(
            pr_payload("meta-review", spec=review_spec(summary=f"leak {token}")),
            contains="github-token",
        )
        self.assertNotIn(token, message)
        self.assertNotIn("ghp_", message)

    def test_unknown_fields(self) -> None:
        self.assert_rejected(issue_payload(extra="x"), contains="extra")
        self.assert_rejected(
            pr_payload(spec=review_spec(unknown="x")), contains="unknown"
        )

    def test_details_url_must_be_url(self) -> None:
        self.assert_rejected(
            pr_payload(spec=review_spec(details_url="not a url")),
            contains="details_url",
        )

    def test_details_url_with_credentials_does_not_leak(self) -> None:
        url = "https://user:supersecret@example.com/run"
        message = self.assert_rejected(
            pr_payload(spec=review_spec(details_url=url)), contains="url-credentials"
        )
        self.assertNotIn("supersecret", message)
        self.assertNotIn(url, message)

    def test_not_object(self) -> None:
        for bad in (None, [], "spec", 1):
            with self.subTest(bad=type(bad).__name__):
                self.assert_rejected(bad)

    def test_base_sha_required_in_canonical_form(self) -> None:
        self.assert_rejected(pr_payload(base_sha=None), contains="base_sha")


class ArtifactLocatorTest(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(
            task_spec.parse_artifact_locator('{"run_id": 123, "name": "result"}'),
            (123, "result"),
        )
        self.assertEqual(
            task_spec.parse_artifact_locator('{"run_id": "5", "name": "a.b-c_d"}'),
            (5, "a.b-c_d"),
        )

    def test_invalid(self) -> None:
        for bad in (
            "",
            "not json",
            "[]",
            "{}",
            '{"run_id": 0, "name": "x"}',
            '{"run_id": -1, "name": "x"}',
            '{"run_id": "x", "name": "x"}',
            '{"run_id": 1, "name": "../evil"}',
            '{"run_id": 1, "name": "a/b"}',
            '{"run_id": 1, "name": "x", "extra": 1}',
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(task_spec.TaskSpecError):
                    task_spec.parse_artifact_locator(bad)

    def test_no_echo(self) -> None:
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.parse_artifact_locator(
                '{"run_id": 1, "name": "ghp_' + "A" * 36 + '"}'
            )
        self.assertNotIn("ghp_", str(ctx.exception))


class NewHeadTest(unittest.TestCase):
    def test_same_head_rejected(self) -> None:
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.assert_new_head(HEAD_SHA, HEAD_SHA)
        self.assertNotIn(HEAD_SHA, str(ctx.exception))

    def test_new_head_accepted(self) -> None:
        self.assertEqual(task_spec.assert_new_head(HEAD_SHA, OTHER_SHA), OTHER_SHA)

    def test_bad_sha_rejected(self) -> None:
        for bad in ("abc", "Z" * 40, "0" * 40, None):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(task_spec.TaskSpecError):
                    task_spec.assert_new_head(HEAD_SHA, bad)


class PushRefTest(unittest.TestCase):
    """Push только в живую head-ветку PR: main/default/чужая ветка -- отказ."""

    @staticmethod
    def push(head_ref: object, **overrides: object) -> str:
        values = {
            "pr_head_ref": "fix/retry",
            "checkout_ref": "fix/retry",
            "default_branch": "main",
            "pr_state": "open",
            "pr_head_sha": HEAD_SHA,
            "expected_head": HEAD_SHA,
        }
        values.update(overrides)
        return task_spec.assert_push_ref(head_ref, **values)

    def assert_push_rejected(self, contains: str = "", **overrides: object) -> str:
        head_ref = overrides.pop("head_ref", "fix/retry")
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            self.push(head_ref, **overrides)
        message = str(ctx.exception)
        if contains:
            self.assertIn(contains, message)
        return message

    def test_accepts_pr_head_branch(self) -> None:
        self.assertEqual(self.push("fix/retry"), "fix/retry")

    def test_rejects_protected_branches(self) -> None:
        for bad in ("main", "master", "refs/heads/main", "MAIN"):
            with self.subTest(bad=bad):
                self.assert_push_rejected(
                    "protected", head_ref=bad, pr_head_ref=bad, checkout_ref=bad
                )

    def test_rejects_default_branch(self) -> None:
        self.assert_push_rejected(
            "default branch",
            head_ref="trunk",
            pr_head_ref="trunk",
            checkout_ref="trunk",
            default_branch="trunk",
        )

    def test_rejects_live_pr_mismatch(self) -> None:
        self.assert_push_rejected("live PR head ref", pr_head_ref="fix/other")

    def test_rejects_checkout_mismatch(self) -> None:
        self.assert_push_rejected("checked-out ref", checkout_ref="fix/other")

    def test_rejects_detached_checkout(self) -> None:
        self.assert_push_rejected("checked-out ref", checkout_ref="HEAD")

    def test_rejects_missing_pr_head_ref(self) -> None:
        self.assert_push_rejected(pr_head_ref=None)

    def test_rejects_closed_or_merged_pr(self) -> None:
        for state in ("closed", None, "OPEN"):
            with self.subTest(state=state):
                message = self.assert_push_rejected(
                    "not open", pr_state=state
                )
                self.assertNotIn(HEAD_SHA, message)

    def test_rejects_moved_pr_head(self) -> None:
        message = self.assert_push_rejected(
            "moved", pr_head_sha=OTHER_SHA
        )
        self.assertNotIn(OTHER_SHA, message)
        self.assertNotIn(HEAD_SHA, message)

    def test_expected_head_is_optional(self) -> None:
        # Обратная совместимость CLI/старых вызовов: без expected-head
        # проверка сдвига не выполняется, но PR обязан быть open.
        self.assertEqual(
            task_spec.assert_push_ref(
                "fix/retry",
                pr_head_ref="fix/retry",
                checkout_ref="fix/retry",
                default_branch="main",
                pr_state="open",
            ),
            "fix/retry",
        )


class DeterminismTest(unittest.TestCase):
    def test_normalize_is_deterministic_and_does_not_mutate(self) -> None:
        payload = pr_payload(
            constraints={"no_repeat_sha": True, "max_attempts": 2},
            token_scope={"contents": "write"},
        )
        snapshot = copy.deepcopy(payload)
        first = task_spec.normalize_task_spec(payload)
        second = task_spec.normalize_task_spec(payload)
        self.assertEqual(first, second)
        self.assertEqual(
            json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True)
        )
        self.assertEqual(payload, snapshot)

    def test_context_is_deterministic(self) -> None:
        spec = task_spec.normalize_task_spec(pr_payload())
        first = task_spec.build_context(spec)
        second = task_spec.build_context(spec)
        self.assertEqual(first, second)
        self.assertIn(HEAD_SHA, first["prompt"])
        self.assertIn(task_spec.NO_REPEAT_RULE, first["prompt"])
        self.assertEqual(first["task"]["max_attempts"], 1)

    def test_issue_context_without_spec(self) -> None:
        spec = task_spec.normalize_task_spec(issue_payload())
        context = task_spec.build_context(spec)
        self.assertIn("# Задача: issue free-autonomy-harness/fah-work", context["prompt"])
        self.assertIn("#42", context["prompt"])


class CliTest(unittest.TestCase):
    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = task_spec.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def write_spec(self, directory: Path, payload: object) -> Path:
        path = directory / "spec.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_validate_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = self.write_spec(root, issue_payload())
            rc, stdout, _ = self.run_cli(
                [
                    "validate",
                    "--spec",
                    str(spec_path),
                    "--out-dir",
                    str(root / "out"),
                    "--expected-owner",
                    OWNER,
                ]
            )
            self.assertEqual(rc, 0)
            self.assertIn("kind=issue", stdout)
            self.assertIn(f"checkout_ref={BASE_SHA}", stdout)
            normalized = json.loads(
                (root / "out" / "task-spec.json").read_text(encoding="utf-8")
            )
            self.assertEqual(normalized["kind"], "issue")
            self.assertEqual(normalized["issue"], 42)

    def test_validate_pr_outputs_pr_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = self.write_spec(root, flat_review_fix())
            rc, stdout, _ = self.run_cli(
                ["validate", "--spec", str(spec_path), "--out-dir", str(root / "out")]
            )
            self.assertEqual(rc, 0)
            self.assertIn("kind=pr-fix", stdout)
            self.assertIn("checkout_ref=fix/retry", stdout)
            self.assertIn(f"checkout_sha={HEAD_SHA}", stdout)

    def test_validate_meta_without_head_ref_uses_pull_ref(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = self.write_spec(
                root, pr_payload("meta-review", head_ref=None)
            )
            rc, stdout, _ = self.run_cli(
                ["validate", "--spec", str(spec_path), "--out-dir", str(root / "out")]
            )
            self.assertEqual(rc, 0)
            self.assertIn("checkout_ref=refs/pull/7/head", stdout)

    def test_validate_meta_full_roundtrip(self) -> None:
        """validate -> context: та же JSON-схема и тот же prompt-формат."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_path = self.write_spec(
                root,
                pr_payload(
                    "meta-review",
                    token_scope={"pull_requests": "write"},
                ),
            )
            rc, stdout, _ = self.run_cli(
                ["validate", "--spec", str(spec_path), "--out-dir", str(root / "out")]
            )
            self.assertEqual(rc, 0)
            for key in (
                "kind=meta-review",
                "pr=7",
                f"base_sha={BASE_SHA}",
                f"head_sha={HEAD_SHA}",
                "contents=read",
                "pull_requests=write",
                "actions=read",
                "checkout_ref=fix/retry",
            ):
                self.assertIn(key, stdout)
            normalized = json.loads(
                (root / "out" / "task-spec.json").read_text(encoding="utf-8")
            )
            self.assertEqual(set(normalized), task_spec.TOP_LEVEL_FIELDS)
            rc, _, _ = self.run_cli(
                [
                    "context",
                    "--spec",
                    str(root / "out" / "task-spec.json"),
                    "--out-dir",
                    str(root / "out"),
                ]
            )
            self.assertEqual(rc, 0)
            prompt = (root / "out" / "prompt.txt").read_text(encoding="utf-8")
            self.assertIn("- kind: meta-review", prompt)
            self.assertIn("Это meta-review по PR", prompt)
            task = json.loads(
                (root / "out" / "task-context.json").read_text(encoding="utf-8")
            )
            self.assertEqual(task["kind"], "meta-review")
            self.assertEqual(task["pr"], 7)

    def test_validate_error_is_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            token = "ghp_" + "A" * 36
            spec_path = self.write_spec(
                root, pr_payload(spec=review_spec(summary=token))
            )
            rc, stdout, stderr = self.run_cli(
                ["validate", "--spec", str(spec_path), "--out-dir", str(root / "out")]
            )
            self.assertEqual(rc, 2)
            self.assertIn("task_spec:", stderr)
            self.assertNotIn(token, stderr)
            self.assertNotIn(token, stdout)

    def test_context_writes_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = task_spec.normalize_task_spec(pr_payload())
            spec_path = self.write_spec(root, spec)
            rc, stdout, _ = self.run_cli(
                ["context", "--spec", str(spec_path), "--out-dir", str(root / "out")]
            )
            self.assertEqual(rc, 0)
            self.assertIn("prompt=", stdout)
            prompt = (root / "out" / "prompt.txt").read_text(encoding="utf-8")
            self.assertIn("# Задача:", prompt)
            self.assertIn(HEAD_SHA, prompt)
            task = json.loads(
                (root / "out" / "task-context.json").read_text(encoding="utf-8")
            )
            self.assertEqual(task["kind"], "pr-fix")

    def test_new_head_cli(self) -> None:
        rc, stdout, _ = self.run_cli(
            ["new-head", "--old", HEAD_SHA, "--new", OTHER_SHA]
        )
        self.assertEqual(rc, 0)
        self.assertIn(OTHER_SHA, stdout)
        rc, _, stderr = self.run_cli(
            ["new-head", "--old", HEAD_SHA, "--new", HEAD_SHA]
        )
        self.assertEqual(rc, 2)
        self.assertNotIn(HEAD_SHA, stderr)

    def test_artifact_locator_cli(self) -> None:
        rc, stdout, _ = self.run_cli(
            ["artifact-locator", "--locator", '{"run_id": 9, "name": "ctx"}']
        )
        self.assertEqual(rc, 0)
        self.assertIn("artifact_run_id=9", stdout)
        self.assertIn("artifact_name=ctx", stdout)

    def test_push_ref_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pr.json").write_text(
                json.dumps(
                    {
                        "state": "open",
                        "head": {"ref": "fix/retry", "sha": HEAD_SHA},
                    }
                ),
                encoding="utf-8",
            )
            (root / "repo.json").write_text(
                json.dumps({"default_branch": "main"}), encoding="utf-8"
            )
            common = [
                "push-ref",
                "--checkout-ref",
                "fix/retry",
                "--pr-json",
                str(root / "pr.json"),
                "--repo-json",
                str(root / "repo.json"),
            ]
            rc, stdout, _ = self.run_cli(
                common
                + ["--head-ref", "fix/retry", "--expected-head", HEAD_SHA]
            )
            self.assertEqual(rc, 0)
            self.assertIn("push ref verified", stdout)
            rc, _, stderr = self.run_cli(common + ["--head-ref", "main"])
            self.assertEqual(rc, 2)
            self.assertIn("protected", stderr)
            rc, _, stderr = self.run_cli(
                common + ["--head-ref", "fix/retry", "--expected-head", OTHER_SHA]
            )
            self.assertEqual(rc, 2)
            self.assertIn("moved", stderr)
            self.assertNotIn(OTHER_SHA, stderr)
            self.assertNotIn(HEAD_SHA, stderr)

    def test_push_ref_cli_rejects_closed_pr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pr.json").write_text(
                json.dumps(
                    {
                        "state": "closed",
                        "head": {"ref": "fix/retry", "sha": HEAD_SHA},
                    }
                ),
                encoding="utf-8",
            )
            (root / "repo.json").write_text(
                json.dumps({"default_branch": "main"}), encoding="utf-8"
            )
            rc, _, stderr = self.run_cli(
                [
                    "push-ref",
                    "--head-ref",
                    "fix/retry",
                    "--checkout-ref",
                    "fix/retry",
                    "--pr-json",
                    str(root / "pr.json"),
                    "--repo-json",
                    str(root / "repo.json"),
                ]
            )
            self.assertEqual(rc, 2)
            self.assertIn("not open", stderr)


class WorkflowContractTest(unittest.TestCase):
    """Инварианты reusable workflow, которые легко потерять в одном YAML."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = TASK_RUNNER.read_text(encoding="utf-8")
        cls.doc = yaml.safe_load(cls.text) or {}
        on = cls.doc.get("on", cls.doc.get(True)) or {}
        cls.call = on.get("workflow_call") or {}

    def test_interface_is_one_json_spec_plus_optional_artifact(self) -> None:
        inputs = self.call.get("inputs") or {}
        self.assertEqual(set(inputs), {"task_spec_json", "spec_artifact"})
        self.assertTrue(inputs["task_spec_json"]["required"])
        self.assertFalse(inputs["spec_artifact"].get("required", False))

    def test_minimal_permissions(self) -> None:
        self.assertEqual(
            self.doc.get("permissions"), {"contents": "read", "actions": "read"}
        )

    def test_no_secret_or_env_dump(self) -> None:
        for forbidden in ("toJSON(secrets)", "toJson(secrets)", "printenv", "set -x"):
            self.assertNotIn(forbidden, self.text)

    def test_validation_runs_before_checkout(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        names = [step.get("name", "") for step in steps]
        validate = next(i for i, n in enumerate(names) if "Validate task spec" in n)
        checkout = next(
            i for i, n in enumerate(names) if n.startswith("Checkout target")
        )
        self.assertLess(validate, checkout)

    def test_issue_less_chain_is_wired_to_the_validated_spec(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        by_name = {step.get("name"): step for step in steps}
        guard = by_name["Check issue-less chain support"]
        self.assertIn("base_sha is missing", guard["run"])
        self.assertIn("::error::", guard["run"])
        self.assertIn("exit 1", guard["run"])
        chain = by_name["Run agent chain (issue-less)"]
        self.assertIn("--task-spec \"$PWD/out/task-spec.json\"", chain["run"])
        self.assertIn("--expected-head \"$HEAD_SHA\"", chain["run"])
        self.assertNotIn("--issue", chain["run"])

    def test_pr_head_is_exact_checked(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        verify = next(
            step for step in steps if step.get("name") == "Verify checked-out head"
        )
        run = verify["run"]
        self.assertIn("git -C target rev-parse HEAD", run)
        self.assertIn("EXPECTED", run)

    def test_meta_review_uses_the_same_template_and_never_pushes(self) -> None:
        """Meta-review -- тот же job/шаги, не второй формат; push -- только
        при contents:write, которого у meta-review нет (ceiling)."""
        steps = self.doc["jobs"]["task"]["steps"]
        names = [step.get("name", "") for step in steps]
        # Единственное упоминание meta-review в шагах -- общий PR-checkout.
        self.assertEqual(
            [name for name in names if "meta" in name.lower()],
            ["Checkout target PR head (pr-fix/meta-review)"],
        )
        by_name = {step.get("name"): step for step in steps}
        self.assertEqual(
            by_name["Checkout target PR head (pr-fix/meta-review)"].get("if"),
            "steps.validate.outputs.kind != 'issue'",
        )
        self.assertEqual(
            by_name["Run agent chain (issue-less)"].get("if"),
            "steps.noissue.outputs.supported == 'true'",
        )
        for name in ("Verify push target ref", "Push new head (PR kinds)"):
            with self.subTest(step=name):
                self.assertIn(
                    "steps.validate.outputs.contents == 'write'",
                    by_name[name]["if"],
                )

    def test_model_secrets_declared_optional(self) -> None:
        secrets = self.call.get("secrets") or {}
        self.assertLessEqual(
            {"TASK_TOKEN", "NVIDIA_API_KEY", "SUBQ_API_KEY"}, set(secrets)
        )
        for name, block in secrets.items():
            with self.subTest(secret=name):
                self.assertFalse(block.get("required", False))

    def test_chain_steps_receive_the_subq_key(self) -> None:
        """Цепочка nemotron-only; SUBQ_API_KEY приходит по имени, которое
        выбрал selector key_slots (allowlist, значения не логируются)."""
        steps = {step.get("name"): step for step in self.doc["jobs"]["task"]["steps"]}
        for name in ("Run agent chain (issue)", "Run agent chain (issue-less)"):
            with self.subTest(step=name):
                self.assertEqual(
                    (steps[name].get("env") or {}).get("SUBQ_API_KEY"),
                    "${{ secrets[steps.subq-key.outputs.name] }}",
                )

    def test_app_secrets_declared_optional(self) -> None:
        secrets = self.call.get("secrets") or {}
        for name in ("APP_ID", "APP_PRIVATE_KEY"):
            with self.subTest(secret=name):
                self.assertIn(name, secrets)
                self.assertFalse(secrets[name].get("required", False))

    def test_token_source_runs_after_validation_and_before_checkout(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        names = [step.get("name", "") for step in steps]
        validate = names.index("Validate task spec")
        source = names.index("Resolve task token source")
        checkout = next(
            i for i, n in enumerate(names) if n.startswith("Checkout target")
        )
        self.assertLess(validate, source)
        self.assertLess(source, checkout)

    def test_token_source_covers_pull_requests_write(self) -> None:
        """meta-review просит pull_requests:write -- github.token его не даёт."""
        steps = {step.get("name"): step for step in self.doc["jobs"]["task"]["steps"]}
        source = steps["Resolve task token source"]
        self.assertEqual(
            source["env"]["PULL_REQUESTS"],
            "${{ steps.validate.outputs.pull_requests }}",
        )
        self.assertIn('"${PULL_REQUESTS}" = "write"', source["run"])

    def test_repo_scope_precedes_app_token(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        names = [step.get("name", "") for step in steps]
        scope = steps[names.index("Check task repo scope")]
        app = steps[names.index("Task token (App)")]
        self.assertLess(
            names.index("Check task repo scope"), names.index("Task token (App)")
        )
        self.assertEqual(scope.get("if"), "steps.token_source.outputs.source == 'app'")
        self.assertIn("repo_scope.py", scope["run"])
        self.assertEqual(app.get("if"), "steps.token_source.outputs.source == 'app'")

    def test_repo_scope_pr_fix_exemption_is_narrow(self) -> None:
        """Вариант B: обход immune только для pr-fix + contents:write/pr:read.

        Исключение живёт ровно в одном шаге и одном условии; права токена
        по-прежнему берутся из валидированной спеки, а не из исключения.
        """
        steps = self.doc["jobs"]["task"]["steps"]
        scope = next(s for s in steps if s.get("name") == "Check task repo scope")
        env = scope.get("env") or {}
        self.assertEqual(env.get("KIND"), "${{ steps.validate.outputs.kind }}")
        self.assertEqual(env.get("CONTENTS"), "${{ steps.validate.outputs.contents }}")
        self.assertEqual(
            env.get("PULL_REQUESTS"), "${{ steps.validate.outputs.pull_requests }}"
        )
        run = scope["run"]
        self.assertIn(
            'if [ "$KIND" = "pr-fix" ] && [ "$CONTENTS" = "write" ]'
            ' && [ "$PULL_REQUESTS" = "read" ]; then',
            run,
        )
        self.assertIn('args+=(--pr-fix-repo "$REPO")', run)
        # Ни один другой шаг не получает исключение.
        for step in steps:
            if step is scope:
                continue
            with self.subTest(step=step.get("name")):
                self.assertNotIn("--pr-fix-repo", step.get("run") or "")
        # Нет подмены ключа/scope: App-токен получает права из спеки.
        app = next(s for s in steps if s.get("name") == "Task token (App)")
        self.assertEqual(
            app["with"]["permission-contents"],
            "${{ steps.validate.outputs.contents }}",
        )
        self.assertEqual(
            app["with"]["permission-pull-requests"],
            "${{ steps.validate.outputs.pull_requests }}",
        )

    def test_app_token_is_scoped_to_the_validated_spec(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        app = next(s for s in steps if s.get("name") == "Task token (App)")
        with_block = app["with"]
        self.assertEqual(with_block["app-id"], "${{ secrets.APP_ID }}")
        self.assertEqual(with_block["private-key"], "${{ secrets.APP_PRIVATE_KEY }}")
        self.assertEqual(with_block["owner"], "${{ github.repository_owner }}")
        self.assertEqual(
            with_block["repositories"], "${{ steps.validate.outputs.repo_name }}"
        )
        self.assertEqual(
            with_block["permission-contents"],
            "${{ steps.validate.outputs.contents }}",
        )
        self.assertEqual(
            with_block["permission-pull-requests"],
            "${{ steps.validate.outputs.pull_requests }}",
        )

    def test_effective_token_formula_replaces_every_task_token(self) -> None:
        formula = (
            "${{ secrets.TASK_TOKEN || steps.app-token.outputs.token || github.token }}"
        )
        steps = self.doc["jobs"]["task"]["steps"]
        by_name = {s.get("name"): s for s in steps}
        for name in (
            "Check token scope",
            "Verify push target ref",
            "Push new head (PR kinds)",
        ):
            with self.subTest(step=name):
                self.assertEqual((by_name[name].get("env") or {}).get("TASK_TOKEN"), formula)
        with self.subTest(step="Build prompt from issue (existing path)"):
            self.assertEqual(
                (by_name["Build prompt from issue (existing path)"].get("env") or {}).get(
                    "GH_TOKEN"
                ),
                formula,
            )
        for name in (
            "Checkout target at base SHA (issue)",
            "Checkout target PR head (pr-fix/meta-review)",
        ):
            with self.subTest(step=name):
                self.assertEqual((by_name[name].get("with") or {}).get("token"), formula)

    def test_check_token_scope_rejects_github_source_for_write(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        by_name = {s.get("name"): s for s in steps}
        step = by_name["Check token scope"]
        self.assertEqual(
            step["env"]["TOKEN_SOURCE"],
            "${{ steps.token_source.outputs.source }}",
        )
        self.assertIn('"$TOKEN_SOURCE" = "github"', step["run"])
        # Обе write-области контракта, не только contents.
        self.assertIn('"$CONTENTS" = "write"', step["run"])
        self.assertIn('"$PULL_REQUESTS" = "write"', step["run"])

    def test_chain_never_sees_the_push_token(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        by_name = {s.get("name"): s for s in steps}
        for name in ("Run agent chain (issue)", "Run agent chain (issue-less)"):
            with self.subTest(step=name):
                self.assertNotIn("TASK_TOKEN", by_name[name].get("env") or {})
                self.assertNotIn("TASK_TOKEN", by_name[name].get("run") or "")

    def test_push_ref_checks_open_pr_and_expected_head(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        by_name = {s.get("name"): s for s in steps}
        verify = by_name["Verify push target ref"]
        self.assertEqual(
            verify["env"]["OLD_HEAD"], "${{ steps.validate.outputs.head_sha }}"
        )
        self.assertIn('--expected-head "$OLD_HEAD"', verify["run"])

    def test_no_input_or_secret_interpolation_in_run_blocks(self) -> None:
        for step in self.doc["jobs"]["task"]["steps"]:
            run = step.get("run") or ""
            with self.subTest(step=step.get("name")):
                self.assertNotIn("${{ inputs.", run)
                self.assertNotIn("${{ secrets.", run)

    def test_push_is_not_always_and_requires_successful_chain(self) -> None:
        step = next(
            s for s in self.doc["jobs"]["task"]["steps"]
            if s.get("name") == "Push new head (PR kinds)"
        )
        condition = step["if"]
        self.assertNotIn("always()", condition)
        self.assertIn("chain_noissue.outcome == 'success'", condition)
        # Явно, а не только неявным success(): непросканированный патч не пушится.
        self.assertIn("steps.gitleaks.outcome == 'success'", condition)

    def test_push_verifies_pr_head_ref_before_pushing(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        names = [s.get("name", "") for s in steps]
        verify_index = names.index("Verify push target ref")
        push_index = names.index("Push new head (PR kinds)")
        self.assertLess(verify_index, push_index)
        verify = steps[verify_index]
        self.assertEqual(verify.get("id"), "push_ref")
        run = verify["run"]
        # Живой head ref PR и текущая checkout-ветка сверяются до push.
        self.assertIn("pulls/${PR}", run)
        self.assertIn("rev-parse --abbrev-ref HEAD", run)
        self.assertIn("task_spec.py push-ref", run)
        self.assertIn("pr-json", run)
        self.assertIn("repo-json", run)
        # TASK_TOKEN только через env, не интерполяцией в run и не в логах.
        self.assertIn("TASK_TOKEN", verify["env"])
        self.assertNotIn("${{ secrets.", run)
        self.assertNotIn('echo "${TASK_TOKEN', run)
        self.assertNotIn("echo $TASK_TOKEN", run)
        # Push явно зависит от проверки и не force.
        push = steps[push_index]
        self.assertIn("steps.push_ref.outcome == 'success'", push["if"])
        self.assertNotIn("--force", push["run"])
        self.assertEqual(self.text.count("git -C target push"), 1)

    def test_concurrency_distinguishes_candidate_jobs_and_never_cancels(self) -> None:
        concurrency = self.doc["concurrency"]
        self.assertIn("github.run_id", concurrency["group"])
        # Кандидаты -- разные job'ы одного run: без github.job они бы
        # сериализовались в одной группе.
        self.assertIn("github.job", concurrency["group"])
        self.assertFalse(concurrency["cancel-in-progress"])

    def test_full_upload_only_after_clean_gitleaks(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        uploads = [
            s for s in steps
            if str(s.get("uses", "")).startswith("actions/upload-artifact@")
        ]
        full = [
            s for s in uploads
            if str(s["with"].get("path", "")).rstrip("/") == "out"
        ]
        self.assertEqual(len(full), 1, "exactly one full out/ upload")
        step = full[0]
        # always() остаётся (артефакт нужен и при частичном успехе), но
        # только при чистом gitleaks.
        self.assertIn("always()", step["if"])
        self.assertIn("steps.gitleaks.outcome == 'success'", step["if"])
        name = step["with"]["name"]
        self.assertIn("github.run_id", name)
        self.assertNotIn("inputs.", str(step.get("with")))

    def test_gitleaks_failure_uploads_only_redacted_report(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        gitleaks = next(
            s for s in steps if s.get("name") == "Gitleaks scan agent patch"
        )
        self.assertEqual(gitleaks.get("id"), "gitleaks")
        uploads = [
            s for s in steps
            if str(s.get("uses", "")).startswith("actions/upload-artifact@")
        ]
        diagnostics = [
            s
            for s in uploads
            if str(s["with"].get("path", "")) == "out/gitleaks.json"
        ]
        self.assertEqual(len(diagnostics), 1, "one redacted-report upload")
        self.assertIn("steps.gitleaks.outcome != 'success'", diagnostics[0]["if"])
        # Ни один upload не заливает патч/полный out при провале скана.
        for step in uploads:
            path = str(step["with"].get("path", ""))
            if path == "out/gitleaks.json":
                continue
            with self.subTest(step=step.get("name")):
                self.assertIn("steps.gitleaks.outcome == 'success'", step["if"])

    def test_gitleaks_scan_precedes_uploads(self) -> None:
        steps = self.doc["jobs"]["task"]["steps"]
        gitleaks_index = next(
            i
            for i, s in enumerate(steps)
            if s.get("name") == "Gitleaks scan agent patch"
        )
        for index, step in enumerate(steps):
            if str(step.get("uses", "")).startswith("actions/upload-artifact@"):
                self.assertLess(gitleaks_index, index)

    def test_actions_are_sha_pinned(self) -> None:
        for job in (self.doc.get("jobs") or {}).values():
            for step in job.get("steps") or []:
                uses = step.get("uses")
                if isinstance(uses, str):
                    self.assertRegex(uses, r"^[^@\s]+@[0-9a-f]{40}$")


class LoadSpecFileBoundedReadTest(unittest.TestCase):
    """load_spec_file: размер ДО чтения, чтение не больше MAX+1 байт."""

    def test_load_spec_file_exactly_64k_passes(self) -> None:
        # Ровно MAX_SPEC_BYTES байт валидного JSON — граница принята.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            body = json.dumps({"kind": "pr-fix"})
            self.assertLess(len(body), task_spec.MAX_SPEC_BYTES)
            path.write_text(
                body + " " * (task_spec.MAX_SPEC_BYTES - len(body)),
                encoding="utf-8",
            )
            self.assertEqual(path.stat().st_size, task_spec.MAX_SPEC_BYTES)
            payload = task_spec.load_spec_file(path)
            self.assertEqual(payload["kind"], "pr-fix")

    def test_load_spec_file_over_64k_rejected_same_message(self) -> None:
        # 64К+1: тот же отказ «too large», что и прежде read_bytes().
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_bytes(b" " * (task_spec.MAX_SPEC_BYTES + 1))
            opened: list[Path] = []
            real_open = Path.open

            def spy_open(self: Path, *args: object, **kwargs: object) -> object:
                opened.append(self)
                return real_open(self, *args, **kwargs)  # type: ignore[arg-type]

            with unittest.mock.patch.object(Path, "open", spy_open):
                with self.assertRaises(task_spec.TaskSpecError) as ctx:
                    task_spec.load_spec_file(path)
            self.assertIn("too large", str(ctx.exception))
            self.assertIn(str(task_spec.MAX_SPEC_BYTES), str(ctx.exception))
            # Stat-гейт отсекает 64К+1 ДО чтения: open не должен вызываться.
            self.assertEqual(opened, [])

    def test_load_spec_file_read_size_is_capped(self) -> None:
        # Spy на Path.open: чтение обязано идти с лимитом MAX_SPEC_BYTES+1,
        # безлимитный read_bytes() (size=-1) запрещён. Файл ровно 64К —
        # проходит stat-гейт, поэтому сам факт чтения происходит.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            body = json.dumps({"kind": "pr-fix"})
            self.assertLess(len(body), task_spec.MAX_SPEC_BYTES)
            path.write_text(
                body + " " * (task_spec.MAX_SPEC_BYTES - len(body)),
                encoding="utf-8",
            )
            sizes: list[int] = []
            real_open = Path.open

            def spy_open(self: Path, *args: object, **kwargs: object) -> object:
                handle = real_open(self, *args, **kwargs)  # type: ignore[arg-type]

                class Tracked:
                    def __enter__(inner: object) -> "Tracked":
                        handle.__enter__()  # type: ignore[attr-defined]
                        return inner

                    def __exit__(inner: object, *exc: object) -> bool:
                        return handle.__exit__(*exc)  # type: ignore[attr-defined]

                    def read(inner: object, size: int = -1, /) -> bytes:
                        sizes.append(size)
                        return handle.read(size)  # type: ignore[attr-defined]

                return Tracked()

            with unittest.mock.patch.object(Path, "open", spy_open):
                payload = task_spec.load_spec_file(path)
            self.assertEqual(payload["kind"], "pr-fix")
            self.assertEqual(sizes, [task_spec.MAX_SPEC_BYTES + 1])

    def test_load_spec_file_missing_file_same_error(self) -> None:
        # Отсутствующий файл: прежний TaskSpecError «cannot read spec file».
        with self.assertRaises(task_spec.TaskSpecError) as ctx:
            task_spec.load_spec_file(Path("no-such-spec-file.json"))
        self.assertIn("cannot read spec file", str(ctx.exception))
        self.assertIn("FileNotFoundError", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
