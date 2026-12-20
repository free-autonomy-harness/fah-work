"""No-issue режим агентского прогона по ветке PR (run_chain/run_agent/agent.yml).

Issue-путь остаётся прежним; issue-less прогон:
  * не читает issue (prompt из task-spec, meta без issue);
  * слот ключа берёт из HARNESS_KEY_SLOT, без issue-дискриминатора;
  * отказывает при несовпадении exact head, пустой/capped спеке;
  * не делает ни одного issue-запроса и не печатает секреты.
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

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_chain  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "agent.yml"
REPO = "free-autonomy-harness/fah-work"
BASE = "c" * 40


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True, capture_output=True, check=True,
    ).stdout


def make_base(root: Path) -> tuple[Path, str]:
    base = root / "base"
    base.mkdir()
    git(base, "init", "-q")
    git(base, "config", "user.name", "test")
    git(base, "config", "user.email", "test@local")
    (base / "README.md").write_text("base\n", encoding="utf-8")
    git(base, "add", "-A")
    git(base, "commit", "-qm", "base")
    return base, git(base, "rev-parse", "HEAD").strip()


def canonical_spec(head: str, **overrides: object) -> dict:
    spec = {
        "kind": "pr-fix",
        "repo": REPO,
        "pr": 56,
        "base_sha": BASE,
        "head_sha": head,
        "head_ref": "feat/no-issue",
        "spec": {
            "title": "meta-review reject",
            "summary": "Fix the review points.",
            "points": ["point one"],
            "instruction": "Keep the change scoped.",
        },
    }
    spec.update(overrides)
    return spec


class NoIssueChainTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base, self.head = make_base(self.root)
        self.out = self.root / "out"
        self.out.mkdir()
        self.chain = self.root / "chain.json"
        self.chain.write_text(json.dumps([{
            "name": "only", "provider": "nvidia",
            "model": run_chain.NVIDIA_GLM53_FLASH,
            "key_env": "NVIDIA_API_KEY", "timeout_seconds": 600,
        }]), encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def argv(self, *extra: str) -> list[str]:
        return [
            "--chain", str(self.chain),
            "--base", str(self.base),
            "--workspace", str(self.root / "workspace"),
            "--out", str(self.out),
            "--target", "sandbox",
            "--base-sha", BASE,
            *extra,
        ]

    def _run(self, argv: list[str], *, prompt_capture: dict | None = None):
        def fake_make_patch(base, workspace, patch_path):
            patch_path.write_text("diff --git a/README.md b/README.md\n", encoding="utf-8")
            return patch_path, ["README.md"]

        env = {
            "NVIDIA_API_KEY": "secret",
            "NVIDIA_API_KEY_1": "k1",
            "NVIDIA_API_KEY_2": "k2",
            "HARNESS_KEY_SLOT": "2",
            "HARNESS_KEY_SLOTS": "4",
        }
        with mock.patch.dict(os.environ, env, clear=False), \
                mock.patch.object(run_chain, "preflight_route", return_value={"exit": 0}), \
                mock.patch.object(
                    run_chain, "run_route",
                    return_value={"route": "only", "exit": 0, "error": None},
                ) as runner, \
                mock.patch.object(run_chain, "make_patch", side_effect=fake_make_patch), \
                mock.patch.object(
                    run_chain, "call_orchestrated_subagent",
                    side_effect=lambda *a, **kw: {
                        "status": "completed",
                        "result": "PASS" if kw["kind"] == "review" else "findings",
                    },
                ):
            code = run_chain.main(argv)
        if prompt_capture is not None and runner.call_args is not None:
            prompt_capture["prompt"] = runner.call_args.kwargs["prompt"]
        return code, runner

    def test_issue_path_unchanged(self) -> None:
        """--issue один: прежний путь, meta с issue, слот по issue."""
        prompt = self.root / "prompt.txt"
        prompt.write_text("do the issue", encoding="utf-8")
        code, runner = self._run(self.argv("--prompt", str(prompt), "--issue", "13"))
        self.assertEqual(code, 0)
        runner.assert_called_once()
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["issue"], 13)
        self.assertNotIn("task_kind", meta)
        # HARNESS_KEY_SLOT приоритетен и на issue-пути.
        self.assertEqual(meta["key_slot"], 2)

    def test_prompt_is_required_with_issue(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            self._run(self.argv("--issue", "13"))
        self.assertEqual(raised.exception.code, 2)

    def test_issue_and_spec_are_mutually_exclusive(self) -> None:
        spec = json.dumps(canonical_spec(self.head))
        with self.assertRaises(SystemExit) as raised:
            run_chain._main(self.argv("--issue", "13", "--task-spec", spec))
        self.assertEqual(raised.exception.code, 2)

    def test_neither_issue_nor_spec_is_rejected(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            run_chain._main(self.argv())
        self.assertEqual(raised.exception.code, 2)

    def test_task_spec_runs_without_issue(self) -> None:
        captured: dict = {}
        code, _ = self._run(
            self.argv("--task-spec", json.dumps(canonical_spec(self.head))),
            prompt_capture=captured,
        )
        self.assertEqual(code, 0)
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertNotIn("issue", meta)
        self.assertEqual(meta["task_kind"], "pr-fix")
        self.assertEqual(meta["pr"], 56)
        self.assertEqual(meta["head_sha"], self.head)
        self.assertEqual(meta["key_slot"], 2)
        # Prompt из спеки: plan -> implement на ветке PR.
        self.assertIn("# Review-fix:", captured["prompt"])
        self.assertIn("plan", captured["prompt"])
        self.assertIn("implement", captured["prompt"])

    def test_task_spec_from_file(self) -> None:
        spec_path = self.root / "spec.json"
        spec_path.write_text(json.dumps(canonical_spec(self.head)), encoding="utf-8")
        code, _ = self._run(self.argv("--task-spec", str(spec_path)))
        self.assertEqual(code, 0)
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertNotIn("issue", meta)

    def test_review_fix_spec_alias(self) -> None:
        captured: dict = {}
        payload = {
            "kind": "review-fix-spec",
            "repo": REPO,
            "pr": 56,
            "head_sha": self.head,
            "head_ref": "feat/no-issue",
            "base_sha": BASE,
            "spec": {
                "title": "reject",
                "summary": "fix",
                "points": ["p"],
                "instruction": "i",
            },
        }
        code, _ = self._run(
            self.argv("--review-fix-spec", json.dumps(payload)),
            prompt_capture=captured,
        )
        self.assertEqual(code, 0)
        self.assertIn("# Review-fix:", captured["prompt"])

    def test_exact_head_mismatch_refuses_before_model(self) -> None:
        spec = canonical_spec("a" * 40)
        code, runner = self._run(self.argv("--task-spec", json.dumps(spec)))
        self.assertEqual(code, 1)
        runner.assert_not_called()
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "failed")
        self.assertIn("not the expected head", meta["error"])

    def test_expected_head_mismatch_with_spec_refuses(self) -> None:
        code, runner = self._run(
            self.argv(
                "--task-spec", json.dumps(canonical_spec(self.head)),
                "--expected-head", "b" * 40,
            )
        )
        self.assertEqual(code, 1)
        runner.assert_not_called()

    def test_expected_head_match_allows_run(self) -> None:
        code, _ = self._run(
            self.argv(
                "--task-spec", json.dumps(canonical_spec(self.head)),
                "--expected-head", self.head,
            )
        )
        self.assertEqual(code, 0)

    def test_empty_spec_fails_closed(self) -> None:
        code, runner = self._run(self.argv("--task-spec", "{}"))
        self.assertEqual(code, 1)
        runner.assert_not_called()
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "failed")

    def test_empty_spec_argument_fails_closed(self) -> None:
        # Пробельная спека = отсутствие спеки: без --issue это ошибка режима.
        with self.assertRaises(SystemExit) as raised:
            self._run(self.argv("--task-spec", "   "))
        self.assertEqual(raised.exception.code, 2)

    def test_capped_review_fix_spec_is_refused(self) -> None:
        payload = {
            "kind": "review-fix-spec",
            "repo": REPO,
            "pr": 56,
            "head_sha": self.head,
            "head_ref": "feat/no-issue",
            "spec": {"title": "t", "summary": "s", "capped": True},
        }
        code, runner = self._run(self.argv("--review-fix-spec", json.dumps(payload)))
        self.assertEqual(code, 1)
        runner.assert_not_called()
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertIn("capped", meta["error"])

    def test_secret_form_is_not_echoed(self) -> None:
        """Незамаскированный секрет в спеке: ошибка без значения."""
        secret = "ghp_" + "A" * 30
        spec = canonical_spec(self.head)
        spec["spec"]["summary"] = secret
        code, runner = self._run(self.argv("--task-spec", json.dumps(spec)))
        self.assertEqual(code, 1)
        runner.assert_not_called()
        meta_text = (self.out / "meta.json").read_text(encoding="utf-8")
        self.assertNotIn(secret, meta_text)
        self.assertIn("github-token", meta_text)

    def test_no_issue_slot_without_discriminator(self) -> None:
        from scripts import key_slots

        env = {"NVIDIA_API_KEY": "k", "HARNESS_KEY_SLOT": "3", "HARNESS_KEY_SLOTS": "4"}
        info = key_slots.apply_key_slot(None, env)
        self.assertEqual(info["slot"], 3)
        self.assertEqual(info["slots"], 4)
        env.pop("HARNESS_KEY_SLOT")
        info = key_slots.apply_key_slot(None, env)
        self.assertEqual(info["slot"], 1)


class AgentWorkflowNoIssueTest(unittest.TestCase):
    """Workflow-инварианты: два режима, concurrency по head, без issue-шагов."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        cls.on = cls.doc.get("on", cls.doc.get(True))
        cls.steps = {step.get("name"): step for step in cls.doc["jobs"]["agent"]["steps"]}

    def run_step(self, name: str, root: Path, env: dict | None = None):
        merged = dict(os.environ)
        merged.pop("PYTHONPATH", None)
        merged.update(env or {})
        return subprocess.run(
            ["bash", "-c", self.steps[name]["run"]],
            cwd=root, capture_output=True, text=True, env=merged, check=False,
        )

    def test_task_spec_input_declared_optional(self) -> None:
        inputs = self.on["workflow_dispatch"]["inputs"]
        self.assertIn("task_spec", inputs)
        self.assertFalse(inputs["task_spec"]["required"])
        self.assertFalse(inputs["issue"]["required"])

    def test_concurrency_distinguishes_pr_head(self) -> None:
        group = self.doc["concurrency"]["group"]
        self.assertIn("inputs.issue", group)
        self.assertIn("inputs.base_sha", group)

    def test_two_modes_are_mutually_exclusive(self) -> None:
        mode = self.steps["Resolve run mode"]
        self.assertIn("mutually exclusive", mode["run"])
        self.assertIn("echo \"mode=issue\"", mode["run"])
        self.assertIn("echo \"mode=task\"", mode["run"])

    def test_issue_only_steps_are_gated(self) -> None:
        for name in ("Build prompt", "Report agent started"):
            with self.subTest(step=name):
                self.assertEqual(
                    self.steps[name]["if"], "steps.mode.outputs.mode == 'issue'"
                )

    def test_issue_token_is_not_created_in_task_mode(self) -> None:
        self.assertEqual(
            self.steps["Issue token"]["if"], "steps.mode.outputs.mode == 'issue'"
        )

    def test_task_mode_checkout_is_the_pr_branch_with_exact_head(self) -> None:
        checkout = self.steps["Checkout PR head branch"]
        self.assertEqual(checkout["if"], "steps.mode.outputs.mode == 'task'")
        self.assertEqual(checkout["with"]["ref"], "${{ steps.spec.outputs.checkout_ref }}")
        verify = self.steps["Verify exact PR head"]
        self.assertIn("git -C target rev-parse HEAD", verify["run"])
        self.assertIn("EXPECTED", verify["env"])

    def test_task_prompt_does_not_read_issue(self) -> None:
        # В task-режиме ни один шаг не ходит в issue: prompt собирает
        # run_chain из спеки, fetch_issue остаётся только в issue-пути.
        for name, step in self.steps.items():
            run = step.get("run") or ""
            if "fetch_issue" in run:
                with self.subTest(step=name):
                    self.assertEqual(step.get("if"), "steps.mode.outputs.mode == 'issue'")

    def test_run_step_passes_spec_and_expected_head(self) -> None:
        run_step = self.steps["Run Hermes model chain"]
        self.assertIn("TASK_SPEC", run_step["env"])
        self.assertIn('export EXPECTED_HEAD="$BASE_SHA"', run_step["run"])
        self.assertIn('"$TASK_SPEC"', run_step["run"])

    # --- шаги workflow гоняются как есть в фейковом workspace -------------

    def fake_workspace(self, root: Path) -> None:
        (root / "work").symlink_to(ROOT, target_is_directory=True)
        target = root / "target"
        target.mkdir()
        git(target, "init", "-q")
        git(target, "config", "user.name", "test")
        git(target, "config", "user.email", "test@local")
        (target / "README.md").write_text("x\n", encoding="utf-8")
        git(target, "add", "-A")
        git(target, "commit", "-qm", "head")

    def resolve_mode(self, root: Path, issue: str, spec: str) -> tuple[int, str]:
        output = root / "mode.out"
        output.write_text("", encoding="utf-8")
        result = self.run_step(
            "Resolve run mode",
            root,
            {
                "ISSUE": issue,
                "TASK_SPEC": spec,
                "TARGET_REPO": REPO,
                "BASE_SHA": "a" * 40,
                "ISSUE_REPO": "free-autonomy-harness/fah-core",
                "GITHUB_OUTPUT": str(output),
            },
        )
        return result.returncode, output.read_text(encoding="utf-8")

    def test_mode_step_selects_exactly_one_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            code, written = self.resolve_mode(root, "13", "")
            self.assertEqual(code, 0)
            self.assertIn("mode=issue", written)
            code, written = self.resolve_mode(
                root, "", json.dumps({"kind": "pr-fix"})
            )
            self.assertEqual(code, 0)
            self.assertIn("mode=task", written)
            code, _ = self.resolve_mode(root, "13", json.dumps({"kind": "pr-fix"}))
            self.assertNotEqual(code, 0)
            code, _ = self.resolve_mode(root, "", "  ")
            self.assertNotEqual(code, 0)

    def test_spec_step_validates_and_exports_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            head = git(root / "target", "rev-parse", "HEAD").strip()
            output = root / "spec.out"
            output.write_text("", encoding="utf-8")
            spec = canonical_spec(head)
            result = self.run_step(
                "Materialize and validate task spec",
                root,
                {
                    "TASK_SPEC": json.dumps(spec),
                    "TARGET_REPO": REPO,
                    "GITHUB_REPOSITORY_OWNER": "free-autonomy-harness",
                    "GITHUB_OUTPUT": str(output),
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            written = output.read_text(encoding="utf-8")
            self.assertIn(f"head_sha={head}", written)
            self.assertIn("checkout_ref=feat/no-issue", written)
            stored = json.loads((root / "out" / "task-spec.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["kind"], "pr-fix")
            self.assertIsNone(stored["issue"])
            self.assertEqual(stored["pr"], 56)

    def test_spec_step_rejects_foreign_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            head = git(root / "target", "rev-parse", "HEAD").strip()
            output = root / "spec.out"
            output.write_text("", encoding="utf-8")
            result = self.run_step(
                "Materialize and validate task spec",
                root,
                {
                    "TASK_SPEC": json.dumps(canonical_spec(head)),
                    "TARGET_REPO": "free-autonomy-harness/other",
                    "GITHUB_REPOSITORY_OWNER": "free-autonomy-harness",
                    "GITHUB_OUTPUT": str(output),
                },
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("does not match target_repo", result.stderr)

    def test_exact_head_step_rejects_moved_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            actual = git(root / "target", "rev-parse", "HEAD").strip()
            result = self.run_step(
                "Verify exact PR head",
                root,
                {"EXPECTED": actual, "BASE_SHA": actual},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            result = self.run_step(
                "Verify exact PR head",
                root,
                {"EXPECTED": "a" * 40, "BASE_SHA": "a" * 40},
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("!= spec head_sha", result.stderr)
            result = self.run_step(
                "Verify exact PR head",
                root,
                {"EXPECTED": actual, "BASE_SHA": "a" * 40},
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("exact head required", result.stderr)



if __name__ == "__main__":
    unittest.main()
