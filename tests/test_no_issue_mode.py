"""No-issue режим агентского прогона по ветке PR (run_chain/run_agent/agent.yml).

Issue-путь остаётся прежним; issue-less прогон:
  * не читает issue (prompt из task-spec, meta без issue);
  * слот ключа берёт из HARNESS_KEY_SLOT, без issue-дискриминатора;
  * отказывает при несовпадении exact head, пустой/capped спеке;
  * не делает ни одного issue-запроса и не печатает секреты.
"""
from __future__ import annotations

import contextlib
import io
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
            "model": run_chain.NVIDIA_NEMOTRON,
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
            "HARNESS2_ENABLED": "0",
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

    def test_meta_review_task_spec_uses_the_unified_prompt(self) -> None:
        """Meta-review с head_ref -- тот же task_spec-контекст, не review-fix."""
        captured: dict = {}
        payload = canonical_spec(
            self.head,
            kind="meta-review",
            token_scope={"pull_requests": "write"},
            spec={
                "title": "meta-review reject",
                "summary": "Fix the review points.",
                "points": ["point one"],
                "instruction": "Keep the change scoped.",
                "capped": False,
                "review_run_id": None,
                "details_url": None,
            },
        )
        code, _ = self._run(
            self.argv("--task-spec", json.dumps(payload)),
            prompt_capture=captured,
        )
        self.assertEqual(code, 0)
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["task_kind"], "meta-review")
        self.assertNotIn("# Review-fix:", captured["prompt"])
        self.assertIn("# Задача: meta-review reject", captured["prompt"])
        self.assertIn("Это meta-review по PR", captured["prompt"])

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

    def test_task_mode_sha_discriminator_selects_q1_key(self) -> None:
        """BLOCKER B1: task-режим передаёт SHA (inputs.base_sha) селектору.

        Раньше ``int(sha)`` ронял шаг селектора при живых Q1-ключах — job
        task никогда не стартовал. Локальная репродукция live-гейта: тот же
        вызов, что в plan (agent.yml, шаг nvidia-key), env-режим allowlist,
        SHA вместо issue → exit 0 и стабильное имя ключа.
        """
        from scripts import key_slots

        sha = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4"
        argv = [
            "select-queue", "--queue", "issue",
            "--discriminator", sha, "--config", "no-such-fah.config.yml",
        ]
        env = {
            "NVIDIA_API_KEY": "k-base",
            "NVIDIA_API_KEY_1": "k1",
            "NVIDIA_API_KEY_3": "k3",
        }
        output = tempfile.TemporaryDirectory()
        try:
            github_output = Path(output.name) / "github-output.txt"
            results = []
            for _ in range(2):
                github_output.write_text("", encoding="utf-8")
                stdout, stderr = io.StringIO(), io.StringIO()
                with mock.patch.dict(os.environ, env, clear=True), \
                        mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(github_output)}), \
                        contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(stderr):
                    code = key_slots.select_queue_cli(argv)
                self.assertEqual(code, 0, stderr.getvalue())
                self.assertNotIn("k-base", stderr.getvalue())
                results.append(github_output.read_text(encoding="utf-8"))
            self.assertEqual(results[0], results[1])
            self.assertRegex(results[0], r"^name=NVIDIA_API_KEY(_[13])?\n$")
        finally:
            output.cleanup()


class AgentWorkflowNoIssueTest(unittest.TestCase):
    """W5: режимы agent.yml; task-режим делегирует в task-runner.

    Issue-путь остаётся в job agent, task-режим -- reusable workflow task.
    Сами проверки спеки/exact head/push живут в task-runner.yml и покрыты
    test_task_spec.py::WorkflowContractTest и test_task_runner_push.py.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        cls.on = cls.doc.get("on", cls.doc.get(True))
        cls.plan_steps = {
            step.get("name"): step for step in cls.doc["jobs"]["plan"]["steps"]
        }
        cls.agent_steps = {
            step.get("name"): step for step in cls.doc["jobs"]["agent"]["steps"]
        }
        cls.task_job = cls.doc["jobs"]["task"]

    def run_step(self, step: dict, root: Path, env: dict | None = None):
        merged = dict(os.environ)
        merged.pop("PYTHONPATH", None)
        merged.update(env or {})
        return subprocess.run(
            ["bash", "-c", step["run"]],
            cwd=root, capture_output=True, text=True, env=merged, check=False,
        )

    def test_task_spec_input_declared_optional(self) -> None:
        inputs = self.on["workflow_dispatch"]["inputs"]
        self.assertIn("task_spec", inputs)
        self.assertFalse(inputs["task_spec"]["required"])
        self.assertFalse(inputs["issue"]["required"])

    def test_task_spec_input_documents_inline_only(self) -> None:
        # Делегирование в task-runner: путь к файлу не поддерживается
        # (fresh checkout чужого job не видит исходный файл).
        description = self.on["workflow_dispatch"]["inputs"]["task_spec"]["description"]
        self.assertIn("inline only", description)
        self.assertIn("не поддерживает", description)

    def test_concurrency_distinguishes_pr_head(self) -> None:
        group = self.doc["concurrency"]["group"]
        self.assertIn("inputs.issue", group)
        self.assertIn("inputs.base_sha", group)

    def test_plan_resolves_mode_before_tokens(self) -> None:
        plan = self.doc["jobs"]["plan"]
        self.assertEqual(plan["outputs"]["mode"], "${{ steps.mode.outputs.mode }}")
        mode = self.plan_steps["Resolve run mode"]
        self.assertIn("mutually exclusive", mode["run"])
        self.assertIn("echo \"mode=issue\"", mode["run"])
        self.assertIn("echo \"mode=task\"", mode["run"])
        # Mode решается до любых токенов: в plan их нет вообще.
        for step in plan["steps"]:
            with self.subTest(step=step.get("name")):
                self.assertNotIn("create-github-app-token", str(step.get("uses") or ""))

    def test_agent_job_is_issue_only(self) -> None:
        agent = self.doc["jobs"]["agent"]
        self.assertEqual(agent["needs"], "plan")
        self.assertIn("needs.plan.outputs.mode == 'issue'", agent["if"])
        self.assertIn("refs/heads/main", agent["if"])

    def test_task_job_is_task_only(self) -> None:
        job = self.task_job
        self.assertEqual(job["needs"], "plan")
        self.assertIn("needs.plan.outputs.mode == 'task'", job["if"])
        self.assertIn("refs/heads/main", job["if"])
        self.assertNotIn("always()", job["if"])

    def test_task_job_delegates_to_task_runner(self) -> None:
        job = self.task_job
        self.assertEqual(job["uses"], "./.github/workflows/task-runner.yml")
        self.assertEqual(job["with"]["task_spec_json"], "${{ inputs.task_spec }}")
        self.assertEqual(
            set(job["secrets"]),
            {"APP_ID", "APP_PRIVATE_KEY", "NVIDIA_API_KEY", "SUBQ_API_KEY"},
        )
        self.assertEqual(
            job["permissions"], {"contents": "read", "actions": "read"}
        )
        self.assertNotIn("runs-on", job)
        self.assertNotIn("steps", job)

    def test_task_job_passes_selector_chosen_key(self) -> None:
        """Task-режим получает ключ из Q1-селектора очереди в plan, не ручной слот."""
        key = self.task_job["secrets"]["NVIDIA_API_KEY"]
        # Динамический выбор: секрет передаётся по ИМЕНИ из outputs шага
        # nvidia-key (job plan); ручной формат NVIDIA_API_KEY_<slot> и
        # legacy-одиночка удалены (fail-closed: пустая Q1 роняет plan).
        self.assertEqual(key, "${{ secrets[needs.plan.outputs.nvidia_key_secret] }}")
        self.assertNotIn("format('NVIDIA_API_KEY_", key)
        self.assertNotIn("needs.plan.outputs.slots == '1'", key)
        self.assertNotIn("|| ''", key)

    def test_task_job_never_passes_token_or_raw_secrets(self) -> None:
        job = self.task_job
        self.assertNotIn("TASK_TOKEN", job.get("secrets") or {})
        for name, value in (job.get("with") or {}).items():
            with self.subTest(input=name):
                self.assertNotIn("${{ secrets.", str(value))

    def test_agent_job_has_no_task_only_steps(self) -> None:
        for name in (
            "Materialize and validate task spec",
            "Checkout PR head branch",
            "Verify exact PR head",
        ):
            with self.subTest(step=name):
                self.assertNotIn(name, self.agent_steps)
        run_step = self.agent_steps["Run Hermes model chain"]
        self.assertNotIn("TASK_SPEC", run_step["env"])
        self.assertNotIn("EXPECTED_HEAD", run_step["run"])
        self.assertNotIn("$TASK_SPEC", run_step["run"])

    def test_issue_path_steps_keep_their_behavior(self) -> None:
        # Job уже гейтится mode == 'issue': у issue-шагов нет своих if.
        for name in ("Issue token", "Build prompt", "Report agent started"):
            with self.subTest(step=name):
                self.assertNotIn("if", self.agent_steps[name])
        checkout = self.agent_steps["Checkout target at base SHA"]
        self.assertNotIn("if", checkout)
        self.assertEqual(checkout["with"]["ref"], "${{ inputs.base_sha }}")
        self.assertIn("fetch_issue.py", self.agent_steps["Build prompt"]["run"])
        self.assertIn("progress.py", self.agent_steps["Report agent started"]["run"])

    def test_single_push_lives_in_task_runner(self) -> None:
        self.assertNotIn("git push", WORKFLOW.read_text(encoding="utf-8"))
        runner = (ROOT / ".github" / "workflows" / "task-runner.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("git -C target push push", runner)

    def test_delegated_template_owns_spec_validation_and_exact_head(self) -> None:
        runner = yaml.safe_load(
            (ROOT / ".github" / "workflows" / "task-runner.yml").read_text(
                encoding="utf-8"
            )
        )
        steps = runner["jobs"]["task"]["steps"]
        names = [step.get("name", "") for step in steps]
        validate = names.index("Validate task spec")
        checkout = next(i for i, n in enumerate(names) if n.startswith("Checkout target"))
        self.assertLess(validate, checkout)
        verify = next(step for step in steps if step.get("name") == "Verify checked-out head")
        self.assertIn("git -C target rev-parse HEAD", verify["run"])
        self.assertIn("EXPECTED", verify["run"])

    # --- шаг mode гоняется как есть ---------------------------------------

    def resolve_mode(self, root: Path, issue: str, spec: str) -> tuple[int, str]:
        output = root / "mode.out"
        output.write_text("", encoding="utf-8")
        result = self.run_step(
            self.plan_steps["Resolve run mode"],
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

    def test_mode_step_requires_target_and_base_only_for_issue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "mode.out"
            output.write_text("", encoding="utf-8")
            # Task-режим: repo/base живут в task-spec, plan их не требует.
            result = self.run_step(
                self.plan_steps["Resolve run mode"],
                root,
                {
                    "ISSUE": "",
                    "TASK_SPEC": json.dumps({"kind": "pr-fix"}),
                    "TARGET_REPO": "",
                    "BASE_SHA": "",
                    "ISSUE_REPO": "",
                    "GITHUB_OUTPUT": str(output),
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("mode=task", output.read_text(encoding="utf-8"))
            # Issue-режим: прежний fail-closed до токенов и checkout'а.
            output.write_text("", encoding="utf-8")
            result = self.run_step(
                self.plan_steps["Resolve run mode"],
                root,
                {
                    "ISSUE": "13",
                    "TASK_SPEC": "",
                    "TARGET_REPO": "",
                    "BASE_SHA": "",
                    "ISSUE_REPO": "free-autonomy-harness/fah-core",
                    "GITHUB_OUTPUT": str(output),
                },
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "target_repo and base_sha are required in issue mode", result.stderr
            )

    def test_target_and_base_are_optional_inputs(self) -> None:
        inputs = self.on["workflow_dispatch"]["inputs"]
        for name in ("target_repo", "base_sha"):
            with self.subTest(input=name):
                self.assertFalse(inputs[name]["required"])
                self.assertEqual(inputs[name].get("default"), "")
                self.assertIn("issue mode", inputs[name]["description"])

    def test_task_mode_warns_about_ignored_inputs(self) -> None:
        step = self.plan_steps["Warn ignored task-mode inputs"]
        self.assertIn("steps.mode.outputs.mode == 'task'", step["if"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.run_step(
                step,
                root,
                {
                    "LLM": "freellmapi",
                    "VERIFY_JSON": '[{"check": "pytest"}]',
                    "MEMORY_MODE": "playbook",
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in ("llm", "verify_json", "memory_mode"):
                self.assertIn(f"::warning::input {name}", result.stdout)
            # Дефолты issue-only входов предупреждений не дают.
            result = self.run_step(
                step,
                root,
                {"LLM": "", "VERIFY_JSON": "[]", "MEMORY_MODE": "shadow"},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("::warning::", result.stdout)


if __name__ == "__main__":
    unittest.main()
