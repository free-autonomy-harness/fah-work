"""task-runner.yml: бюджет цепочки по виду задачи.

Живой инцидент: run 51340417912, job agent-run с 13:11Z -- review-fix
(pr-fix) висел часами при дефолтном бюджете 19800s, сжигая провайдерные
попытки. pr-fix обязан получать короткий бюджет с явным abort; issue-режим
сохраняет прежний дефолт.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TASK_RUNNER = ROOT / ".github" / "workflows" / "task-runner.yml"


def load() -> dict:
    return yaml.safe_load(TASK_RUNNER.read_text(encoding="utf-8")) or {}


def steps_by_id(doc: dict) -> dict[str, dict]:
    steps = doc["jobs"]["task"]["steps"]
    return {step["id"]: step for step in steps if step.get("id")}


class TaskRunnerChainBudgetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = load()
        self.steps = steps_by_id(self.doc)

    def test_pr_fix_budget_is_shorter_than_default(self) -> None:
        env = self.steps["budget"]["env"]
        self.assertIn("HARNESS_PR_FIX_CHAIN_BUDGET_SECONDS", env["PR_FIX_BUDGET"])
        self.assertIn("HARNESS_CHAIN_BUDGET_SECONDS", env["DEFAULT_BUDGET"])
        pr_fix = int(re.search(r"\|\|\s*'(\d+)'", env["PR_FIX_BUDGET"]).group(1))
        default = int(re.search(r"\|\|\s*'(\d+)'", env["DEFAULT_BUDGET"]).group(1))
        # Harness² в шаблоне: 2 кандидата + assembler не влезают в прежний час.
        self.assertEqual(pr_fix, 10800)
        self.assertEqual(default, 19800)
        self.assertLess(pr_fix, default)

    def test_budget_step_only_skips_issue_kind(self) -> None:
        self.assertEqual(
            self.steps["budget"]["if"], "steps.validate.outputs.kind != 'issue'"
        )

    def test_pr_fix_selects_short_budget_and_strict_abort(self) -> None:
        script = self.steps["budget"]["run"]
        self.assertIn('if [ "$KIND" = "pr-fix" ]', script)
        self.assertIn('budget="$PR_FIX_BUDGET"', script)
        self.assertIn("strict=1", script)
        # Мусор/ноль в vars не должен молча становиться бюджетом.
        self.assertIn("*[!0-9]*", script)
        self.assertIn('"$budget" -le 0', script)

    def test_template_enables_harness2_by_default(self) -> None:
        # Схема (2 кандидата + assembler) обязана работать в каждом вызове
        # шаблона; выключение — только явный vars.HARNESS2_ENABLED=0.
        for step_id in ("chain_issue", "chain_noissue"):
            env = self.steps[step_id]["env"]
            self.assertIn("|| '1'", env["HARNESS2_ENABLED"], step_id)
            self.assertIn("fah-shell/scripts/candidate_report.py", env["HARNESS2_CANDIDATE_REPORT"])
        steps = {s.get("name"): s for s in self.doc["jobs"]["task"]["steps"]}
        self.assertIn("Checkout fah-shell candidate report", steps)
        self.assertEqual(steps["Checkout fah-shell candidate report"].get("continue-on-error"), True)
        # Жёсткий pre-publish require убран: bench/report не блокирует публикацию.
        self.assertNotIn("Require candidate_report.py", steps)

    def test_agent_bench_checkout_not_skipped_when_var_unset(self) -> None:
        # Живой инцидент 2026-12-26 (run 51922622362): шаги чекаута
        # fah-shell в agent.yml скипались при unset vars.HARNESS2_ENABLED
        # (loose-сравнение '' != '0' в GH expressions ложно), из-за чего
        # bench падал с отсутствующим candidate_report.py. Форма условия
        # обязана совпадать с bench-шагом: (vars.X || '1') != '0'.
        agent = yaml.safe_load(
            (ROOT / ".github" / "workflows" / "agent.yml").read_text(encoding="utf-8")
        ) or {}
        steps = agent["jobs"]["agent"]["steps"]
        by_name = {s.get("name"): s for s in steps}
        for name in (
            "Fah-shell read token",
            "Checkout fah-shell candidate report",
            "Require candidate_report.py",
        ):
            self.assertIn("(vars.HARNESS2_ENABLED || '1') != '0'", by_name[name].get("if", ""), name)
        bench = by_name["Bench report (Harness², post-publish)"]["run"]
        self.assertIn("candidate_report.py missing; bench skipped", bench)

    def test_issue_less_chain_starts_subagent_monitor(self) -> None:
        # Регрессия: issue-less путь шёл в run_chain.py мимо run_agent.sh —
        # единственного места старта subagent_monitor. Explore/subagent
        # запросы никто не обрабатывал, все review-fix умирали по deadline.
        script = self.steps["chain_noissue"]["run"]
        # P2 №12: монитор запускается обёрткой `python3 -` через heredoc-stdin
        # (ключ из env, --api-key внутри интерпретатора), а не прямым путём
        # к subagent_monitor.py с ключом в argv.
        self.assertIn("from scripts import subagent_monitor", script)
        self.assertIn("--workspace", script)
        self.assertIn("trap cleanup_monitor EXIT", script)
        self.assertIn("python3 work/scripts/run_chain.py", script)
        # Монитор стартует строго до run_chain.
        self.assertLess(
            script.index("from scripts import subagent_monitor"),
            script.index("python3 work/scripts/run_chain.py"),
        )

    def test_issue_less_chain_uses_resolved_budget_and_abort(self) -> None:
        env = self.steps["chain_noissue"]["env"]
        self.assertEqual(
            env["HARNESS_CHAIN_BUDGET_SECONDS"], "${{ steps.budget.outputs.budget }}"
        )
        self.assertEqual(
            env["HARNESS_CHAIN_BUDGET_ABORT"], "${{ steps.budget.outputs.strict }}"
        )

    def test_issue_chain_budget_is_unchanged(self) -> None:
        env = self.steps["chain_issue"]["env"]
        self.assertEqual(
            env["HARNESS_CHAIN_BUDGET_SECONDS"],
            "${{ vars.HARNESS_CHAIN_BUDGET_SECONDS || '19800' }}",
        )
        self.assertNotIn("HARNESS_CHAIN_BUDGET_ABORT", env)
        self.assertNotIn("HARNESS_PR_FIX_CHAIN_BUDGET_SECONDS", str(env))

    def test_bench_report_after_publish_non_blocking(self) -> None:
        # Бенч Harness² после каждого прогона, но после публикации: в
        # task-runner — после Push new head и до Upload task output;
        # continue-on-error, чтобы бенч не мог откатить результат.
        steps = self.doc["jobs"]["task"]["steps"]
        names = [step.get("name") for step in steps]
        bench = next(
            s for s in steps if s.get("name") == "Bench report (Harness², post-publish)"
        )
        self.assertIs(bench.get("continue-on-error"), True)
        self.assertLess(names.index("Push new head (PR kinds)"), names.index(bench["name"]))
        self.assertLess(names.index(bench["name"]), names.index("Upload task output"))
        self.assertIn("candidate_report.py", bench["run"])
        self.assertIn("out/harness2", bench["run"])
        self.assertIn("out/bench", bench["run"])

        agent_path = ROOT / ".github" / "workflows" / "agent.yml"
        agent_doc = yaml.safe_load(agent_path.read_text(encoding="utf-8")) or {}
        agent_steps = agent_doc["jobs"]["agent"]["steps"]
        agent_names = [s.get("name") for s in agent_steps]
        agent_bench = next(
            s
            for s in agent_steps
            if s.get("name") == "Bench report (Harness², post-publish)"
        )
        self.assertIs(agent_bench.get("continue-on-error"), True)
        self.assertLess(
            agent_names.index("Gitleaks scan agent patch"),
            agent_names.index(agent_bench["name"]),
        )
        self.assertLess(
            agent_names.index(agent_bench["name"]),
            agent_names.index("Upload harness output"),
        )
        self.assertIn("candidate_report.py", agent_bench["run"])
        self.assertIn("out/bench", agent_bench["run"])

    def test_push_head_requires_chain_success(self) -> None:
        """Abort (exit!=0) не патчит PR: push-шаг без always() и только success."""
        steps = self.doc["jobs"]["task"]["steps"]
        push = next(s for s in steps if s.get("name") == "Push new head (PR kinds)")
        condition = str(push.get("if") or "")
        self.assertIn("steps.chain_noissue.outcome == 'success'", condition)
        self.assertNotIn("always()", condition)
        self.assertNotIn("failure()", condition)


if __name__ == "__main__":
    unittest.main()
