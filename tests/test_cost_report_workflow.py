"""Регрессия: workflow не должен отдавать `owner/name` в `repositories:`.

Живой баг (2026-12-04, run `47311980202`): в `work / cost-report` шаг
`actions/create-github-app-token` получал `repositories: owner/name` и
падал с «Token is not set» — токен не создавался, отчёт не приклеивался.

Правило: в `repositories:` всегда ИМЯ репо (после `##*/`), а `owner:`
задаётся отдельно. Проверяем это по тексту workflow, чтобы регрессия
не вернулась тихо. Immune-список берётся из repo_scope.py
(DEFAULT_IMMUNE_LIST), а не из литерала в YAML.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import repo_scope  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "cost-report.yml"


class CostReportWorkflowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.text = WORKFLOW.read_text(encoding="utf-8")
        self.doc = yaml.safe_load(self.text)
        # YAML 1.1: ключ `on` парсится как True — берём как есть, так и так.
        self.on = self.doc.get("on", self.doc.get(True, {}))

    def test_workflow_exists_and_is_valid_yaml(self) -> None:
        self.assertIn("workflow_dispatch", self.on)
        inputs = self.on["workflow_dispatch"]["inputs"]
        for name in ("run_id", "issue_repo", "issue"):
            self.assertIn(name, inputs)

    def test_repositories_uses_validated_repo_name(self) -> None:
        """`repositories:` не должен получать owner/name напрямую."""
        self.assertNotIn("repositories: ${{ inputs.issue_repo }}", self.text)
        self.assertIn("repositories: ${{ steps.core.outputs.name }}", self.text)
        # Валидация owner/immune и вырезание имени — единый helper.
        self.assertIn("scripts/repo_scope.py", self.text)
        self.assertNotIn("${ISSUE_REPO##*/}", self.text)

    def test_issue_repo_is_validated_before_token(self) -> None:
        steps = self.doc["jobs"]["report"]["steps"]
        ids = [step.get("id") for step in steps]
        self.assertLess(ids.index("core"), next(
            i for i, step in enumerate(steps)
            if str(step.get("uses", "")).startswith("actions/create-github-app-token")
        ))
        validate = next(step for step in steps if step.get("id") == "core")
        self.assertEqual(validate["env"]["ISSUE_REPO"], "${{ inputs.issue_repo }}")
        self.assertEqual(validate["env"]["OWNER"], "${{ github.repository_owner }}")
        # Единый источник immune-списка: DEFAULT_IMMUNE_LIST из repo_scope.py.
        self.assertEqual(
            validate["env"]["IMMUNE_LIST"], "${{ steps.immune.outputs.list }}"
        )
        immune = next(step for step in steps if step.get("id") == "immune")
        self.assertIn("--print-immune-list", immune["run"])
        self.assertIn("scripts/repo_scope.py", immune["run"])
        self.assertLess(ids.index("immune"), ids.index("core"))
        entries = repo_scope.DEFAULT_IMMUNE_REPOS
        for role_repo in (
            "free-autonomy-harness/fah-verify",
            "free-autonomy-harness/fah-manage-settings",
            "free-autonomy-harness/fah-proxy",
        ):
            self.assertIn(role_repo, entries)
        self.assertEqual(
            repo_scope.DEFAULT_IMMUNE_LIST, ",".join(repo_scope.DEFAULT_IMMUNE_REPOS)
        )

    def test_token_step_declares_owner_separately(self) -> None:
        steps = self.doc["jobs"]["report"]["steps"]
        token_steps = [
            step for step in steps
            if str(step.get("uses", "")).startswith("actions/create-github-app-token")
        ]
        self.assertEqual(len(token_steps), 1)
        with_ = token_steps[0]["with"]
        self.assertEqual(with_["owner"], "${{ github.repository_owner }}")
        self.assertEqual(with_["permission-issues"], "write")


if __name__ == "__main__":
    unittest.main()
