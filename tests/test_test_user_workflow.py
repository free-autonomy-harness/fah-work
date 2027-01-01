"""M15: timeout job'а test-user должен покрывать худший реальный сценарий.

Скриншоты (240s) + цепочка моделей (4 × 180s) + live-страница (45s) +
ожидание merge SPEC PR (240s) + API-вызовы не помещались в 20 минут:
job убивался до того, как вердикт публиковался.
"""
from __future__ import annotations

import unittest
from pathlib import Path

import yaml

WORKFLOW = (
    Path(__file__).resolve().parents[1] / ".github" / "workflows" / "test-user.yml"
)


class TestUserWorkflowTimeoutTest(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))

    def test_review_job_timeout_covers_worst_case(self) -> None:
        timeout = self.doc["jobs"]["review"]["timeout-minutes"]
        # 60: browser-шаги теперь идут по умолчанию (+ Harness² A/B/C),
        # старых 45 минут на них не хватало.
        self.assertEqual(timeout, 60)
        self.assertGreaterEqual(timeout, 45)

    def test_probe_step_passes_allow_prefix_from_live_url(self) -> None:
        steps = self.doc["jobs"]["review"]["steps"]
        probe = next(
            s for s in steps if s.get("name") == "Browser-driven multi-step probe"
        )
        self.assertEqual(probe["if"], "github.event.inputs.browser_steps != 'false'")
        self.assertIn('PREFIX=$(python scripts/live_url_prefix.py "$LIVE_URL")', probe["run"])
        self.assertIn('--allow-prefix "$PREFIX"', probe["run"])


class TestUserWorkflowImmuneWiringTest(unittest.TestCase):
    """Единый источник immune-списка: repo_scope.py --print-immune-list."""

    def setUp(self) -> None:
        self.doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        self.steps = self.doc["jobs"]["review"]["steps"]

    def test_immune_list_comes_from_repo_scope(self) -> None:
        immune_step = next(
            step for step in self.steps if step.get("id") == "immune"
        )
        self.assertIn("--print-immune-list", immune_step["run"])
        self.assertIn("scripts/repo_scope.py", immune_step["run"])
        names = next(step for step in self.steps if step.get("id") == "names")
        self.assertEqual(
            names["env"]["IMMUNE_LIST"], "${{ steps.immune.outputs.list }}"
        )
        ids = [step.get("id") for step in self.steps]
        self.assertLess(ids.index("immune"), ids.index("names"))
        # Шаг immune идёт до первого create-github-app-token.
        token_indexes = [
            i
            for i, step in enumerate(self.steps)
            if str(step.get("uses", "")).startswith("actions/create-github-app-token")
        ]
        self.assertTrue(token_indexes)
        for index in token_indexes:
            self.assertLess(ids.index("immune"), index)


if __name__ == "__main__":
    unittest.main()
