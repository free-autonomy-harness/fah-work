"""Repoint: публикатор уроков живёт в fah-shell, а не в core (§6.3, lessons).

Контракт workflow `work / lessons-extract` после repoint:
- publisher и схема (`structured_memory`) берутся из checkout fah-shell;
- чекаут fah-shell идёт отдельным узким App-токеном (contents: read только
  на fah-shell, `repositories:` — имя без owner);
- собственный extract-путь work (`work/scripts/extract_lesson.py`) не тронут,
  но валидирует схему из fah-shell/scripts (`--structured-memory-dir`);
- никаких ссылок на harness-core / core publisher не осталось.
"""
from __future__ import annotations

import unittest
from pathlib import Path

import yaml

WORKFLOW = (
    Path(__file__).resolve().parents[1]
    / ".github" / "workflows" / "lessons-extract.yml"
)


class LessonsExtractWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.doc = yaml.safe_load(cls.text)
        cls.on = cls.doc.get("on", cls.doc.get(True, {}))
        cls.steps = cls.doc["jobs"]["extract"]["steps"]
        cls.by_name = {step.get("name"): step for step in cls.steps}

    def _index(self, name: str) -> int:
        return next(i for i, step in enumerate(self.steps) if step.get("name") == name)

    def test_workflow_dispatch_contract_unchanged(self) -> None:
        self.assertIn("workflow_dispatch", self.on)
        run_id = self.on["workflow_dispatch"]["inputs"]["run_id"]
        self.assertTrue(run_id["required"])

    def test_no_core_publisher_references(self) -> None:
        self.assertNotIn("harness-core", self.text)
        self.assertNotIn("core/scripts/publish_lessons", self.text)
        self.assertNotIn("Checkout core", self.text)

    def test_fah_shell_read_token_is_scoped_to_fah_shell(self) -> None:
        step = next(s for s in self.steps if s.get("id") == "fah-shell-read")
        self.assertTrue(
            str(step.get("uses", "")).startswith(
                "actions/create-github-app-token"
            )
        )
        with_ = step["with"]
        self.assertEqual(with_["owner"], "${{ github.repository_owner }}")
        # repositories: ждёт имя без owner (CV107), права — только чтение.
        self.assertEqual(with_["repositories"], "fah-shell")
        self.assertEqual(with_["permission-contents"], "read")
        self.assertNotIn("permission-pull-requests", with_)

    def test_fah_shell_checkout_uses_scoped_token_and_path(self) -> None:
        step = self.by_name["Checkout fah-shell"]
        self.assertTrue(
            str(step.get("uses", "")).startswith("actions/checkout")
        )
        with_ = step["with"]
        self.assertEqual(
            with_["repository"], "free-autonomy-harness/fah-shell"
        )
        self.assertEqual(with_["path"], "fah-shell")
        self.assertEqual(
            with_["token"], "${{ steps.fah-shell-read.outputs.token }}"
        )
        self.assertIs(with_["persist-credentials"], False)

    def test_token_issued_before_checkout_and_publish(self) -> None:
        token_idx = next(
            i for i, s in enumerate(self.steps) if s.get("id") == "fah-shell-read"
        )
        checkout_idx = self._index("Checkout fah-shell")
        publish_idx = self._index("Publish snapshot and EXPERIENCE.md")
        self.assertLess(token_idx, checkout_idx)
        self.assertLess(checkout_idx, publish_idx)

    def test_extract_path_intact_and_validates_against_fah_shell(self) -> None:
        run = self.by_name["Extract lesson from verified run"]["run"]
        self.assertIn("python3 work/scripts/extract_lesson.py", run)
        self.assertIn("--structured-memory-dir fah-shell/scripts", run)

    def test_publish_uses_fah_shell_publisher_and_schema(self) -> None:
        run = self.by_name["Publish snapshot and EXPERIENCE.md"]["run"]
        self.assertIn("python3 fah-shell/scripts/publish_lessons.py publish", run)
        self.assertIn("--work-scripts fah-shell/scripts", run)
        self.assertIn("--snapshot work/memory/published.json", run)
        self.assertNotIn("core/", run)


if __name__ == "__main__":
    unittest.main()
