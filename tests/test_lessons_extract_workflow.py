"""Вариант B: `work / lessons-extract` больше НЕ публикует уроки сам.

Контракт workflow после варианта B:
- публикация целиком в fah-shell / memory-publish: в этом workflow нет
  ни публикатора уроков, ни шага создания PR/ветки, ни write-токенов;
- чекаутов core/fah-core/fah-shell нет вовсе: единственный checkout —
  work (extractor и его зависимости живут в work/scripts);
- extract-путь work (`work/scripts/extract_lesson.py`) не тронут:
  извлекает draft/facts, валидирует по work-копии схемы (дефолт
  extractor'а, без `--structured-memory-dir`);
- результат — artifact `lessons-extract-<run_id>` (draft.json,
  facts.json, карантин) для fah-shell / memory-publish;
- остальные проверки прежнего контракта сохранены: workflow_dispatch,
  run_id обязателен, входы только через env, work-read токен узкий
  (только actions: read), порядок checkout → token → extract → upload.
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

    def _runs(self) -> str:
        return "\n".join(str(step.get("run") or "") for step in self.steps)

    def test_workflow_dispatch_contract_unchanged(self) -> None:
        self.assertIn("workflow_dispatch", self.on)
        run_id = self.on["workflow_dispatch"]["inputs"]["run_id"]
        self.assertTrue(run_id["required"])

    def test_publication_is_documented_as_fah_shell(self) -> None:
        # Комментарии workflow обязаны называть публикатора (вариант B),
        # а не обещать собственную публикацию.
        self.assertIn("fah-shell / memory-publish", self.text)
        self.assertNotIn("публикует его в снапшот", self.text)

    def test_no_publisher_anywhere(self) -> None:
        self.assertNotIn("publish_lessons", self.text)
        self.assertNotIn("core/scripts/publish_lessons", self.text)
        self.assertNotIn("harness-core", self.text)
        self.assertNotIn("Publish snapshot and EXPERIENCE.md", self.by_name)
        self.assertNotIn("memory/published.json", self._runs())
        self.assertNotIn("EXPERIENCE.md", self._runs())

    def test_no_pr_or_branch_creation(self) -> None:
        runs = self._runs()
        self.assertNotIn("gh pr create", runs)
        self.assertNotIn("git push", runs)
        self.assertNotIn("git checkout -b", runs)
        self.assertNotIn("Open PR with new snapshot", self.by_name)

    def test_no_write_tokens(self) -> None:
        for step in self.steps:
            with_ = step.get("with") or {}
            self.assertNotEqual(with_.get("permission-contents"), "write")
            self.assertNotEqual(with_.get("permission-pull-requests"), "write")
            self.assertNotEqual(step.get("id"), "work-write")
            self.assertNotEqual(step.get("id"), "fah-shell-read")
        permissions = self.doc.get("permissions") or {}
        self.assertEqual(permissions.get("contents"), "read")
        self.assertEqual(permissions.get("actions"), "read")

    def test_no_core_or_fah_shell_checkout(self) -> None:
        for step in self.steps:
            uses = str(step.get("uses") or "")
            if not uses.startswith("actions/checkout"):
                continue
            with_ = step["with"]
            # Единственный checkout — work; чужих репозиториев нет.
            self.assertNotIn("repository", with_)
            self.assertEqual(with_.get("path"), "work")
            self.assertIs(with_.get("persist-credentials"), False)
        self.assertNotIn("Checkout core", self.text)
        self.assertNotIn("Checkout fah-core", self.text)
        self.assertNotIn("Checkout fah-shell", self.text)
        self.assertNotIn("free-autonomy-harness/fah-shell", self.text)

    def test_work_read_token_is_scoped_to_actions_read(self) -> None:
        step = next(s for s in self.steps if s.get("id") == "work-read")
        self.assertTrue(
            str(step.get("uses", "")).startswith(
                "actions/create-github-app-token"
            )
        )
        with_ = step["with"]
        self.assertEqual(with_["owner"], "${{ github.repository_owner }}")
        # repositories: ждёт имя без owner (CV107), права — только чтение
        # артефактов прогона; contents/pull-requests не запрашиваются.
        self.assertEqual(with_["repositories"], "${{ steps.work.outputs.name }}")
        self.assertEqual(with_["permission-actions"], "read")
        self.assertNotIn("permission-contents", with_)
        self.assertNotIn("permission-pull-requests", with_)

    def test_extract_path_intact_and_uses_work_schema(self) -> None:
        run = self.by_name["Extract lesson from verified run"]["run"]
        self.assertIn("python3 work/scripts/extract_lesson.py", run)
        self.assertIn("--out draft.json", run)
        self.assertIn("--facts-out facts.json", run)
        self.assertIn("--quarantine memory/quarantine", run)
        # Схема — work-копия (дефолт extractor'а): чужого каталога нет.
        self.assertNotIn("--structured-memory-dir", run)

    def test_extract_inputs_via_env_only(self) -> None:
        step = self.by_name["Extract lesson from verified run"]
        env = step.get("env") or {}
        self.assertEqual(env.get("RUN_ID"), "${{ inputs.run_id }}")
        self.assertNotIn("${{ inputs.", step.get("run") or "")

    def test_artifact_upload_preserved(self) -> None:
        step = self.by_name["Upload lesson artifacts"]
        self.assertEqual(step.get("if"), "always()")
        self.assertTrue(
            str(step.get("uses", "")).startswith("actions/upload-artifact")
        )
        with_ = step["with"]
        self.assertEqual(with_["name"], "lessons-extract-${{ inputs.run_id }}")
        for path in ("draft.json", "facts.json", "memory/quarantine/"):
            self.assertIn(path, with_["path"])

    def test_step_order_checkout_token_extract_upload(self) -> None:
        token_idx = next(
            i for i, s in enumerate(self.steps) if s.get("id") == "work-read"
        )
        checkout_idx = self._index("Checkout work")
        extract_idx = self._index("Extract lesson from verified run")
        upload_idx = self._index("Upload lesson artifacts")
        self.assertLess(checkout_idx, extract_idx)
        self.assertLess(token_idx, extract_idx)
        self.assertLess(extract_idx, upload_idx)


if __name__ == "__main__":
    unittest.main()
