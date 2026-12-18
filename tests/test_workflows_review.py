"""Сквозные инварианты workflow-файлов work-репозитория.

Точечные контракты живут в тематических тестах (agent token scope, key slots,
provider-smoke, check-models...). Здесь — общие правила, которые легко
потерять при правке одного YAML:

* у workflow_dispatch не больше 10 inputs (жёсткий лимит GitHub);
* действия запинены на commit SHA (тег может переехать);
* у каждого workflow есть concurrency;
* permissions минимальны (actions: write только там, где реально нужен);
* зависимости ставятся через `python -m pip`, а не голый pip;
* токены не уезжают в env/логи шагов, где не используются.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WF_DIR = ROOT / ".github" / "workflows"


def workflows() -> dict[str, tuple[str, dict]]:
    result: dict[str, tuple[str, dict]] = {}
    for path in sorted(WF_DIR.glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        result[path.name] = (text, yaml.safe_load(text) or {})
    return result


def on_section(doc: dict) -> dict:
    # YAML 1.1: ключ `on` парсится как True.
    return doc.get("on", doc.get(True)) or {}


class DispatchInputLimitTest(unittest.TestCase):
    def test_at_most_ten_dispatch_inputs(self) -> None:
        for name, (_, doc) in workflows().items():
            inputs = (on_section(doc).get("workflow_dispatch") or {}).get("inputs") or {}
            with self.subTest(workflow=name):
                self.assertLessEqual(len(inputs), 10, f"{name}: GitHub допускает максимум 10 inputs")


class DispatchInputDeclarationTest(unittest.TestCase):
    """Каждый `inputs.X` в workflow объявлен в on.workflow_dispatch/workflow_call.

    Живой класс ошибок: input удалили из `on:` (или переименовали), а
    expression остался — workflow молча получает пустую строку вместо
    значения (W9 T89). Ссылки вида `github.event.inputs.X` не считаются:
    там другое пространство имён.
    """

    INPUT_REF = re.compile(r"(?<![.\w])inputs\.([A-Za-z0-9_-]+)")

    def test_every_referenced_input_is_declared(self) -> None:
        for name, (text, doc) in workflows().items():
            on = on_section(doc)
            declared: set[str] = set()
            for event in ("workflow_dispatch", "workflow_call"):
                declared |= set(((on.get(event) or {}).get("inputs") or {}).keys())
            # Полнострочные комментарии не считаем: там проза, а не выражения.
            code = "\n".join(
                line
                for line in text.splitlines()
                if not line.lstrip().startswith("#")
            )
            for ref in sorted(set(self.INPUT_REF.findall(code))):
                with self.subTest(workflow=name, input=ref):
                    self.assertIn(
                        ref,
                        declared,
                        f"{name}: inputs.{ref} используется, но не объявлен в on:",
                    )


class ActionPinningTest(unittest.TestCase):
    SHA_PIN = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")

    def test_every_action_is_pinned_to_a_commit_sha(self) -> None:
        for name, (_, doc) in workflows().items():
            for job_name, job in (doc.get("jobs") or {}).items():
                for step in job.get("steps") or []:
                    uses = step.get("uses")
                    if not isinstance(uses, str):
                        continue
                    with self.subTest(workflow=name, job=job_name, uses=uses):
                        self.assertRegex(uses, self.SHA_PIN, f"{name}: action не запинен на SHA")


class ConcurrencyTest(unittest.TestCase):
    def test_every_workflow_has_concurrency(self) -> None:
        for name, (_, doc) in workflows().items():
            with self.subTest(workflow=name):
                concurrency = doc.get("concurrency")
                self.assertIsInstance(concurrency, dict, f"{name}: нет concurrency")
                self.assertTrue(str(concurrency.get("group") or "").strip())
                self.assertIn("cancel-in-progress", concurrency)


class PermissionsTest(unittest.TestCase):
    def test_agent_and_check_models_do_not_request_actions_write(self) -> None:
        docs = workflows()
        self.assertEqual(docs["agent.yml"][1]["permissions"], {"contents": "read"})
        self.assertEqual(docs["check-models.yml"][1]["permissions"], {"contents": "read"})

    def test_check_models_token_has_only_actions_write(self) -> None:
        doc = workflows()["check-models.yml"][1]
        token = next(s for s in doc["jobs"]["gate"]["steps"] if s.get("id") == "app")
        permissions = {k: v for k, v in token["with"].items() if k.startswith("permission-")}
        self.assertEqual(permissions, {"permission-actions": "write"})

    def test_notify_integrations_token_has_no_actions_scope(self) -> None:
        doc = workflows()["notify.yml"][1]
        token = next(s for s in doc["jobs"]["notify"]["steps"] if s.get("id") == "integrations-token")
        permissions = {k: v for k, v in token["with"].items() if k.startswith("permission-")}
        self.assertEqual(permissions, {"permission-contents": "write"})


class StepHygieneTest(unittest.TestCase):
    def test_no_bare_pip_install(self) -> None:
        bare = re.compile(r"^\s*pip3?\s+install\b")
        for name, (_, doc) in workflows().items():
            for job_name, job in (doc.get("jobs") or {}).items():
                for step in job.get("steps") or []:
                    run = step.get("run")
                    if not isinstance(run, str):
                        continue
                    for line in run.splitlines():
                        with self.subTest(workflow=name, job=job_name, line=line.strip()):
                            self.assertIsNone(bare.match(line), "используй `python -m pip`")

    def test_agent_summary_does_not_export_step_outputs(self) -> None:
        # METADATA=toJSON(steps.*.outputs) не использовался, зато мог утащить
        # токены шагов в env/лог summary.
        doc = workflows()["agent.yml"][1]
        summary = next(
            s for s in doc["jobs"]["agent"]["steps"] if s.get("name") == "Job summary"
        )
        self.assertNotIn("METADATA", summary.get("env") or {})
        self.assertNotIn("toJSON(steps.*.outputs)", workflows()["agent.yml"][0])


if __name__ == "__main__":
    unittest.main()
