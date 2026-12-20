"""Статический гейт W9 (T89): каждый `inputs.X` в workflow объявлен.

GitHub молча подставляет пустую строку для необъявленного input, поэтому
опечатка в `${{ inputs.typo }}` или забытое объявление после удаления input
не падают явно. Гейт проверяет все workflow-файлы fah-work:
`inputs.X` и `github.event.inputs.X` обязаны быть объявлены в
`on.workflow_dispatch.inputs` или `on.workflow_call.inputs` того же файла.

Самопроверка на синтетических workflow'ах гарантирует, что гейт не вакуумный.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

import yaml

WF_DIR = Path(__file__).resolve().parents[1] / ".github" / "workflows"
REF = re.compile(r"\b(?:inputs|github\.event\.inputs)\.([A-Za-z_][A-Za-z0-9_]*)")
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _events(doc: dict) -> dict:
    # YAML 1.1: ключ `on` парсится как True.
    on = doc.get(True)
    if on is None:
        on = doc.get("on")
    return on if isinstance(on, dict) else {}


def _declared(doc: dict) -> set[str]:
    events = _events(doc)
    declared: set[str] = set()
    for event in ("workflow_dispatch", "workflow_call"):
        block = events.get(event) or {}
        if isinstance(block, dict):
            declared |= set((block.get("inputs") or {}) or {})
    return declared


def undeclared_inputs(text: str) -> list[str]:
    """Все ссылки на inputs в тексте workflow, которых нет в его объявлении."""
    doc = yaml.safe_load(text) or {}
    declared = _declared(doc)
    return sorted({m.group(1) for m in REF.finditer(text)} - declared)


class WorkflowInputsDeclaredTest(unittest.TestCase):
    def test_all_workflow_input_references_are_declared(self) -> None:
        problems = []
        for wf in sorted(WF_DIR.glob("*.yml")):
            for name in undeclared_inputs(wf.read_text(encoding="utf-8")):
                problems.append(f"{wf.name}: inputs.{name}")
        self.assertEqual(problems, [], "необъявленные inputs: " + "; ".join(problems))

    def test_declared_input_names_are_identifiers(self) -> None:
        problems = []
        for wf in sorted(WF_DIR.glob("*.yml")):
            doc = yaml.safe_load(wf.read_text(encoding="utf-8")) or {}
            for name in sorted(_declared(doc)):
                if not IDENT.match(name):
                    problems.append(f"{wf.name}: {name!r}")
        self.assertEqual(problems, [], "некорректные имена inputs: " + "; ".join(problems))

    def test_gate_catches_undeclared_and_accepts_declared(self) -> None:
        bad = (
            "on:\n"
            "  workflow_dispatch:\n"
            "    inputs:\n"
            "      issue:\n"
            "        type: string\n"
            "jobs:\n"
            "  a:\n"
            "    steps:\n"
            "      - run: echo ${{ inputs.issue }} ${{ inputs.typo }}\n"
        )
        self.assertEqual(undeclared_inputs(bad), ["typo"])
        good = bad.replace("${{ inputs.typo }}", "${{ github.event.inputs.issue }}")
        self.assertEqual(undeclared_inputs(good), [])


if __name__ == "__main__":
    unittest.main()
