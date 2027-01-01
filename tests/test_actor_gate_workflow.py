"""T33: проводка actor-гейта в work/agent и work/test-user.

Гейт обязан стоять в обоих workflow ДО создания App-токенов и до запуска
модели/браузера, приходить из неинтерполированного env и не иметь
`if`/`continue-on-error`, которые могли бы его пропустить. Runtime-логика
скрипта покрыта в ``test_actor_gate.py``.
"""
from __future__ import annotations

import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WF_DIR = ROOT / ".github" / "workflows"
GATE_NAME = "Actor gate"
EXPECTED_ENV = {
    "ACTOR": "${{ github.actor }}",
    "TRIGGERING_ACTOR": "${{ github.triggering_actor }}",
    "OPERATOR": "${{ vars.HARNESS_OPERATOR }}",
    "BOT_ACTOR": "${{ vars.HARNESS_BOT_ACTOR || 'free-autonomy-harness-bot[bot]' }}",
}
# workflow -> (job, путь в run-шаге, скрипт в репо, шаги после гейта)
CASES = {
    "agent.yml": (
        "agent",
        "work/scripts/actor_gate.py",
        "scripts/actor_gate.py",
        ("Run Hermes model chain",),
    ),
    "test-user.yml": (
        "review",
        "scripts/actor_gate.py",
        "scripts/actor_gate.py",
        ("Test user review", "Browser-driven multi-step probe"),
    ),
}


def load_steps(name: str) -> list[dict[str, object]]:
    doc = yaml.safe_load((WF_DIR / name).read_text(encoding="utf-8")) or {}
    job = CASES[name][0]
    return list(doc["jobs"][job]["steps"])


def step_index(steps: list[dict[str, object]], predicate) -> int:
    for index, step in enumerate(steps):
        if predicate(step):
            return index
    raise AssertionError("step not found")


class ActorGateWorkflowTest(unittest.TestCase):
    def test_gate_present_once_and_fail_closed(self) -> None:
        for name in CASES:
            with self.subTest(workflow=name):
                steps = load_steps(name)
                gates = [step for step in steps if step.get("name") == GATE_NAME]
                self.assertEqual(len(gates), 1)
                gate = gates[0]
                self.assertNotIn("if", gate, "гейт нельзя пропустить условием")
                self.assertFalse(
                    gate.get("continue-on-error"),
                    "падение гейта обязано валить job",
                )
                self.assertEqual(gate.get("env"), EXPECTED_ENV)

    def test_test_user_installs_pyyaml_before_gate(self) -> None:
        # Live-кейс 31.12 (run 53050618533): гейт test-user стоял ДО установки
        # PyYAML; operators из fah.config.yml не читались (vars-only), и ручной
        # dispatch оператора beassaf01 отклонялся. До гейта обязан быть pip
        # install PyYAML (канон agent.yml).
        steps = load_steps("test-user.yml")
        gate = step_index(steps, lambda s: s.get("name") == GATE_NAME)
        yaml_steps = [
            i
            for i, s in enumerate(steps)
            if "PyYAML" in str(s.get("run", ""))
            and "pip install" in str(s.get("run", ""))
        ]
        self.assertTrue(yaml_steps, "нет шага pip install PyYAML в test-user.yml")
        self.assertLess(min(yaml_steps), gate)

    def test_gate_runs_before_tokens_and_protected_steps(self) -> None:
        for name, (_job, _run_path, _script, protected) in CASES.items():
            with self.subTest(workflow=name):
                steps = load_steps(name)
                gate = step_index(steps, lambda s: s.get("name") == GATE_NAME)
                token_steps = [
                    index
                    for index, step in enumerate(steps)
                    if str(step.get("uses", "")).startswith(
                        "actions/create-github-app-token"
                    )
                ]
                self.assertTrue(token_steps)
                for index in token_steps:
                    self.assertLess(
                        gate, index, "гейт обязан идти до создания App-токена"
                    )
                for title in protected:
                    index = step_index(steps, lambda s, t=title: s.get("name") == t)
                    self.assertLess(gate, index, f"гейт обязан идти до шага {title!r}")

    def test_harness2_abc_and_ingest_run_even_if_probe_fails(self) -> None:
        # Live-кейс 53052815423/53053471999: probe упал на HTTP 429, и шаг
        # Harness2 A/B/C scheme скипался без always(). Схема A/B/C и ingest
        # confirmed-находок обязаны идти независимо от падения probe
        # (fail-soft: continue-on-error у схемы, ingest read-only).
        steps = load_steps("test-user.yml")
        abc = next(
            step for step in steps if step.get("name") == "Harness2 A/B/C scheme"
        )
        self.assertEqual(
            abc.get("if"), "always() && github.event.inputs.browser_steps != 'false'"
        )
        self.assertIs(abc.get("continue-on-error"), True)
        ingest = next(
            step
            for step in steps
            if step.get("name") == "Ingest confirmed browser findings"
        )
        self.assertEqual(
            ingest.get("if"),
            "always() && github.event.inputs.browser_steps != 'false'",
        )
        self.assertNotIn("continue-on-error", ingest)
        # Порядок сохранён: probe -> A/B/C -> ingest -> upload.
        names = [step.get("name") for step in steps]
        self.assertLess(
            names.index("Browser-driven multi-step probe"),
            names.index("Harness2 A/B/C scheme"),
        )
        self.assertLess(
            names.index("Harness2 A/B/C scheme"),
            names.index("Ingest confirmed browser findings"),
        )

    def test_gate_calls_existing_script_without_input_interpolation(self) -> None:
        for name, (_job, run_path, script, _protected) in CASES.items():
            with self.subTest(workflow=name):
                steps = load_steps(name)
                gate = next(step for step in steps if step.get("name") == GATE_NAME)
                self.assertEqual(
                    gate.get("run"), f"python3 {run_path}"
                )
                self.assertTrue((ROOT / script).is_file(), f"{script} отсутствует")


if __name__ == "__main__":
    unittest.main()
