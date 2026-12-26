"""A-37: task-runner.yml -- явный allowlist секретов + selector key_slots.

Проверяем wiring workflow и контракт selector'а числами/именами, без
запуска GitHub Actions: только имена секретов в env/outputs, никогда значения.
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "task-runner.yml"
SELECTOR = ROOT / "scripts" / "key_slots.py"
CONFIG = ROOT / "fah.config.yml"

NVIDIA_ODD = [f"NVIDIA_API_KEY_{i}" for i in range(1, 16, 2)]
SUBQ_NAMES = ["SUBQ_API_KEY"] + [f"SUBQ_API_KEY_{i}" for i in range(2, 17)]


def on_section(doc: dict) -> dict:
    return doc.get("on", doc.get(True)) or {}


class TaskRunnerAllowlistWiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.doc = yaml.safe_load(cls.text) or {}
        cls.steps = cls.doc["jobs"]["task"]["steps"]
        cls.by_name = {step.get("name"): step for step in cls.steps}

    def test_workflow_call_declares_explicit_allowlist(self) -> None:
        secrets = (on_section(self.doc).get("workflow_call") or {}).get("secrets") or {}
        self.assertIn("NVIDIA_API_KEY", secrets)
        self.assertEqual(
            {name for name in secrets if name.startswith("NVIDIA_API_KEY")},
            {"NVIDIA_API_KEY", *NVIDIA_ODD},
        )
        self.assertEqual(
            {name for name in secrets if name.startswith("SUBQ_API_KEY")},
            set(SUBQ_NAMES),
        )
        for name, entry in secrets.items():
            if name.startswith(("NVIDIA_API_KEY", "SUBQ_API_KEY")):
                self.assertFalse(entry.get("required", False), name)

    def test_no_secret_dump_in_workflow(self) -> None:
        for forbidden in ("toJSON(secrets)", "toJson(secrets)", "printenv", "set -x"):
            self.assertNotIn(forbidden, self.text)

    def test_nvidia_selector_uses_explicit_q1_allowlist(self) -> None:
        step = self.by_name["Select NVIDIA key (Q1 issue queue)"]
        self.assertEqual(step["id"], "nvidia-key")
        env = step["env"]
        self.assertEqual(
            {name for name in env if name.startswith("NVIDIA_API_KEY")},
            {"NVIDIA_API_KEY", *NVIDIA_ODD},
        )
        self.assertEqual(env["DISCRIMINATOR"], "${{ steps.validate.outputs.issue || steps.validate.outputs.pr || github.run_id }}")
        self.assertEqual(
            step["run"],
            'python3 work/scripts/key_slots.py select-queue --queue issue '
            '--discriminator "$DISCRIMINATOR" --config work/fah.config.yml',
        )

    def test_subq_selector_uses_explicit_allowlist(self) -> None:
        step = self.by_name["Select SubQ key (optional direct provider)"]
        self.assertEqual(step["id"], "subq-key")
        env = step["env"]
        self.assertEqual(
            {name for name in env if name.startswith("SUBQ_API_KEY")},
            set(SUBQ_NAMES),
        )
        self.assertIn("--queue subq", step["run"])
        self.assertIn("select-queue", step["run"])

    def test_chain_steps_receive_only_selected_secret_by_name(self) -> None:
        for step_name in ("Run agent chain (issue)", "Run agent chain (issue-less)"):
            with self.subTest(step=step_name):
                env = self.by_name[step_name]["env"]
                self.assertEqual(
                    env["NVIDIA_API_KEY"],
                    "${{ secrets[steps.nvidia-key.outputs.name] }}",
                )
                self.assertEqual(
                    env["SUBQ_API_KEY"],
                    "${{ secrets[steps.subq-key.outputs.name] }}",
                )


class SelectorContractTest(unittest.TestCase):
    """Контракт key_slots.py: fail-closed, alias, без утечки значений."""

    VALUE = "nvapi-secret-value-must-never-appear"

    def run_selector(self, env: dict[str, str], queue: str = "issue") -> subprocess.CompletedProcess[str]:
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("NVIDIA_API_KEY", "SUBQ_API_KEY", "ALL_SECRETS_JSON"))}
        clean.update(env)
        return subprocess.run(
            [
                sys.executable,
                str(SELECTOR),
                "select-queue",
                "--queue",
                queue,
                "--discriminator",
                "0",
                "--config",
                str(CONFIG),
            ],
            env=clean,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_empty_queue_fails_closed_without_secret_values(self) -> None:
        result = self.run_selector({})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no Q1 (issue) key available", result.stderr)
        self.assertNotIn("name=", result.stdout)

    def test_config_alias_keeps_single_key_behavior(self) -> None:
        result = self.run_selector({"NVIDIA_API_KEY": self.VALUE})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("name=NVIDIA_API_KEY\n", result.stdout)
        self.assertNotIn(self.VALUE, result.stdout + result.stderr)

    def test_dynamic_odd_rotation_without_base_key(self) -> None:
        result = self.run_selector({
            "NVIDIA_API_KEY_1": self.VALUE,
            "NVIDIA_API_KEY_2": "nvapi-even-q2-must-not-be-selected",
            "NVIDIA_API_KEY_3": "nvapi-odd-3",
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("name=NVIDIA_API_KEY_1\n", result.stdout)
        for value in (self.VALUE, "nvapi-even-q2-must-not-be-selected", "nvapi-odd-3"):
            self.assertNotIn(value, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
