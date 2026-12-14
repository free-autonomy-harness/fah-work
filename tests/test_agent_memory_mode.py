from __future__ import annotations

import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "agent.yml"


class AgentMemoryModeWorkflowTest(unittest.TestCase):
    """P1.3: ручной A/B выбирает режим, обычная очередь остаётся shadow."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        # YAML 1.1 превращает ключ `on` в True; поддерживаем обе формы.
        cls.on = cls.doc.get("on", cls.doc.get(True))
        cls.prompt_step = next(
            step for step in cls.doc["jobs"]["agent"]["steps"]
            if step.get("name") == "Build prompt"
        )

    def test_dispatch_exposes_all_ab_modes_with_safe_default(self) -> None:
        inputs = self.on["workflow_dispatch"]["inputs"]
        mode = inputs["memory_mode"]
        self.assertEqual(mode["type"], "choice")
        self.assertEqual(
            set(mode["options"]),
            {"baseline", "shadow", "playbook", "retrieved", "full"},
        )
        self.assertEqual(mode["default"], "shadow")

    def test_prompt_step_maps_modes_to_memory_flags(self) -> None:
        script = self.prompt_step["run"]
        self.assertEqual(
            self.prompt_step["env"]["HARNESS_MEMORY_MODE"],
            "${{ inputs.memory_mode || 'shadow' }}",
        )
        expected = {
            "baseline": "HARNESS_MEMORY_SHADOW=false HARNESS_MEMORY_PLAYBOOK=false HARNESS_MEMORY_ENABLED=false",
            "shadow": "HARNESS_MEMORY_SHADOW=true HARNESS_MEMORY_PLAYBOOK=false HARNESS_MEMORY_ENABLED=false",
            "playbook": "HARNESS_MEMORY_SHADOW=false HARNESS_MEMORY_PLAYBOOK=true HARNESS_MEMORY_ENABLED=false HARNESS_MEMORY_STRICT=true",
            "retrieved": "HARNESS_MEMORY_SHADOW=false HARNESS_MEMORY_PLAYBOOK=false HARNESS_MEMORY_ENABLED=true HARNESS_MEMORY_STRICT=true",
            "full": "HARNESS_MEMORY_SHADOW=false HARNESS_MEMORY_PLAYBOOK=true HARNESS_MEMORY_ENABLED=true HARNESS_MEMORY_STRICT=true",
        }
        for mode, flags in expected.items():
            with self.subTest(mode=mode):
                self.assertIn(f"{mode})", script)
                self.assertIn(flags, script)
        self.assertNotIn('HARNESS_MEMORY_SHADOW: "true"', self.prompt_step["env"])

    def test_experiment_modes_fail_loudly_on_missing_memory(self) -> None:
        """baseline/shadow не strict; playbook/retrieved/full не деградируют молча."""
        script = self.prompt_step["run"]
        self.assertEqual(script.count("HARNESS_MEMORY_STRICT=true"), 3)
        for mode in ("baseline", "shadow", "playbook", "retrieved", "full"):
            branch = script.split(f"{mode})", 1)[1].split(";;", 1)[0]
            with self.subTest(mode=mode):
                if mode in ("playbook", "retrieved", "full"):
                    self.assertIn("HARNESS_MEMORY_STRICT=true", branch)
                else:
                    self.assertNotIn("HARNESS_MEMORY_STRICT", branch)

    def test_actual_complexity_grading_is_shared_with_features_report(self) -> None:
        """features.json пишет fetch_issue; флаг градации должен быть фактическим."""
        env = self.doc["jobs"]["agent"]["env"]
        self.assertEqual(
            env["HARNESS_COMPLEXITY_GRADING"],
            "${{ inputs.complexity_grading == 'on' && '1' || vars.HARNESS_COMPLEXITY_GRADING || '0' }}",
        )
        # Одно значение на весь job: Build prompt (features) и chain видят одно и то же.
        run_step = next(
            step for step in self.doc["jobs"]["agent"]["steps"]
            if step.get("name") == "Run Hermes model chain"
        )
        self.assertNotIn("HARNESS_COMPLEXITY_GRADING", run_step["env"])
        self.assertIn("fetch_issue.py", self.prompt_step["run"])


if __name__ == "__main__":
    unittest.main()
