"""Аудит 2026-12-19: workflow_dispatch-джобы с секретами пиннятся на main.

workflow_dispatch можно запустить с любой ветки, и GitHub берёт workflow-файл
из выбранного ref: ветка с правкой workflow получила бы secrets. Guard на
job-level if: запускать такие джобы только с default branch.

Точное выражение guard'а фиксируется здесь, чтобы ослабление условия
(например, потеря `refs/heads/main` или `event_name`) ловилось тестом.
"""
from __future__ import annotations

import unittest
from pathlib import Path

import yaml

WF_DIR = Path(__file__).resolve().parents[1] / ".github" / "workflows"

GUARD = (
    "github.event_name != 'workflow_dispatch' "
    "|| github.ref == 'refs/heads/main'"
)

# file -> job -> точное ожидаемое значение if
EXPECTED = {
    "agent.yml": {
        "agent": f"({GUARD}) && needs.plan.outputs.mode == 'issue'",
        "task": f"({GUARD}) && needs.plan.outputs.mode == 'task'",
    },
    "check-models.yml": {
        "smoke": GUARD,
        # gate в main сохраняет always() && !cancelled() (отменённый прогон
        # не публикует переменную), guard добавлен третьим слагаемым.
        "gate": f"${{{{ always() && !cancelled() && ({GUARD}) }}}}",
    },
    "cost-report.yml": {
        "report": GUARD,
    },
    "lessons-extract.yml": {
        "extract": GUARD,
    },
    "provider-smoke.yml": {
        "smoke-matrix": f"inputs.mode == 'matrix' && ({GUARD})",
        "smoke-all": f"inputs.mode == 'all' && ({GUARD})",
    },
    "test-user.yml": {
        "review": GUARD,
    },
}


class WorkflowDispatchRefGuardTest(unittest.TestCase):
    def _load(self, name: str) -> dict:
        text = (WF_DIR / name).read_text(encoding="utf-8")
        return yaml.safe_load(text) or {}

    def test_guarded_workflows_are_dispatch_only(self) -> None:
        # Guard с `event_name != 'workflow_dispatch' ||` имеет смысл только
        # для dispatch-only workflow; новый триггер требует пересмотра.
        for name in EXPECTED:
            with self.subTest(workflow=name):
                doc = self._load(name)
                on = doc.get("on", doc.get(True, {}))
                triggers = set(on) if isinstance(on, dict) else {on}
                self.assertEqual(triggers, {"workflow_dispatch"})

    def test_exact_ref_guard_on_secret_jobs(self) -> None:
        for name, jobs in EXPECTED.items():
            doc = self._load(name)
            for job_name, expected in jobs.items():
                with self.subTest(workflow=name, job=job_name):
                    job = doc["jobs"][job_name]
                    self.assertEqual(job.get("if"), expected)


if __name__ == "__main__":
    unittest.main()
