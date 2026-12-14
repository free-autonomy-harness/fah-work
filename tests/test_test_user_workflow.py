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
        self.assertGreaterEqual(timeout, 45)


if __name__ == "__main__":
    unittest.main()
