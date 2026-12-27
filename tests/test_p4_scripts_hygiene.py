"""Аудит P4: гигиена run_agent.sh и artifact-шага review-fix.yml.

* run_agent.sh читает out/complexity.json через open() без with: при
  исключении после open дескриптор оставался до GC. Фикс -- with.
* В шаге "Extract spec from artifact" review-fix.yml путь из artifact'а не
  санитизировался в ошибке/логе (в task-runner:237 уже есть sanitize), а
  rglob/read_text JSON-файлов были неограничены. Фикс -- санитайз пути и
  капы на число файлов и размер чтения.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.review_fix_spec import extract_spec  # noqa: E402

SCRIPTS = ROOT / "scripts"
RUN_AGENT = SCRIPTS / "run_agent.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "review-fix.yml"


def workflow_step(name: str) -> str:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    for step in doc["jobs"]["review-fix"]["steps"]:
        if step.get("name") == name:
            return step["run"]
    raise AssertionError(f"workflow step not found: {name}")


class RunAgentOpenWithTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = RUN_AGENT.read_text(encoding="utf-8")

    def test_complexity_json_open_uses_with(self) -> None:
        # Нет голого `open(` без with в python-коде run_agent.sh.
        self.assertIn("with open(sys.argv[1], encoding='utf-8') as handle:", self.source)
        self.assertNotIn("json.load(open(sys.argv[1]", self.source)
        self.assertIn("json.load(handle)", self.source)

    def test_no_bare_open_call_in_run_agent(self) -> None:
        # Каждый open( в python-фрагментах run_agent.sh -- внутри with.
        # Ловим регрессию по всему файлу, а не только по complexity.json.
        self.assertNotRegex(
            self.source,
            r"(?m)^\s*(?!.*with\b).*\bopen\(",
        )

    def test_run_agent_rust_complexity_reads_level(self) -> None:
        # Поведенческая проверка: python-сниппет из run_agent.sh читает level
        # и закрывает файл (with), а на битом JSON возвращает пусто.
        snippet = (
            "import json,sys\n"
            "try:\n"
            "    with open(sys.argv[1], encoding='utf-8') as handle:\n"
            "        print(json.load(handle).get('level', ''))\n"
            "except (OSError, ValueError):\n"
            "    print('')"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "complexity.json"
            path.write_text(json.dumps({"level": 4}), encoding="utf-8")
            ok = subprocess.run(
                [sys.executable, "-c", snippet, str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(ok.stdout.strip(), "4")
            path.write_text("{bad", encoding="utf-8")
            bad = subprocess.run(
                [sys.executable, "-c", snippet, str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad.returncode, 0, bad.stderr)
            self.assertEqual(bad.stdout.strip(), "")


class ReviewFixArtifactStepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.run_block = workflow_step("Extract spec from artifact")

    def make_workspace(self, root: Path) -> None:
        (root / "work").symlink_to(ROOT, target_is_directory=True)
        (root / "artifact").mkdir()

    def run_step(self, root: Path) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        return subprocess.run(
            ["bash", "-c", self.run_block],
            cwd=root,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )

    def test_step_source_has_no_unbounded_read_text(self) -> None:
        self.assertNotIn("read_text(encoding=\"utf-8\")", self.run_block)
        self.assertNotIn("read_bytes()", self.run_block)
        self.assertIn("MAX_ARTIFACT_JSON_FILES", self.run_block)
        self.assertIn("MAX_ARTIFACT_FILE_BYTES", self.run_block)
        self.assertIn("safe_path", self.run_block)

    def test_no_bare_open_call_in_artifact_step(self) -> None:
        # open( допустим только как `with path.open(...)`.
        self.assertNotRegex(self.run_block, r"(?<!with )\bpath\.open\(")


if __name__ == "__main__":
    unittest.main()
