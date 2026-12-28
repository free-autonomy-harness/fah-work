"""Аудит P4 остаток: task-runner.yml "Extract task spec from artifact".

#170 закрыл неограниченный rglob/read_text JSON-файлов artifact'а и санитайз
пути в review-fix.yml, но тот же шаг в task-runner.yml остался прежним:
rglob без капа, read_text() без лимита, симлинки читались. Фикс повторяет
канон review-fix.yml (MAX_ARTIFACT_JSON_FILES, MAX_ARTIFACT_FILE_BYTES,
is_symlink(), срез размера, read(max+1), safe_path).
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "task-runner.yml"


def workflow_step(name: str) -> str:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    for step in doc["jobs"]["task"]["steps"]:
        if step.get("name") == name:
            return step["run"]
    raise AssertionError(f"workflow step not found: {name}")


class TaskRunnerArtifactCapsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.run_block = workflow_step("Extract task spec from artifact")

    def make_workspace(self, root: Path) -> None:
        (root / "work").symlink_to(ROOT, target_is_directory=True)
        (root / "artifact").mkdir()
        (root / "out").mkdir()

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

    def test_step_source_has_no_unbounded_reads(self) -> None:
        self.assertNotIn("read_text(encoding=\"utf-8\")", self.run_block)
        self.assertNotIn("read_bytes()", self.run_block)
        self.assertIn("MAX_ARTIFACT_JSON_FILES", self.run_block)
        self.assertIn("MAX_ARTIFACT_FILE_BYTES", self.run_block)
        self.assertIn("safe_path", self.run_block)
        self.assertIn("is_symlink()", self.run_block)

    def test_no_bare_open_call_in_artifact_step(self) -> None:
        self.assertNotRegex(self.run_block, r"(?<!with )\bpath\.open\(")

    def test_extracts_single_spec_and_skips_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_workspace(root)
            spec = root / "artifact" / "spec.json"
            spec.write_text(json.dumps({"kind": "issue"}), encoding="utf-8")
            # Симлинк с валидной спекой не должен считаться кандидатом.
            outside = root / "outside.json"
            outside.write_text(json.dumps({"kind": "issue"}), encoding="utf-8")
            (root / "artifact" / "link.json").symlink_to(outside)
            result = self.run_step(root)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "out" / "task-spec.input.json").is_file())
            self.assertIn("task spec extracted from artifact/spec.json", result.stdout)
            self.assertNotIn("link.json", result.stdout)

    def test_ambiguous_error_sanitizes_untrusted_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_workspace(root)
            bad_name = "evil\n::error::pwn.json"
            (root / "artifact" / bad_name).write_text(
                json.dumps({"kind": "issue"}), encoding="utf-8"
            )
            (root / "artifact" / "ok.json").write_text(
                json.dumps({"kind": "issue"}), encoding="utf-8"
            )
            result = self.run_step(root)
            self.assertNotEqual(result.returncode, 0)
            combined = result.stdout + result.stderr
            self.assertNotIn("\n::error::pwn", combined)
            self.assertIn("artifact/evil___error__pwn.json", combined)

    def test_too_many_json_files_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_workspace(root)
            for index in range(205):
                (root / "artifact" / f"f{index}.json").write_text(
                    "{}", encoding="utf-8"
                )
            result = self.run_step(root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("more than 200 JSON files", result.stderr)

    def test_oversized_spec_file_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_workspace(root)
            # Валидный JSON, но больше 1 MiB: должен быть пропущен.
            big = {"kind": "issue", "pad": "x" * (1024 * 1024)}
            (root / "artifact" / "big.json").write_text(
                json.dumps(big), encoding="utf-8"
            )
            result = self.run_step(root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("no task-spec JSON found", result.stderr)


if __name__ == "__main__":
    unittest.main()
