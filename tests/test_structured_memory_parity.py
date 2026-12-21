"""Parity guard for scripts/structured_memory.py vs canonical fah-shell copy.

The canonical copy lives in fah-shell (publisher decides quarantine); this
work copy is the retrieval-side subset of the same schema module. The two
files are intentionally NOT byte-identical: publisher-only policy helpers
(content-key dedup, publish-path provenance requirement) stay in fah-shell,
where the publish path actually calls them, while fah-work keeps only the
schema validation and retrieval it uses.

The pin on the canonical copy is CONTENT-addressed, never a head SHA:
EXPECTED_SHA256 is the sha256 of fah-shell scripts/structured_memory.py and
CANONICAL_REQUIRED/CANONICAL_ALLOWED are its schema surface. Head SHAs move for
test-only commits, and pinning one here made every bump of the companion pin in
fah-shell invalidate this one and vice versa (no fixed point). Content does not
move when a pin is bumped, so the loop is gone: a locator/comment update on
either side never requires a change here.
WORK_SHA256 pins the reviewed work bytes: any change to this copy must come
with a fresh review of the canonical delta. A sibling checkout that IS present
must match EXPECTED_SHA256 exactly: a mismatch (canonical drift or a foreign
checkout), a missing/unreadable copy or broken content fails the guard. Only a
genuinely absent sibling directory skips; an explicit FAH_SHELL_DIR that does
not exist is a configuration error and fails.
"""

import ast
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WORK_ROOT = Path(__file__).resolve().parents[1]
WORK_COPY = WORK_ROOT / "scripts" / "structured_memory.py"
sys.path.insert(0, str(WORK_ROOT / "scripts"))

import structured_memory as memory  # noqa: E402

# sha256 of canonical fah-shell scripts/structured_memory.py with T123
# provenance and the fah-shell#50 ttl_days clamp.
# Content pin: no fah-shell head SHA is recorded here on purpose.
EXPECTED_SHA256 = (
    "a23d99d3724907a6fe8db50b79edb7537886ea5d5a55640bc3ce50fe67887316"
)
# Reviewed bytes of this work copy (retrieval subset of the pin above).
WORK_SHA256 = "7140d40aced9977770b460930c8e10bd819b1bd6269d3c5de0afa6ec27fb1c83"

# Schema surface of the canonical copy pinned by EXPECTED_SHA256.
CANONICAL_REQUIRED = {
    "id", "target", "task_type", "language", "symptom", "cause",
    "action", "verify_evidence", "source_run", "created_at",
}
CANONICAL_ALLOWED = CANONICAL_REQUIRED | {
    "source_issue", "status", "supersedes", "ttl_days", "outcomes",
    "evidence_contrast", "provenance",
}


def _shell_checkout_dir() -> tuple[Path, bool]:
    """Sibling fah-shell checkout and whether FAH_SHELL_DIR named it explicitly.

    An explicit FAH_SHELL_DIR is a configuration statement: a path that does
    not exist is an error, never "checkout absent". Only the implicit sibling
    location may be genuinely absent, and only then does the guard skip.
    """
    env_dir = os.environ.get("FAH_SHELL_DIR")
    if env_dir:
        return Path(env_dir), True
    return WORK_ROOT.parent / "fah-shell", False


def _top_level_names(source: str) -> set[str]:
    names: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


class TestStructuredMemoryParity(unittest.TestCase):
    def test_work_copy_matches_reviewed_sha256(self):
        digest = hashlib.sha256(WORK_COPY.read_bytes()).hexdigest()
        self.assertEqual(
            digest,
            WORK_SHA256,
            "work scripts/structured_memory.py changed without a parity review",
        )

    def test_schema_surface_matches_canonical_pin(self):
        # Всегда проверяется без shell-checkout: REQUIRED/ALLOWED совпадают с
        # каноном на закреплённом контенте, чтобы subset не терял поля схемы.
        self.assertEqual(memory.REQUIRED, CANONICAL_REQUIRED)
        self.assertEqual(memory.ALLOWED, CANONICAL_ALLOWED)

    def test_sibling_shell_copy_matches_pinned_canonical_when_present(self):
        checkout, explicit = _shell_checkout_dir()
        sibling = checkout / "scripts" / "structured_memory.py"
        if explicit and not checkout.is_dir():
            self.fail(f"FAH_SHELL_DIR points to a missing directory: {checkout}")
        if not checkout.is_dir():
            self.skipTest(f"shell checkout absent: {checkout}")
        # Каталог чекаута есть: дальше всё обязано быть валидным каноном.
        self.assertTrue(
            sibling.is_file(), f"shell checkout present but copy missing: {sibling}"
        )
        try:
            raw = sibling.read_bytes()
        except OSError as exc:
            self.fail(f"shell copy is unreadable: {sibling}: {exc}")
        digest = hashlib.sha256(raw).hexdigest()
        # Несовпадение с пином = дрейф канона (или чужой checkout) и обязано
        # падать: skip остаётся только для реального отсутствия чекаута выше.
        self.assertEqual(
            digest,
            EXPECTED_SHA256,
            "sibling fah-shell copy content drifted from the pinned canonical "
            f"copy ({sibling}): sha256 {digest[:12]}… != {EXPECTED_SHA256[:12]}…",
        )
        try:
            canonical_names = _top_level_names(raw.decode("utf-8"))
        except (UnicodeDecodeError, SyntaxError) as exc:
            self.fail(f"shell copy is not parseable Python: {sibling}: {exc}")
        work_names = _top_level_names(WORK_COPY.read_text(encoding="utf-8"))
        self.assertLessEqual(
            work_names,
            canonical_names,
            "work copy defines top-level names absent from canonical fah-shell copy",
        )


class SiblingCheckoutStrictnessTest(unittest.TestCase):
    """Регрессия meta-review: pin-guard обязан быть fail-closed.

    Skip разрешён только при реальном отсутствии sibling-каталога fah-shell
    (среда без чекаута). Всё остальное — fail: чужой/битый/нечитаемый контент,
    пропавшая копия внутри существующего чекаута и явный FAH_SHELL_DIR на
    несуществующий путь (ошибка конфигурации, а не «среда без чекаута»).
    """

    GUARDED = (
        "TestStructuredMemoryParity."
        "test_sibling_shell_copy_matches_pinned_canonical_when_present"
    )

    def _run_guarded(self, shell_dir: Path | None) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        if shell_dir is None:
            env.pop("FAH_SHELL_DIR", None)
        else:
            env["FAH_SHELL_DIR"] = str(shell_dir)
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), self.GUARDED],
            cwd=str(WORK_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def _run_guarded_isolated(self) -> subprocess.CompletedProcess:
        """Прогон в изолированном дереве: рядом с «репо» нет fah-shell."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "tests").mkdir(parents=True)
            (root / "scripts").mkdir()
            shutil.copy2(WORK_COPY, root / "scripts" / "structured_memory.py")
            shutil.copy2(
                Path(__file__).resolve(),
                root / "tests" / "test_structured_memory_parity.py",
            )
            env = dict(os.environ)
            env.pop("FAH_SHELL_DIR", None)
            return subprocess.run(
                [
                    sys.executable,
                    str(root / "tests" / "test_structured_memory_parity.py"),
                    self.GUARDED,
                ],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )

    def _assert_failed_without_skip(
        self, proc: subprocess.CompletedProcess, needle: str
    ) -> None:
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("FAILED", proc.stderr)
        self.assertIn(needle, proc.stderr)
        self.assertNotIn("skipped", proc.stderr.lower())

    def test_absent_shell_checkout_still_skips(self) -> None:
        # Единственный законный skip: нет самого каталога чекаута.
        proc = self._run_guarded_isolated()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("skipped=1", proc.stderr)

    def test_mismatched_sibling_content_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            (scripts / "structured_memory.py").write_text(
                "DRIFTED = 'not the pinned canonical copy'\n", encoding="utf-8"
            )
            proc = self._run_guarded(Path(tmp))
        self._assert_failed_without_skip(proc, "drifted")

    def test_nonexistent_fah_shell_dir_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing-checkout"
            proc = self._run_guarded(missing)
        self._assert_failed_without_skip(proc, "FAH_SHELL_DIR")
        self.assertIn(str(missing), proc.stderr)

    def test_checkout_without_copy_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = self._run_guarded(Path(tmp))
        self._assert_failed_without_skip(proc, "copy missing")

    def test_unreadable_copy_fails(self) -> None:
        if os.geteuid() == 0:
            self.skipTest("root ignores file permissions")
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            sibling = scripts / "structured_memory.py"
            sibling.write_text("x = 1\n", encoding="utf-8")
            sibling.chmod(0)
            proc = self._run_guarded(Path(tmp))
        self._assert_failed_without_skip(proc, "unreadable")

    def test_broken_copy_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            (scripts / "structured_memory.py").write_bytes(b"\xff\xfe broken {{{\n")
            proc = self._run_guarded(Path(tmp))
        self._assert_failed_without_skip(proc, "drifted")


if __name__ == "__main__":
    unittest.main()
