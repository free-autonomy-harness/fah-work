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
with a fresh review of the canonical delta, and it is the only pin consulted
when no sibling checkout exists. A sibling checkout that IS present must match
EXPECTED_SHA256 exactly: a mismatch (canonical drift or a foreign checkout)
fails the guard - the content pin is a gate, not a diagnostic. The shared
schema surface (SURFACE_NAMES) and the top-level name subset are checked too,
so a failure says which part of the canon moved. Fail-closed: a missing,
unreadable or unparseable copy, a mismatched surface, a stale pin or an
explicit FAH_SHELL_DIR that does not exist fails; only a genuinely absent
sibling directory skips.
"""

import ast
import hashlib
import json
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

# sha256 of canonical fah-shell scripts/structured_memory.py at
# fah-shell origin/main (9ef08e1; fah-shell#45/T123 provenance with the
# tightened provenance.issue validation). Content pin: no fah-shell head SHA
# is recorded here on purpose. It GATES whenever a sibling checkout is
# present: bump it only after reviewing the canonical delta (a stale pin is a
# failure, not a note). WORK_SHA256 below gates when no sibling is available.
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

# Schema surface shared by both copies. With a sibling checkout present the
# live values are compared; without it they are pinned offline.
SURFACE_NAMES = (
    "REQUIRED", "ALLOWED", "TEXT_FIELDS", "PROVENANCE_ALLOWED",
    "OUTCOME_COUNTS", "OUTCOME_FLAGS",
)

_MISSING = object()


def _literal(node: ast.AST, namespace: dict[str, object]) -> object:
    """Evaluate a schema constant without executing the foreign module."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in namespace:
        return namespace[node.id]
    if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
        values = [_literal(element, namespace) for element in node.elts]
        if isinstance(node, ast.Set):
            return set(values)
        if isinstance(node, ast.Tuple):
            return tuple(values)
        return values
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _literal(node.left, namespace) | _literal(node.right, namespace)
    raise ValueError(f"non-literal constant: {ast.dump(node)[:80]}")


def _source_surface(source: str) -> dict[str, object]:
    """Schema surface of a copy, read from source without importing it."""
    namespace: dict[str, object] = {}
    for node in ast.parse(source).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            try:
                namespace[node.targets[0].id] = _literal(node.value, namespace)
            except ValueError:
                continue
    return {name: namespace[name] for name in SURFACE_NAMES if name in namespace}


def _surface_digest(surface: dict[str, object]) -> str:
    """sha256 of the canonical surface, sensitive to type and tuple order.

    Sets are unordered by definition, so only sets are sorted; tuples and
    lists keep their order, and the container type is part of the payload
    (set vs tuple vs list is a real schema change, not noise).
    """
    payload = {}
    for name, value in sorted(surface.items()):
        if isinstance(value, (set, frozenset)):
            payload[name] = {"type": type(value).__name__, "values": sorted(value)}
        elif isinstance(value, (tuple, list)):
            payload[name] = {"type": type(value).__name__, "values": list(value)}
        else:
            payload[name] = {"type": type(value).__name__, "value": value}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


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
            # Sibling отсутствует: сравнивать не с чем, кроме пина work-копии
            # (защита от односторонней правки без канона рядом).
            digest = hashlib.sha256(WORK_COPY.read_bytes()).hexdigest()
            self.assertEqual(
                digest,
                WORK_SHA256,
                "work copy changed without a sibling checkout to compare against",
            )
            self.skipTest(f"shell checkout absent: {checkout}")
        self.assertTrue(
            sibling.is_file(), f"shell checkout present but copy missing: {sibling}"
        )
        try:
            raw = sibling.read_bytes()
        except OSError as exc:
            self.fail(f"shell copy is unreadable: {sibling}: {exc}")
        try:
            source = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            self.fail(f"shell copy is not valid UTF-8: {sibling}: {exc}")
        try:
            shell_surface = _source_surface(source)
        except SyntaxError as exc:
            self.fail(f"shell copy is not parseable Python: {sibling}: {exc}")
        missing = sorted(set(SURFACE_NAMES) - set(shell_surface))
        self.assertEqual(
            missing,
            [],
            f"canonical schema surface is incomplete ({sibling}): missing {missing}",
        )
        work_surface: dict[str, object] = {}
        work_missing = []
        for name in SURFACE_NAMES:
            value = getattr(memory, name, _MISSING)
            if value is _MISSING:
                work_missing.append(name)
            else:
                work_surface[name] = value
        self.assertEqual(
            work_missing,
            [],
            f"work copy is missing schema constants: {work_missing}",
        )
        self.assertEqual(
            _surface_digest(work_surface),
            _surface_digest(shell_surface),
            "live schema surface differs from the work copy "
            f"({sibling}): work {_surface_digest(work_surface)[:12]}… != "
            f"shell {_surface_digest(shell_surface)[:12]}…",
        )
        live = hashlib.sha256(raw).hexdigest()
        self.assertEqual(
            live,
            EXPECTED_SHA256,
            "sibling fah-shell copy content drifted from the pinned canonical "
            f"copy ({sibling}): sha256 {live[:12]}… != {EXPECTED_SHA256[:12]}…. "
            "Review the canonical delta and bump EXPECTED_SHA256; a foreign "
            "checkout must not pass.",
        )
        work_names = _top_level_names(WORK_COPY.read_text(encoding="utf-8"))
        shell_names = _top_level_names(source)
        self.assertLessEqual(
            work_names,
            shell_names,
            "work copy defines top-level names absent from canonical fah-shell copy",
        )


class SiblingCheckoutStrictnessTest(unittest.TestCase):
    """Регрессия meta-review: pin-guard обязан быть fail-closed.

    Skip разрешён только при реальном отсутствии sibling-каталога fah-shell
    (среда без чекаута). Всё остальное — fail: чужой/битый/нечитаемый контент,
    пропавшая копия внутри существующего чекаута и явный FAH_SHELL_DIR на
    несуществующий путь (ошибка конфигурации, а не «среда без чекаута»).
    Присутствующий sibling обязан совпадать с EXPECTED_SHA256: устаревший пин
    или чужой контент валит тест. Без sibling гейтом остаётся WORK_SHA256.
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

    def _run_guarded_isolated(
        self, work_source: str | None = None, shell_source: str | None = None
    ) -> subprocess.CompletedProcess:
        """Прогон в изолированном дереве.

        Без shell_source рядом с «репо» нет fah-shell (чекаут отсутствует);
        с ним создаётся sibling-каталог с указанной копией канона.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "tests").mkdir(parents=True)
            (root / "scripts").mkdir()
            (root / "scripts" / "structured_memory.py").write_text(
                WORK_COPY.read_text(encoding="utf-8")
                if work_source is None
                else work_source,
                encoding="utf-8",
            )
            if shell_source is not None:
                shell_scripts = Path(tmp) / "fah-shell" / "scripts"
                shell_scripts.mkdir(parents=True)
                (shell_scripts / "structured_memory.py").write_text(
                    shell_source, encoding="utf-8"
                )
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

    def test_absent_shell_checkout_with_changed_work_copy_fails(self) -> None:
        # Без sibling единственный гейт - пин work-копии: правка в одну
        # сторону не должна молча уходить в skip.
        proc = self._run_guarded_isolated(
            WORK_COPY.read_text(encoding="utf-8") + "\n# one-sided edit\n"
        )
        self._assert_failed_without_skip(proc, "without a sibling checkout")

    def test_full_surface_but_foreign_content_fails(self) -> None:
        # Полная surface совпадает, но байты чужие (или пин устарел): exact
        # content-pin обязан валить guard, а не проходить с заметкой.
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            (scripts / "structured_memory.py").write_text(
                WORK_COPY.read_text(encoding="utf-8")
                + "\n# same surface, different bytes than the pin\n",
                encoding="utf-8",
            )
            proc = self._run_guarded(Path(tmp))
        self._assert_failed_without_skip(proc, "content drifted")

    def test_live_surface_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            (scripts / "structured_memory.py").write_text(
                WORK_COPY.read_text(encoding="utf-8") + '\nREQUIRED = {"id"}\n',
                encoding="utf-8",
            )
            proc = self._run_guarded(Path(tmp))
        self._assert_failed_without_skip(proc, "surface differs")

    def test_mismatched_sibling_content_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            (scripts / "structured_memory.py").write_text(
                "DRIFTED = 'not the pinned canonical copy'\n", encoding="utf-8"
            )
            proc = self._run_guarded(Path(tmp))
        self._assert_failed_without_skip(proc, "surface is incomplete")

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
        self._assert_failed_without_skip(proc, "UTF-8")

    def test_syntax_error_copy_fails(self) -> None:
        # Валидный UTF-8, но битый Python: ветка SyntaxError тоже fail-closed.
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / "scripts"
            scripts.mkdir()
            (scripts / "structured_memory.py").write_text(
                "REQUIRED = {\n", encoding="utf-8"
            )
            proc = self._run_guarded(Path(tmp))
        self._assert_failed_without_skip(proc, "not parseable Python")

    def test_work_copy_missing_surface_constant_fails(self) -> None:
        # Потеря work-копией константы surface - внятный fail, не AttributeError.
        work_source = WORK_COPY.read_text(encoding="utf-8").replace(
            'OUTCOME_FLAGS = ("reverted", "negative")', "", 1
        )
        proc = self._run_guarded_isolated(
            work_source=work_source,
            shell_source=WORK_COPY.read_text(encoding="utf-8"),
        )
        self._assert_failed_without_skip(proc, "work copy is missing schema constants")


class SurfaceDigestTest(unittest.TestCase):
    def test_container_type_is_part_of_digest(self) -> None:
        self.assertNotEqual(
            _surface_digest({"TEXT_FIELDS": ("symptom", "cause")}),
            _surface_digest({"TEXT_FIELDS": ["symptom", "cause"]}),
        )

    def test_tuple_order_is_part_of_digest(self) -> None:
        self.assertNotEqual(
            _surface_digest({"TEXT_FIELDS": ("symptom", "cause")}),
            _surface_digest({"TEXT_FIELDS": ("cause", "symptom")}),
        )

    def test_set_order_is_normalized(self) -> None:
        self.assertEqual(
            _surface_digest({"PROVENANCE_ALLOWED": {"run", "issue"}}),
            _surface_digest({"PROVENANCE_ALLOWED": {"issue", "run"}}),
        )


if __name__ == "__main__":
    unittest.main()
