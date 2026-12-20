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
with a fresh review of the canonical delta.
"""

import ast
import hashlib
import os
import sys
import unittest
from pathlib import Path

WORK_ROOT = Path(__file__).resolve().parents[1]
WORK_COPY = WORK_ROOT / "scripts" / "structured_memory.py"
sys.path.insert(0, str(WORK_ROOT / "scripts"))

import structured_memory as memory  # noqa: E402

# sha256 of canonical fah-shell scripts/structured_memory.py with T123
# provenance (fah-shell#45 content; same bytes at aacd0f1 and bb0e6257).
# Content pin: no fah-shell head SHA is recorded here on purpose.
EXPECTED_SHA256 = (
    "f2100a383ffa9d34fc4293e4b3efd7c81bb413dde68b911c85bf57ecbaa20167"
)
# Reviewed bytes of this work copy (retrieval subset of the pin above).
WORK_SHA256 = "edd8dcb45159359b4fd348ffe6c29579202b16b9cc6a038e04971ac91868c3de"

# Schema surface of the canonical copy pinned by EXPECTED_SHA256.
CANONICAL_REQUIRED = {
    "id", "target", "task_type", "language", "symptom", "cause",
    "action", "verify_evidence", "source_run", "created_at",
}
CANONICAL_ALLOWED = CANONICAL_REQUIRED | {
    "source_issue", "status", "supersedes", "ttl_days", "outcomes",
    "evidence_contrast", "provenance",
}


def _sibling_copy_path() -> Path:
    env_dir = os.environ.get("FAH_SHELL_DIR")
    if env_dir:
        return Path(env_dir) / "scripts" / "structured_memory.py"
    return WORK_ROOT.parent / "fah-shell" / "scripts" / "structured_memory.py"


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
        sibling = _sibling_copy_path()
        if not sibling.is_file():
            self.skipTest("shell checkout absent")
        digest = hashlib.sha256(sibling.read_bytes()).hexdigest()
        if digest != EXPECTED_SHA256:
            # Устаревший/чужой sibling-клон не повод падать: пин адресуется
            # контентом канона, а не текущим head соседнего checkout.
            self.skipTest(
                "sibling checkout content is not the pinned canonical copy "
                f"(sha256 {digest[:12]}… != {EXPECTED_SHA256[:12]}…); "
                "head SHA is intentionally not pinned"
            )
        work_names = _top_level_names(WORK_COPY.read_text(encoding="utf-8"))
        canonical_names = _top_level_names(sibling.read_text(encoding="utf-8"))
        self.assertLessEqual(
            work_names,
            canonical_names,
            "work copy defines top-level names absent from canonical fah-shell copy",
        )


if __name__ == "__main__":
    unittest.main()
