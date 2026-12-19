"""Parity guard for scripts/structured_memory.py vs canonical fah-shell copy.

The canonical copy lives in fah-shell (publisher decides quarantine);
this work copy is derived. EXPECTED_SHA256 is the sha256 of the canonical
fah-shell bytes at the T123 schema change (provenance in ALLOWED), which this
work copy mirrors byte-for-byte.
"""

import hashlib
import os
import unittest
from pathlib import Path

# sha256 of canonical fah-shell scripts/structured_memory.py with T123
# provenance support (fah-shell PR #45 head).
EXPECTED_SHA256 = (
    "f2100a383ffa9d34fc4293e4b3efd7c81bb413dde68b911c85bf57ecbaa20167"
)

WORK_ROOT = Path(__file__).resolve().parents[1]
WORK_COPY = WORK_ROOT / "scripts" / "structured_memory.py"

_PRE_A_FRAGMENT = "(перенесено из harness-work, #231)".encode("utf-8")
_POST_A_FRAGMENT = "(перенесено из fah-work)".encode("utf-8")


def _sibling_copy_path() -> Path:
    env_dir = os.environ.get("FAH_SHELL_DIR")
    if env_dir:
        return Path(env_dir) / "scripts" / "structured_memory.py"
    return WORK_ROOT.parent / "fah-shell" / "scripts" / "structured_memory.py"


class TestStructuredMemoryParity(unittest.TestCase):
    def test_work_copy_matches_canonical_sha256(self):
        digest = hashlib.sha256(WORK_COPY.read_bytes()).hexdigest()
        self.assertEqual(
            digest,
            EXPECTED_SHA256,
            "work scripts/structured_memory.py sha256 != canonical "
            "fah-shell post-PR-A sha256",
        )

    def test_sibling_shell_copy_bytes_match_when_present(self):
        sibling = _sibling_copy_path()
        if not sibling.is_file():
            self.skipTest("shell checkout absent")
        work_bytes = WORK_COPY.read_bytes()
        sibling_bytes = sibling.read_bytes()
        if sibling_bytes == work_bytes:
            return
        # Pre-A window: sibling still carries the old docstring fragment.
        # Pass only if applying exactly that one replacement to the
        # sibling bytes yields the work bytes byte-for-byte.
        if (
            sibling_bytes.count(_PRE_A_FRAGMENT) == 1
            and sibling_bytes.replace(_PRE_A_FRAGMENT, _POST_A_FRAGMENT, 1)
            == work_bytes
        ):
            return
        self.fail(
            "схема изменена в shell без синхронизации work: "
            f"sibling {sibling} bytes differ from work copy {WORK_COPY} "
            "beyond the PR-A docstring replacement"
        )


if __name__ == "__main__":
    unittest.main()
