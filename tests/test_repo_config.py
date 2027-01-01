"""A-39: пин identity-карты owner/repos (образец STREAM_ANCHOR в core).

Карта живёт в fah.config.yml; REPO_ANCHOR + хеш в scripts/repo_scope.py —
единственное место значений. Дрейф = fail-closed.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import repo_scope  # noqa: E402
from repo_scope import RepoConfigError  # noqa: E402


class RepoAnchorPinTest(unittest.TestCase):
    def test_anchor_exact_pin(self) -> None:
        self.assertEqual(
            repo_scope.REPO_ANCHOR,
            {
                "owner": "free-autonomy-harness",
                "repos": {
                    "core": "fah-core",
                    "manage": "fah-manage-settings",
                    "verify": "fah-verify",
                    "work": "fah-work",
                    "shell": "fah-shell",
                    "docs": "fah-docs",
                    "connection": "fah-connection",
                    "console": "fah-console",

                    "proxy": "fah-proxy",
                },
            },
        )
        self.assertEqual(
            repo_scope._repo_map_digest(
                repo_scope.REPO_ANCHOR["owner"], repo_scope.REPO_ANCHOR["repos"]
            ),
            repo_scope.REPO_MAP_SHA256,
        )

    def test_no_full_fah_literals_in_scripts(self) -> None:
        for path in sorted(SCRIPTS.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn(
                "free-autonomy-harness/fah-", text, f"литерал в {path.name}"
            )

    def test_real_config_matches_anchor(self) -> None:
        cfg = repo_scope.load_fah_config()
        self.assertEqual(cfg.get("owner"), repo_scope.REPO_ANCHOR["owner"])
        self.assertEqual(cfg.get("repos"), repo_scope.REPO_ANCHOR["repos"])

    def test_canonical_repo_from_real_config(self) -> None:
        self.assertEqual(repo_scope.canonical_owner(), "free-autonomy-harness")
        self.assertEqual(
            repo_scope.canonical_repo("manage"),
            "free-autonomy-harness/fah-manage-settings",
        )
        self.assertEqual(
            repo_scope.canonical_repo("proxy"),
            "free-autonomy-harness/fah-proxy",
        )
        self.assertEqual(
            repo_scope.canonical_repo("fah-proxy"),
            "free-autonomy-harness/fah-proxy",
        )
        self.assertEqual(
            repo_scope.DEFAULT_IMMUNE_REPOS,
            (
                "free-autonomy-harness/fah-manage-settings",
                "free-autonomy-harness/fah-verify",
                "free-autonomy-harness/fah-proxy",
            ),
        )
        self.assertEqual(
            repo_scope.DEFAULT_IMMUNE_LIST,
            "free-autonomy-harness/fah-manage-settings,"
            "free-autonomy-harness/fah-verify,"
            "free-autonomy-harness/fah-proxy",
        )
        # Review-fix exemption auto-covers every immune role, case-insensitive.
        self.assertIn(
            "free-autonomy-harness/fah-proxy", repo_scope.PR_FIX_IMMUNE_EXEMPT
        )
        self.assertEqual(
            repo_scope.PR_FIX_IMMUNE_EXEMPT,
            frozenset(r.lower() for r in repo_scope.DEFAULT_IMMUNE_REPOS),
        )

    def test_anchor_and_immune_list_import_without_config(self) -> None:
        """repo_scope/test_user_requests импортируются без fah.config.yml."""
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("repo_scope.py", "test_user_requests.py"):
                shutil.copy(SCRIPTS / name, Path(tmp) / name)
            code = (
                "import sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "import repo_scope\n"
                "import test_user_requests\n"
                "print(repo_scope.DEFAULT_IMMUNE_LIST)\n"
            )
            result = subprocess.run(
                [sys.executable, "-c", code, tmp],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        entries = result.stdout.strip().split(",")
        self.assertIn("free-autonomy-harness/fah-manage-settings", entries)
        self.assertIn("free-autonomy-harness/fah-verify", entries)
        self.assertIn("free-autonomy-harness/fah-proxy", entries)

    def test_drift_and_unknown_role_raise(self) -> None:
        drift = {
            "owner": "free-autonomy-harness",
            "repos": dict(repo_scope.REPO_ANCHOR["repos"], core="fah-other"),
        }
        with self.assertRaises(RepoConfigError):
            repo_scope.canonical_repo("core", drift)
        with self.assertRaises(RepoConfigError):
            repo_scope.canonical_repo("no-such-role")
        with self.assertRaises(RepoConfigError):
            repo_scope.canonical_repo("core", {})

    def test_mutated_anchor_raises(self) -> None:
        bad = dict(repo_scope.REPO_ANCHOR["repos"], extra="fah-extra")
        with self.assertRaises(RepoConfigError):
            repo_scope.validate_repo_anchor(
                {"owner": repo_scope.REPO_ANCHOR["owner"], "repos": bad}
            )

    def test_normalize_repo_aliases(self) -> None:
        cfg = {
            "owner": repo_scope.REPO_ANCHOR["owner"],
            "repos": dict(repo_scope.REPO_ANCHOR["repos"]),
            "repo_aliases": {
                "free-autonomy-harness/fah-manage-settings-old": "manage",
                "harness-core": "core",
            },
        }
        self.assertEqual(
            repo_scope.normalize_repo("free-autonomy-harness/fah-manage-settings-old", cfg),
            "free-autonomy-harness/fah-manage-settings",
        )
        self.assertEqual(repo_scope.normalize_repo("harness-core", cfg), "free-autonomy-harness/fah-core")
        self.assertEqual(repo_scope.normalize_repo("owner/fain", cfg), "owner/fain")
        self.assertTrue(repo_scope.same_repo("harness-core", "free-autonomy-harness/fah-core", cfg))
        bad = dict(cfg, repo_aliases={"free-autonomy-harness/old": "no-such-role"})
        with self.assertRaises(RepoConfigError):
            repo_scope.normalize_repo("free-autonomy-harness/old", bad)


if __name__ == "__main__":
    unittest.main()
