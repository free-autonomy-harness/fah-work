"""repo_scope.py: единый валидатор scope одного App-токена.

CLI печатает имя репозитория без owner (create-github-app-token с owner:
ожидает именно имя) и отклоняет чужой owner, immune-репозитории и мусорный
формат. Тот же helper используют resolve_token_repos и workflows
cost-report/test-user.
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "repo_scope.py"
OWNER = "free-autonomy-harness"
IMMUNE = "free-autonomy-harness/fah-manage-settings,free-autonomy-harness/fah-verify"


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def check(repo: str, *extra: str) -> subprocess.CompletedProcess[str]:
    return run(
        "--repo", repo,
        "--owner", OWNER,
        "--immune-list", IMMUNE,
        *extra,
    )


class RepoScopeTest(unittest.TestCase):
    def test_valid_repo_prints_bare_name(self) -> None:
        result = check("free-autonomy-harness/harness-core")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "harness-core")

    def test_owner_match_is_case_insensitive(self) -> None:
        result = check("Free-Autonomy-Harness/Harness-Core")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "Harness-Core")

    def test_foreign_owner_rejected(self) -> None:
        result = check("other-org/harness-core")
        self.assertEqual(result.returncode, 2)
        self.assertIn("owner", result.stderr.lower())

    def test_immune_repos_rejected(self) -> None:
        for repo in ("free-autonomy-harness/fah-verify", "free-autonomy-harness/fah-manage-settings"):
            with self.subTest(repo=repo):
                result = check(repo)
                self.assertEqual(result.returncode, 2)
                self.assertIn("immune", result.stderr.lower())

    def test_empty_repo_rejected_by_default(self) -> None:
        result = check("")
        self.assertEqual(result.returncode, 2)

    def test_empty_repo_allowed_for_optional_input(self) -> None:
        result = check("", "--allow-empty")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_bad_formats_rejected(self) -> None:
        for bad in ("harness-core", "/harness-core", "owner/", "a/b/c", "owner/na me", "owner/na$(id)me"):
            with self.subTest(repo=bad):
                self.assertEqual(check(bad).returncode, 2)

    def test_empty_immune_entry_fails_closed(self) -> None:
        result = run("--repo", "free-autonomy-harness/harness-core", "--immune-list", "a/b,,c/d")
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune-list", result.stderr)


if __name__ == "__main__":
    unittest.main()
