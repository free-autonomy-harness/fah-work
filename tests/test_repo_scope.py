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
VERIFY = "free-autonomy-harness/fah-verify"
MANAGE = "free-autonomy-harness/fah-manage-settings"
CORE = "free-autonomy-harness/harness-core"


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
        for bad in (
            "harness-core",
            "/harness-core",
            "owner/",
            "a/b/c",
            "owner/na me",
            "owner/na$(id)me",
            "owner/..",
            "../repo",
            "./repo",
            "owner/.",
            "./.",
            "../..",
            "owner/a..b",
            "a..b/repo",
            "owner/repo?foo=bar",
            "owner/repo#frag",
            "owner/repo\n",
        ):
            with self.subTest(repo=bad):
                self.assertEqual(check(bad).returncode, 2)

    def test_valid_single_dot_in_name_allowed(self) -> None:
        for name in ("my.repo", ".github"):
            with self.subTest(name=name):
                result = check(f"{OWNER}/{name}")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), name)

    def test_empty_immune_entry_fails_closed(self) -> None:
        result = run("--repo", "free-autonomy-harness/harness-core", "--immune-list", "a/b,,c/d")
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune-list", result.stderr)

    # --- узкое исключение review-fix/pr-fix (вариант B, 2026-12-22) ------
    # Обход immune-list разрешён только для exact PR-репо и только для
    # дефолтных гейт-репо; generic-путь и произвольные immune-записи строги.

    def test_pr_fix_exemption_allows_exact_gate_repos(self) -> None:
        for repo in (VERIFY, MANAGE):
            with self.subTest(repo=repo):
                result = check(repo, "--pr-fix-repo", repo)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), repo.split("/", 1)[1])

    def test_pr_fix_exemption_is_case_insensitive(self) -> None:
        result = check("Free-Autonomy-Harness/FAH-Verify", "--pr-fix-repo", VERIFY)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "FAH-Verify")

    def test_pr_fix_exemption_requires_exact_repo(self) -> None:
        result = check(MANAGE, "--pr-fix-repo", VERIFY)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())

    def test_pr_fix_exemption_does_not_cover_custom_immune_entries(self) -> None:
        result = run(
            "--repo", "acme/secret",
            "--owner", "acme",
            "--immune-list", "acme/secret",
            "--pr-fix-repo", "acme/secret",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())

    def test_pr_fix_exemption_keeps_empty_immune_entry_fail_closed(self) -> None:
        result = run(
            "--repo", VERIFY,
            "--owner", OWNER,
            "--immune-list", "a/b,,c/d",
            "--pr-fix-repo", VERIFY,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune-list", result.stderr)

    def test_generic_agent_path_stays_immune(self) -> None:
        """Без --pr-fix-repo (agent/test-user/cost-report) гейт-репо закрыты."""
        for repo in (VERIFY, MANAGE):
            with self.subTest(repo=repo):
                result = check(repo)
                self.assertEqual(result.returncode, 2)
                self.assertIn("immune", result.stderr.lower())

    def test_pr_fix_repo_does_not_block_regular_repo(self) -> None:
        result = check(CORE, "--pr-fix-repo", VERIFY)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "harness-core")


if __name__ == "__main__":
    unittest.main()
