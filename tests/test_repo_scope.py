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
IMMUNE = (
    "free-autonomy-harness/fah-manage-settings,"
    "free-autonomy-harness/fah-verify,"
    "free-autonomy-harness/fah-proxy"
)
VERIFY = "free-autonomy-harness/fah-verify"
MANAGE = "free-autonomy-harness/fah-manage-settings"
PROXY = "free-autonomy-harness/fah-proxy"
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
        for repo in (
            "free-autonomy-harness/fah-verify",
            "free-autonomy-harness/fah-manage-settings",
            "free-autonomy-harness/fah-proxy",
        ):
            with self.subTest(repo=repo):
                result = check(repo)
                self.assertEqual(result.returncode, 2)
                self.assertIn("immune", result.stderr.lower())

    def test_default_immune_list_rejects_manage_verify_proxy(self) -> None:
        """Без --immune-list действует DEFAULT_IMMUNE_LIST (включая fah-proxy)."""
        for repo in (MANAGE, VERIFY, PROXY):
            with self.subTest(repo=repo):
                result = run("--repo", repo, "--owner", OWNER)
                self.assertEqual(result.returncode, 2)
                self.assertIn("immune", result.stderr.lower())

    def test_print_immune_list_is_single_source(self) -> None:
        sys.path.insert(0, str(SCRIPT.parent))
        try:
            import repo_scope
        finally:
            sys.path.pop(0)
        result = run("--print-immune-list")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), repo_scope.DEFAULT_IMMUNE_LIST)
        entries = result.stdout.strip().split(",")
        self.assertIn(PROXY, entries)
        self.assertEqual(len(entries), len(set(entries)))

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
        for repo in (VERIFY, MANAGE, PROXY):
            with self.subTest(repo=repo):
                result = check(repo, "--pr-fix-repo", repo)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), repo.split("/", 1)[1])

    def test_pr_fix_exemption_works_via_default_immune_list(self) -> None:
        """Review-fix шаг task-runner не передаёт --immune-list (default)."""
        result = run("--repo", PROXY, "--owner", OWNER, "--pr-fix-repo", PROXY)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "fah-proxy")
        without_exempt = run("--repo", PROXY, "--owner", OWNER)
        self.assertEqual(without_exempt.returncode, 2)
        self.assertIn("immune", without_exempt.stderr.lower())

    def test_pr_fix_exemption_is_case_insensitive(self) -> None:
        result = check("Free-Autonomy-Harness/FAH-Verify", "--pr-fix-repo", VERIFY)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "FAH-Verify")
        proxy = check("Free-Autonomy-Harness/FAH-Proxy", "--pr-fix-repo", PROXY)
        self.assertEqual(proxy.returncode, 0, proxy.stderr)
        self.assertEqual(proxy.stdout.strip(), "FAH-Proxy")

    def test_pr_fix_exemption_requires_exact_repo(self) -> None:
        for repo, exempt in (
            (MANAGE, VERIFY),
            (PROXY, VERIFY),
            (PROXY, MANAGE),
            (MANAGE, PROXY),
            (VERIFY, PROXY),
        ):
            with self.subTest(repo=repo, exempt=exempt):
                result = check(repo, "--pr-fix-repo", exempt)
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
        for repo in (VERIFY, MANAGE, PROXY):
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
