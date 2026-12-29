"""Runtime-проверка scope для actions/create-github-app-token.

``work/scripts/resolve_token_repos.py`` считает список имён репозиториев
(без owner — так требует ``actions/create-github-app-token`` с ``owner:``)
для токена агента. Статический YAML-тест
(``test_agent_token_scope.py``) фиксирует проводку workflow; этот модуль
исполняет сам скрипт и проверяет runtime-инвариант: immune-репозитории
(дефолтный список ``DEFAULT_IMMUNE_LIST``: ``fah-verify``,
``fah-manage-settings``, ``fah-proxy``) в токен попасть не могут.
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "resolve_token_repos.py"
IMMUNE = (
    "free-autonomy-harness/fah-manage-settings,"
    "free-autonomy-harness/fah-verify,"
    "free-autonomy-harness/fah-proxy"
)
TARGET = "free-autonomy-harness/harness-sandbox"
ISSUE = "free-autonomy-harness/harness-core"
VERIFY = "free-autonomy-harness/fah-verify"
MANAGE = "free-autonomy-harness/fah-manage-settings"
PROXY = "free-autonomy-harness/fah-proxy"


def run_resolver(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


OWNER = "free-autonomy-harness"


def resolve(target: str, issue: str, immune: str = IMMUNE) -> subprocess.CompletedProcess[str]:
    return run_resolver(
        "--target-repo", target,
        "--issue-repo", issue,
        "--owner", OWNER,
        "--immune-list", immune,
    )


class ResolveTokenReposTest(unittest.TestCase):
    # --- валидные случаи -------------------------------------------------

    def test_target_only_when_issue_repo_equals_target(self) -> None:
        result = resolve(TARGET, TARGET)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "harness-sandbox")

    def test_target_and_issue_repos(self) -> None:
        result = resolve(TARGET, ISSUE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "harness-sandbox,harness-core")

    def test_target_and_issue_are_deduplicated(self) -> None:
        result = resolve(TARGET, TARGET)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip().count(",") + 1, 1)

    def test_dedup_is_case_insensitive(self) -> None:
        result = resolve(TARGET, TARGET.upper())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "harness-sandbox")

    def test_output_is_bare_repository_names(self) -> None:
        """Живой баг run 47694918907: owner/name ломал create-github-app-token.

        Action с `owner:` сам подставляет owner и ожидает только имя;
        `owner/name` превращался в `/repos/<owner>/<owner>%2F<name>/installation`
        и все dispatch'и work/agent падали с 404 сразу после старта.
        """
        result = resolve(TARGET, ISSUE)
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in result.stdout.strip().split(","):
            self.assertNotIn("/", name, f"ожидается имя без owner, получено {name!r}")

    def test_foreign_owner_rejected(self) -> None:
        result = run_resolver(
            "--target-repo", "other-org/harness-sandbox",
            "--issue-repo", ISSUE,
            "--owner", OWNER,
            "--immune-list", IMMUNE,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("owner", result.stderr.lower())

    def test_owner_match_is_case_insensitive(self) -> None:
        result = run_resolver(
            "--target-repo", "Free-Autonomy-Harness/Harness-Sandbox",
            "--issue-repo", ISSUE,
            "--owner", OWNER,
            "--immune-list", IMMUNE,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "Harness-Sandbox,harness-core")

    # --- immune-репозитории ----------------------------------------------

    def test_immune_verify_as_target_rejected(self) -> None:
        result = resolve(VERIFY, ISSUE)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())
        self.assertIn(VERIFY, result.stderr)

    def test_immune_verify_as_issue_rejected(self) -> None:
        result = resolve(TARGET, VERIFY)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())
        self.assertIn(VERIFY, result.stderr)

    def test_immune_manage_settings_as_target_rejected(self) -> None:
        result = resolve(MANAGE, ISSUE)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())
        self.assertIn(MANAGE, result.stderr)

    def test_immune_manage_settings_as_issue_rejected(self) -> None:
        result = resolve(TARGET, MANAGE)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())
        self.assertIn(MANAGE, result.stderr)

    def test_immune_match_is_case_insensitive(self) -> None:
        result = resolve("free-autonomy-harness/Fah-Verify", ISSUE)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())
        proxy = resolve("free-autonomy-harness/Fah-Proxy", ISSUE)
        self.assertEqual(proxy.returncode, 2)
        self.assertIn("immune", proxy.stderr.lower())

    def test_normal_work_repo_target_still_passes_with_default_list(self) -> None:
        result = run_resolver(
            "--target-repo", "free-autonomy-harness/fah-work",
            "--issue-repo", ISSUE,
            "--owner", OWNER,
            "--emit", "target",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "fah-work")

    def test_custom_immune_list_is_enforced(self) -> None:
        result = resolve("acme/secret", ISSUE, immune="acme/secret")
        self.assertEqual(result.returncode, 2)
        self.assertIn("acme/secret", result.stderr)

    def test_immune_proxy_as_target_rejected(self) -> None:
        result = resolve(PROXY, ISSUE)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())
        self.assertIn(PROXY, result.stderr)

    def test_immune_proxy_as_issue_rejected(self) -> None:
        result = resolve(TARGET, PROXY)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())
        self.assertIn(PROXY, result.stderr)

    def test_default_immune_list_rejects_proxy_without_flag(self) -> None:
        """Прод-путь workflow не передаёт свой список: default = DEFAULT_IMMUNE_LIST."""
        result = run_resolver(
            "--target-repo", PROXY,
            "--issue-repo", ISSUE,
            "--owner", OWNER,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())
        self.assertIn(PROXY, result.stderr)

    def test_empty_immune_entry_fails_closed(self) -> None:
        result = resolve(TARGET, ISSUE, immune="free-autonomy-harness/fah-verify,," + MANAGE)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune-list", result.stderr)

    # --- невалидные форматы ----------------------------------------------

    def test_empty_target_repo_rejected(self) -> None:
        result = resolve("", ISSUE)
        self.assertEqual(result.returncode, 2)
        self.assertTrue(result.stderr.strip())

    def test_empty_issue_repo_rejected(self) -> None:
        result = resolve(TARGET, "")
        self.assertEqual(result.returncode, 2)
        self.assertTrue(result.stderr.strip())

    def test_whitespace_only_repo_rejected(self) -> None:
        result = resolve("   ", ISSUE)
        self.assertEqual(result.returncode, 2)
        self.assertTrue(result.stderr.strip())

    def test_repo_without_slash_rejected(self) -> None:
        result = resolve("harness-sandbox", ISSUE)
        self.assertEqual(result.returncode, 2)

    def test_missing_owner_rejected(self) -> None:
        result = resolve("/harness-sandbox", ISSUE)
        self.assertEqual(result.returncode, 2)

    def test_missing_name_rejected(self) -> None:
        result = resolve("free-autonomy-harness/", ISSUE)
        self.assertEqual(result.returncode, 2)

    def test_too_many_parts_rejected(self) -> None:
        result = resolve("free-autonomy-harness/nested/harness-sandbox", ISSUE)
        self.assertEqual(result.returncode, 2)

    def test_special_characters_rejected(self) -> None:
        for bad in (
            "free autonomia/harness-sandbox",
            "owner/name;rm -rf /",
            "owner/na$(reboot)me",
            "owner/na*me",
            "owner/name?tab=readme",
            "owner/na\\me",
        ):
            with self.subTest(bad=bad):
                result = resolve(bad, ISSUE)
                self.assertEqual(result.returncode, 2)
                self.assertTrue(result.stderr.strip())

    def test_dotted_names_accepted(self) -> None:
        result = resolve("free-autonomy-harness/harness.sandbox_1.2", ISSUE)
        self.assertEqual(result.returncode, 0, result.stderr)

    # --- раздельные списки для двух токенов -------------------------------

    def emit(self, which: str, target: str = TARGET, issue: str = ISSUE):
        return run_resolver(
            "--target-repo", target,
            "--issue-repo", issue,
            "--owner", OWNER,
            "--immune-list", IMMUNE,
            "--emit", which,
        )

    def test_emit_target_returns_only_target(self) -> None:
        result = self.emit("target")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "harness-sandbox")

    def test_emit_issue_returns_only_issue(self) -> None:
        result = self.emit("issue")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "harness-core")

    def test_emit_issue_still_validates_target(self) -> None:
        """Даже если target не нужен, его immune/owner-проверка не отключается."""
        result = self.emit("issue", target=VERIFY)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())

    def test_emit_target_still_validates_issue(self) -> None:
        result = self.emit("target", issue=MANAGE)
        self.assertEqual(result.returncode, 2)
        self.assertIn("immune", result.stderr.lower())

    def test_missing_required_arguments_fail(self) -> None:
        result = run_resolver("--target-repo", TARGET)
        self.assertNotEqual(result.returncode, 0)

    def test_stderr_message_is_descriptive_for_immune(self) -> None:
        result = resolve(VERIFY, ISSUE)
        self.assertIn("--target-repo", result.stderr)
        self.assertIn("immune", result.stderr.lower())


if __name__ == "__main__":
    unittest.main()
