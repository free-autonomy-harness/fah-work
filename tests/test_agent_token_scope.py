"""P-H2.7a: App-токен агента ограничен target-репозиторием.

``core/dispatch`` берёт ``repo`` из target-манифеста и передаёт его в
``work/agent`` как ``target_repo``. Этот тест фиксирует контракт между YAML
манифеста и scope токена: wildcard/``all`` запрещён, а пустой target не может
превратить запрос в токен на всю установку.

Runtime-часть контракта (валидация формата, immune-list, дедупликация)
исполняется в ``work/scripts/resolve_token_repos.py`` и покрыта
``work/tests/test_resolve_token_repos.py``; здесь фиксируется только
статическая проводка workflow: resolve ДО create-github-app-token, токены
берут scope из его output.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import repo_scope  # noqa: E402

WORKFLOW = ROOT / ".github" / "workflows" / "agent.yml"
CORE_TARGETS = ROOT.parent / "core" / "targets"
INLINE_TARGET_MANIFEST = """
alias: sandbox
repo: free-autonomy-harness/harness-sandbox
branch: main
"""
# Единый источник immune-списка — repo_scope.DEFAULT_IMMUNE_REPOS.
IMMUNE_REPOS = set(repo_scope.DEFAULT_IMMUNE_REPOS)


def target_manifests() -> list[dict[str, object]]:
    """Реальные core-манифесты, а в изолированном checkout work — fixture."""
    paths = sorted(CORE_TARGETS.glob("*.yml")) if CORE_TARGETS.is_dir() else []
    if paths:
        manifests: list[dict[str, object]] = []
        for path in paths:
            manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict):
                manifests.append(manifest)
        if manifests:
            return manifests

    fixture = yaml.safe_load(INLINE_TARGET_MANIFEST)
    if not isinstance(fixture, dict):
        raise AssertionError("inline target manifest must be a mapping")
    return [fixture]


class AgentTokenScopeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        # YAML 1.1 превращает ключ `on` в True; поддерживаем обе формы.
        cls.on = cls.doc.get("on", cls.doc.get(True, {}))
        cls.steps = cls.doc["jobs"]["agent"]["steps"]
        cls.target_token = next(
            step for step in cls.steps if step.get("id") == "target-token"
        )
        cls.resolve_step = next(
            step for step in cls.steps if step.get("id") == "resolve"
        )
        cls.immune_step = next(
            step for step in cls.steps if step.get("id") == "immune"
        )

    def test_agent_token_scoped_to_target_repo(self) -> None:
        with_ = self.target_token["with"]
        repositories = str(with_.get("repositories") or "").strip()

        # Наличие явного scope обязательно: без `repositories` action выдаёт
        # токен на всю установку App.
        self.assertTrue(repositories, "target token must have a repository scope")
        self.assertNotEqual(repositories, "*")
        self.assertNotEqual(repositories.lower(), "all")
        self.assertEqual(
            repositories,
            "${{ steps.resolve.outputs.target }}",
            "target token scope must come from the target list of the resolve step",
        )

        # Resolve-шаг идёт ДО первого create-github-app-token и считает scope
        # исполняемым скриптом с immune-фильтром, а не shell-подстановкой.
        step_ids = [step.get("id") or step.get("name") for step in self.steps]
        resolve_index = step_ids.index("resolve")
        token_indexes = [
            i
            for i, step in enumerate(self.steps)
            if str(step.get("uses", "")).startswith("actions/create-github-app-token")
        ]
        self.assertTrue(token_indexes, "expected at least one create-github-app-token step")
        for index in token_indexes:
            self.assertLess(
                resolve_index,
                index,
                "resolve step must run before every create-github-app-token step",
            )

        # target_repo приходит из repo в target YAML-манифесте; immune-list
        # берётся из единого источника repo_scope.py (DEFAULT_IMMUNE_LIST),
        # а не из литерала в YAML.
        self.assertEqual(
            self.resolve_step["env"]["TARGET_REPO"],
            "${{ inputs.target_repo }}",
        )
        self.assertEqual(
            self.resolve_step["env"]["ISSUE_REPO"],
            "${{ inputs.issue_repo }}",
        )
        self.assertEqual(
            self.resolve_step["env"]["IMMUNE_LIST"],
            "${{ steps.immune.outputs.list }}",
        )
        self.assertIn("--print-immune-list", self.immune_step["run"])
        self.assertIn("work/scripts/repo_scope.py", self.immune_step["run"])
        self.assertLess(
            step_ids.index("immune"),
            resolve_index,
            "immune list must be resolved before the token scope step",
        )
        self.assertNotIn(
            "fah-manage-settings", self.resolve_step["env"]["IMMUNE_LIST"]
        )
        self.assertNotIn("fah-verify", self.resolve_step["env"]["IMMUNE_LIST"])
        self.assertIn("free-autonomy-harness/fah-proxy", IMMUNE_REPOS)
        self.assertIn("free-autonomy-harness/fah-verify", IMMUNE_REPOS)
        self.assertIn("free-autonomy-harness/fah-manage-settings", IMMUNE_REPOS)
        # create-github-app-token получает `owner:` отдельно и ждёт имена без
        # owner; resolver обязан отдать ровно имя и сверить owner.
        self.assertEqual(
            self.resolve_step["env"]["OWNER"],
            "${{ github.repository_owner }}",
        )
        self.assertIn(
            "resolve_token_repos.py",
            self.resolve_step["run"],
            "scope must be computed by the guarded resolver script",
        )
        self.assertIn(
            "--owner",
            self.resolve_step["run"],
            "resolver must verify the repository owner",
        )
        self.assertIn(
            "--immune-list",
            self.resolve_step["run"],
            "resolver must receive the immune list explicitly",
        )
        for manifest in target_manifests():
            repo = str(manifest.get("repo") or "").strip()
            with self.subTest(target=manifest.get("alias"), repo=repo):
                self.assertTrue(repo, "target manifest must define repo")
                self.assertIn("/", repo)
                self.assertNotIn(repo.lower(), IMMUNE_REPOS)
                self.assertTrue(repo.rsplit("/", 1)[-1])

    def test_two_tokens_have_separate_scopes(self) -> None:
        """Target-токен видит только target, issue-токен — только issue-репо."""
        issue_token = next(step for step in self.steps if step.get("id") == "issue-token")
        self.assertEqual(
            issue_token["with"]["repositories"],
            "${{ steps.resolve.outputs.issue }}",
        )
        self.assertEqual(
            self.target_token["with"]["repositories"],
            "${{ steps.resolve.outputs.target }}",
        )
        # Резолвер вызывается для каждого списка отдельно (--emit).
        self.assertIn("--emit target", self.resolve_step["run"])
        self.assertIn("--emit issue", self.resolve_step["run"])

    def test_all_agent_tokens_have_explicit_repository_scope(self) -> None:
        token_steps = [
            step
            for step in self.steps
            if str(step.get("uses", "")).startswith("actions/create-github-app-token")
        ]
        self.assertGreaterEqual(len(token_steps), 2)
        for step in token_steps:
            name = step.get("name") or step.get("id")
            repositories = str(step.get("with", {}).get("repositories") or "").strip()
            with self.subTest(step=name):
                self.assertTrue(
                    repositories,
                    "every App token must have an explicit repository scope",
                )
                self.assertNotEqual(repositories, "*")
                self.assertNotEqual(repositories.lower(), "all")

    def test_missing_manifest_repo_fails_closed(self) -> None:
        missing = yaml.safe_load("alias: sandbox\nbranch: main\n")
        self.assertIsInstance(missing, dict)
        self.assertFalse(str(missing.get("repo") or "").strip())

        # Manifest без repo не доходит до токенов: input не имеет непустого
        # default, а plan валит issue-режим до checkout'а, поэтому scope не
        # может превратиться в all/*. Dispatch-level required снят ради
        # task-режима (там repo приходит из task-spec и проверяется
        # task-runner'ом).
        target_input = self.on["workflow_dispatch"]["inputs"]["target_repo"]
        self.assertFalse(target_input["required"])
        self.assertFalse(str(target_input.get("default") or "").strip())
        plan_mode = next(
            step
            for step in self.doc["jobs"]["plan"]["steps"]
            if step.get("name") == "Resolve run mode"
        )
        self.assertIn(
            "target_repo and base_sha are required in issue mode",
            plan_mode["run"],
        )

        repositories = str(
            self.target_token["with"].get("repositories") or ""
        ).strip()
        self.assertTrue(repositories)
        self.assertNotEqual(repositories, "*")
        self.assertNotEqual(repositories.lower(), "all")


if __name__ == "__main__":
    unittest.main()
