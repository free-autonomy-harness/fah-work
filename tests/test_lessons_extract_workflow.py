"""Вариант B, dispatch-only: `work / lessons-extract` НЕ публикует уроки сам.

Контракт workflow:
- публикация целиком в fah-shell / memory-publish: в этом workflow нет
  ни публикатора уроков, ни шага создания PR/ветки, ни write-токенов к work;
- чекаутов core/fah-core/fah-shell нет вовсе: единственный checkout —
  work (extractor и его зависимости живут в work/scripts);
- extract-путь work (`work/scripts/extract_lesson.py`) не тронут:
  извлекает draft/facts, валидирует по work-копии схемы (дефолт
  extractor'а, без `--structured-memory-dir`);
- результат — artifact `lessons-extract-<run_id>` (draft.json,
  facts.json, карантин) для fah-shell / memory-publish;
- запуск только workflow_dispatch с default branch (main) — guard-канон
  (секреты/токены); run_id опционален (auto-capable: пустой => выбрать
  последний успешный agent run с harness-output);
- run_id выбирается/валидируется скриптом select_lesson_run.py (успех +
  артефакт harness-output), входы только через env;
- после успешного extract делается repository_dispatch в fah-shell узким
  App-токеном (только contents: write на fah-shell), без write в work.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "lessons-extract.yml"

sys.path.insert(0, str(ROOT))

from scripts import key_slots  # noqa: E402


class LessonsExtractWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.doc = yaml.safe_load(cls.text)
        cls.on = cls.doc.get("on", cls.doc.get(True, {}))
        cls.steps = cls.doc["jobs"]["extract"]["steps"]
        cls.by_name = {step.get("name"): step for step in cls.steps}

    def _index(self, name: str) -> int:
        return next(i for i, step in enumerate(self.steps) if step.get("name") == name)

    def _runs(self) -> str:
        return "\n".join(str(step.get("run") or "") for step in self.steps)

    def test_workflow_dispatch_contract_preserved(self) -> None:
        self.assertIn("workflow_dispatch", self.on)
        run_id = self.on["workflow_dispatch"]["inputs"]["run_id"]
        # Backward-compat: ручной run_id сохранён, но опционален для авто-режима.
        self.assertFalse(run_id["required"])
        self.assertEqual(run_id.get("default", ""), "")

    def test_dispatch_only_auto_capable_contract(self) -> None:
        # Канон безопасности (guard): workflow с секретами остаётся dispatch-only.
        triggers = set(self.on) if isinstance(self.on, dict) else {self.on}
        self.assertEqual(triggers, {"workflow_dispatch"})
        # Auto-capable: пустой run_id => select_lesson_run.py выберет последний
        # успешный agent run с harness-output (доверенный dispatch, без workflow_run).
        run_id = self.on["workflow_dispatch"]["inputs"]["run_id"]
        self.assertFalse(run_id["required"])
        self.assertEqual(run_id.get("default", ""), "")

    def test_publication_is_documented_as_fah_shell(self) -> None:
        # Комментарии workflow обязаны называть публикатора (вариант B),
        # а не обещать собственную публикацию.
        self.assertIn("fah-shell / memory-publish", self.text)
        self.assertNotIn("публикует его в снапшот", self.text)

    def test_no_publisher_anywhere(self) -> None:
        self.assertNotIn("publish_lessons", self.text)
        self.assertNotIn("core/scripts/publish_lessons", self.text)
        self.assertNotIn("harness-core", self.text)
        self.assertNotIn("Publish snapshot and EXPERIENCE.md", self.by_name)
        self.assertNotIn("memory/published.json", self._runs())
        self.assertNotIn("EXPERIENCE.md", self._runs())

    def test_no_pr_or_branch_creation(self) -> None:
        runs = self._runs()
        self.assertNotIn("gh pr create", runs)
        self.assertNotIn("git push", runs)
        self.assertNotIn("git checkout -b", runs)
        self.assertNotIn("Open PR with new snapshot", self.by_name)

    def test_no_write_tokens_to_work_repo(self) -> None:
        # Write-токен разрешён только для cross-repo dispatch в fah-shell
        # (contents:write на shell repo). В work никаких write-прав/PR-токенов.
        for step in self.steps:
            with_ = step.get("with") or {}
            self.assertNotEqual(with_.get("permission-pull-requests"), "write")
            self.assertNotEqual(step.get("id"), "work-write")
            self.assertNotEqual(step.get("id"), "fah-shell-read")
            if with_.get("permission-contents") == "write":
                # Единственное исключение: dispatch-токен в fah-shell.
                self.assertEqual(step.get("id"), "shell-dispatch")
                self.assertEqual(with_.get("repositories"), "${{ steps.shell.outputs.name }}")
                self.assertNotIn("permission-pull-requests", with_)
                self.assertNotIn("permission-actions", with_)
        permissions = self.doc.get("permissions") or {}
        self.assertEqual(permissions.get("contents"), "read")
        self.assertEqual(permissions.get("actions"), "read")

    def test_no_core_or_fah_shell_checkout(self) -> None:
        for step in self.steps:
            uses = str(step.get("uses") or "")
            if not uses.startswith("actions/checkout"):
                continue
            with_ = step["with"]
            # Единственный checkout — work; чужих репозиториев нет.
            self.assertNotIn("repository", with_)
            self.assertEqual(with_.get("path"), "work")
            self.assertIs(with_.get("persist-credentials"), False)
        self.assertNotIn("Checkout core", self.text)
        self.assertNotIn("Checkout fah-core", self.text)
        self.assertNotIn("Checkout fah-shell", self.text)
        self.assertNotIn("free-autonomy-harness/fah-shell", self.text)

    def test_work_read_token_is_scoped_to_actions_read(self) -> None:
        step = next(s for s in self.steps if s.get("id") == "work-read")
        self.assertTrue(
            str(step.get("uses", "")).startswith(
                "actions/create-github-app-token"
            )
        )
        with_ = step["with"]
        self.assertEqual(with_["owner"], "${{ github.repository_owner }}")
        # repositories: ждёт имя без owner (CV107), права — только чтение
        # артефактов прогона; contents/pull-requests не запрашиваются.
        self.assertEqual(with_["repositories"], "${{ steps.work.outputs.name }}")
        self.assertEqual(with_["permission-actions"], "read")
        self.assertNotIn("permission-contents", with_)
        self.assertNotIn("permission-pull-requests", with_)

    def test_extract_path_intact_and_uses_work_schema(self) -> None:
        run = self.by_name["Extract lesson from verified run"]["run"]
        self.assertIn("python3 work/scripts/extract_lesson.py", run)
        self.assertIn("--out draft.json", run)
        self.assertIn("--facts-out facts.json", run)
        self.assertIn("--quarantine memory/quarantine", run)
        # Схема — work-копия (дефолт extractor'а): чужого каталога нет.
        self.assertNotIn("--structured-memory-dir", run)

    def test_extract_inputs_via_env_only(self) -> None:
        step = self.by_name["Extract lesson from verified run"]
        env = step.get("env") or {}
        # run_id берётся из валидированного вывода select-run (ручной/авто).
        self.assertEqual(env.get("RUN_ID"), "${{ steps.select-run.outputs.run_id }}")
        self.assertNotIn("${{ inputs.", step.get("run") or "")
        # resolve-шага тоже не должен интерполировать inputs в run.
        resolve = self.by_name["Resolve agent run id"]
        self.assertNotIn("${{ inputs.", resolve.get("run") or "")
        self.assertNotIn("${{ github.event.", resolve.get("run") or "")

    def test_artifact_upload_preserved(self) -> None:
        step = self.by_name["Upload lesson artifacts"]
        self.assertEqual(step.get("if"), "always()")
        self.assertTrue(
            str(step.get("uses", "")).startswith("actions/upload-artifact")
        )
        with_ = step["with"]
        # Имя привязано к выбранному agent run_id (ручной или авто).
        self.assertIn("steps.select-run.outputs.run_id", with_["name"])
        self.assertIn("lessons-extract-", with_["name"])
        for path in ("draft.json", "facts.json", "memory/quarantine/"):
            self.assertIn(path, with_["path"])

    def test_step_order_checkout_token_extract_upload(self) -> None:
        token_idx = next(
            i for i, s in enumerate(self.steps) if s.get("id") == "work-read"
        )
        checkout_idx = self._index("Checkout work")
        resolve_idx = self._index("Resolve agent run id")
        extract_idx = self._index("Extract lesson from verified run")
        upload_idx = self._index("Upload lesson artifacts")
        self.assertLess(checkout_idx, resolve_idx)
        self.assertLess(token_idx, resolve_idx)
        self.assertLess(resolve_idx, extract_idx)
        self.assertLess(extract_idx, upload_idx)

    def test_auto_chain_dispatches_to_fah_shell(self) -> None:
        # Dispatch только после upload, узким токеном на fah-shell.
        upload_idx = self._index("Upload lesson artifacts")
        shell_repo_idx = self._index("Resolve fah-shell repo name")
        dispatch_idx = self._index("Dispatch fah-shell / memory-publish")
        self.assertLess(upload_idx, shell_repo_idx)
        self.assertLess(shell_repo_idx, dispatch_idx)
        step = self.by_name["Dispatch fah-shell / memory-publish"]
        env = step.get("env") or {}
        self.assertEqual(env.get("AGENT_RUN_ID"), "${{ steps.select-run.outputs.run_id }}")
        self.assertEqual(env.get("EXTRACT_RUN_ID"), "${{ github.run_id }}")
        self.assertIn("lessons-extract-", env.get("ARTIFACT_NAME", ""))
        run = step.get("run") or ""
        # dispatches endpoint is used (repository_dispatch event)
        self.assertTrue("dispatches" in run.lower())
        self.assertIn("/dispatches", run)
        self.assertIn("lessons-extract-ready", run)
        # Никаких секретов в лог: токен только в заголовке через env.
        self.assertNotIn("${{ secrets.", run)

    def test_select_run_uses_helper_and_github_token(self) -> None:
        step = self.by_name["Resolve agent run id"]
        run = step.get("run") or ""
        self.assertIn("work/scripts/select_lesson_run.py", run)
        self.assertIn("--artifact harness-output", run)
        self.assertIn("--workflow agent.yml", run)
        env = step.get("env") or {}
        self.assertEqual(env.get("GH_TOKEN"), "${{ steps.work-read.outputs.token }}")
        self.assertEqual(env.get("INPUT_RUN_ID"), "${{ inputs.run_id || '' }}")
        # Dispatch-only: никаких workflow_run/env-событий в resolve-шаге.
        self.assertNotIn("WORKFLOW_RUN_ID", env)
        self.assertNotIn("EVENT_NAME", env)

    def test_job_guard_exact_dispatch_only_main(self) -> None:
        cond = self.doc["jobs"]["extract"]["if"]
        self.assertEqual(
            cond,
            "github.event_name != 'workflow_dispatch' || github.ref == 'refs/heads/main'",
        )


class LessonsExtractQ2QueueTest(unittest.TestCase):
    """Q2 (service) wiring: allowlist env → selector → dynamic secrets[name].

    Контракт T108:
    - lessons/assembler берёт Q2 через существующий
      `key_slots.py select-queue --queue service`, discriminator стабилен
      по numeric run_id, alias из fah.config.yml приоритетен;
    - в extractor передаётся только выбранное ИМЯ:
      `${{ secrets[steps.nvidia-key.outputs.name] }}`;
    - только чётные Q2, base/нечётные Q1 не смешиваются, пустая Q2 →
      fail-closed без Q1 fallback;
    - read-only границы сохранены: без write-токенов и значений секретов.
    """

    EVEN_KEYS = [f"NVIDIA_API_KEY_{n}" for n in range(2, 17, 2)]

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.doc = yaml.safe_load(cls.text)
        cls.steps = cls.doc["jobs"]["extract"]["steps"]

    def _step(self, step_id: str) -> dict:
        return next(s for s in self.steps if s.get("id") == step_id)

    def _by_name(self, name: str) -> dict:
        return next(s for s in self.steps if s.get("name") == name)

    def _run_selector(
        self,
        *,
        env: dict[str, str],
        config: Path,
        discriminator: str,
        github_output: Path | None = None,
    ) -> subprocess.CompletedProcess:
        full_env = {"PATH": os.environ.get("PATH", "")}
        full_env.update(env)
        if github_output is not None:
            full_env["GITHUB_OUTPUT"] = str(github_output)
        return subprocess.run(
            [
                sys.executable,
                "scripts/key_slots.py",
                "select-queue",
                "--queue", "service",
                "--discriminator", discriminator,
                "--config", str(config),
            ],
            cwd=ROOT,
            env=full_env,
            capture_output=True,
            text=True,
        )

    def test_selector_uses_existing_service_queue_cli(self) -> None:
        step = self._step("nvidia-key")
        run = step["run"]
        self.assertIn("work/scripts/key_slots.py", run)
        self.assertIn("select-queue", run)
        self.assertIn("--queue service", run)
        self.assertIn('--discriminator "$DISCRIMINATOR"', run)
        self.assertIn("--config work/fah.config.yml", run)
        # Второго selector'а нет: ровно один шаг вызывает CLI.
        selectors = [
            s for s in self.steps if "select-queue" in str(s.get("run") or "")
        ]
        self.assertEqual(selectors, [step])

    def test_selector_allowlist_is_even_q2_only(self) -> None:
        env = self._step("nvidia-key")["env"]
        key_names = sorted(k for k in env if k != "DISCRIMINATOR")
        self.assertEqual(key_names, sorted(self.EVEN_KEYS))
        for name in self.EVEN_KEYS:
            self.assertEqual(env[name], "${{ secrets.%s }}" % name)
        # Стабильный discriminator: numeric run_id (выбранный/валидированный),
        # вход только через env.
        self.assertEqual(env["DISCRIMINATOR"], "${{ steps.select-run.outputs.run_id }}")
        self.assertNotIn("ALL_SECRETS_JSON", env)

    def test_selector_run_has_no_literal_secret_names(self) -> None:
        run = self._step("nvidia-key")["run"]
        for name in self.EVEN_KEYS:
            self.assertNotIn(name, run)
        self.assertNotIn("secrets.", run)

    def test_extract_uses_selected_name_dynamically(self) -> None:
        env = self._by_name("Extract lesson from verified run")["env"]
        self.assertEqual(
            env["NVIDIA_API_KEY"],
            "${{ secrets[steps.nvidia-key.outputs.name] }}",
        )

    def test_no_literal_nvidia_secret_outside_allowlist_step(self) -> None:
        self.assertNotIn("toJSON(secrets)", self.text)
        for step in self.steps:
            if step.get("id") == "nvidia-key":
                continue
            blob = json.dumps(step)
            self.assertNotRegex(blob, r"secrets\.NVIDIA_API_KEY")

    def test_no_q1_base_or_odd_key_anywhere(self) -> None:
        # base NVIDIA_API_KEY и нечётные индексы = Q1: в Q2-workflow их нет.
        self.assertNotRegex(self.text, r"secrets\.NVIDIA_API_KEY(?!_)")
        for odd in range(1, 17, 2):
            # (?!\d): _1 не должен ловиться внутри _10/_12/_14/_16.
            self.assertNotRegex(
                self.text, rf"secrets\.NVIDIA_API_KEY_{odd}(?!\d)"
            )

    def test_install_pyyaml_before_selector(self) -> None:
        names = [s.get("name") for s in self.steps]
        install_idx = names.index("Install PyYAML (key selector config)")
        select_idx = names.index("Select NVIDIA key (Q2 service queue)")
        checkout_idx = names.index("Checkout work")
        self.assertLess(checkout_idx, install_idx)
        self.assertLess(install_idx, select_idx)

    def test_trusted_read_only_boundaries_unchanged(self) -> None:
        self.assertEqual(
            self.doc["permissions"], {"contents": "read", "actions": "read"}
        )
        self.assertIn("refs/heads/main", self.doc["jobs"]["extract"]["if"])
        self.assertNotIn("permission-actions: write", self.text)
        for step in self.steps:
            with_ = step.get("with") or {}
            self.assertNotEqual(with_.get("permission-pull-requests"), "write")
            # Единственное write-разрешение: узкий dispatch-токен в fah-shell.
            if with_.get("permission-contents") == "write":
                self.assertEqual(step.get("id"), "shell-dispatch")
                self.assertEqual(with_.get("repositories"), "${{ steps.shell.outputs.name }}")
        # При этом read-scope для артефакта прогона сохранён.
        read = self._step("work-read")["with"]
        self.assertEqual(read["permission-actions"], "read")

    def test_empty_q2_fails_closed_without_q1_fallback(self) -> None:
        q1_only = {
            "NVIDIA_API_KEY": "q1-base-value",
            "NVIDIA_API_KEY_1": "q1-odd-value",
        }
        result = self._run_selector(
            env=q1_only, config=ROOT / "fah.config.yml", discriminator="7"
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("Q2", result.stderr)
        self.assertNotIn("name=", result.stdout)
        combined = result.stdout + result.stderr
        for value in q1_only.values():
            self.assertNotIn(value, combined)

    def test_even_rotation_is_stable_and_never_q1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = {name: f"value-{name}" for name in self.EVEN_KEYS}
            selected = []
            for attempt in range(2):
                output = Path(tmp) / f"github-output-{attempt}.txt"
                result = self._run_selector(
                    env=env,
                    config=Path(tmp) / "absent-fah.config.yml",
                    discriminator="12345",
                    github_output=output,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                combined = result.stdout + result.stderr
                for value in env.values():
                    self.assertNotIn(value, combined)
                line = output.read_text(encoding="utf-8").strip()
                self.assertRegex(line, r"^name=NVIDIA_API_KEY_\d+$")
                selected.append(line.split("=", 1)[1])
            # Один discriminator (run_id) → один и тот же Q2-ключ, всегда чётный.
            self.assertEqual(selected[0], selected[1])
            self.assertIn(selected[0], self.EVEN_KEYS)

    # --- A-30: канон fah.config.yml rollout ---
    # Q2-подключение lessons-extract уже на main (#79/T108); эти тесты пинят
    # канонические свойства rollout: alias→dynamic, auto-add `_4`, мусорные
    # имена игнорируются, отсутствующий ключ не подменяется чужим,
    # HARNESS_KEY_SLOTS не выставляется вручную.

    def _allowlisted_names(self) -> list[str]:
        env = self._step("nvidia-key")["env"]
        return sorted(name for name in env if name != "DISCRIMINATOR")

    def _workflow_env(self, live: dict[str, str]) -> dict[str, str]:
        """Env селектора как в workflow: allowlist, отсутствующие секреты пусты."""
        return {name: live.get(name, "") for name in self._allowlisted_names()}

    def _select(self, env: dict[str, str], discriminator: str, config: Path) -> str:
        """Прогнать CLI как workflow и вернуть выбранное ИМЯ (значения не печатаются)."""
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "github-output.txt"
            result = self._run_selector(
                env=env,
                config=config,
                discriminator=discriminator,
                github_output=output,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            combined = result.stdout + result.stderr
            for value in env.values():
                if len(value) >= 4:
                    self.assertNotIn(value, combined)
            line = output.read_text(encoding="utf-8").strip()
            self.assertRegex(line, r"^name=\S+$")
            return line.split("=", 1)[1]

    def test_config_alias_is_forwarded_by_workflow_allowlist(self) -> None:
        # Alias из fah.config.yml обязан попадать в env селектора: иначе его
        # приоритет молча никогда не сработает.
        alias = key_slots.resolve_queue_alias(
            key_slots.load_key_config(ROOT / "fah.config.yml"), "service"
        )
        self.assertTrue(alias)
        self.assertIn(alias, self._allowlisted_names())

    def test_alias_first_then_dynamic_when_alias_key_missing(self) -> None:
        config = ROOT / "fah.config.yml"
        alias = key_slots.resolve_queue_alias(
            key_slots.load_key_config(config), "service"
        )
        live_alias = self._workflow_env(
            {alias: "alias-value", "NVIDIA_API_KEY_4": "four-value"}
        )
        for disc in ("0", "1", "7"):
            self.assertEqual(self._select(live_alias, disc, config), alias)
        no_alias = self._workflow_env({"NVIDIA_API_KEY_4": "four-value"})
        for disc in ("0", "1", "7"):
            self.assertEqual(self._select(no_alias, disc, config), "NVIDIA_API_KEY_4")

    def test_adding_four_expands_rotation_without_code_or_config(self) -> None:
        # Auto-add: секрет _4 появляется в env без правок кода/конфига и сразу
        # участвует в ротации. Один и тот же CLI-вызов, меняется только env.
        config = ROOT / "no-such-fah.config.yml"
        only_two = self._workflow_env({"NVIDIA_API_KEY_2": "value-two"})
        self.assertEqual(
            {self._select(only_two, str(d), config) for d in range(4)},
            {"NVIDIA_API_KEY_2"},
        )
        with_four = self._workflow_env(
            {"NVIDIA_API_KEY_2": "value-two", "NVIDIA_API_KEY_4": "value-four"}
        )
        self.assertEqual(
            [self._select(with_four, str(d), config) for d in range(4)],
            ["NVIDIA_API_KEY_2", "NVIDIA_API_KEY_4"] * 2,
        )

    def test_pool_size_is_discovered_not_hardcoded(self) -> None:
        # Дырявая нумерация: пул = реально живые чётные имена, N не константа.
        config = ROOT / "no-such-fah.config.yml"
        holey = self._workflow_env({"NVIDIA_API_KEY_6": "value-six"})
        for disc in ("0", "5", "12"):
            self.assertEqual(self._select(holey, disc, config), "NVIDIA_API_KEY_6")

    def test_garbage_and_q1_names_never_enter_q2_pool(self) -> None:
        config = ROOT / "no-such-fah.config.yml"
        env = self._workflow_env({"NVIDIA_API_KEY_4": "value-four"})
        env.update(
            {
                "NVIDIA_API_KEY": "q1-base-value",
                "NVIDIA_API_KEY_1": "q1-odd-value",
                "NVIDIA_API_KEY_3": "q1-odd-value-3",
                "NVIDIA_API_KEY_02": "garbage-leading-zero",
                "NVIDIA_API_KEY_18": "garbage-over-allowlist",
                "SUBQ_API_KEY_2": "garbage-wrong-family",
            }
        )
        for disc in ("0", "3", "11"):
            self.assertEqual(self._select(env, disc, config), "NVIDIA_API_KEY_4")

    def test_missing_alias_key_is_not_substituted_by_q1(self) -> None:
        config = ROOT / "fah.config.yml"
        alias = key_slots.resolve_queue_alias(
            key_slots.load_key_config(config), "service"
        )
        env = self._workflow_env({alias: "", "NVIDIA_API_KEY_4": "four-value"})
        env.update({"NVIDIA_API_KEY": "q1-base-value", "NVIDIA_API_KEY_1": "q1-odd-value"})
        self.assertEqual(self._select(env, "0", config), "NVIDIA_API_KEY_4")

    def test_workflow_never_sets_harness_key_slots_manually(self) -> None:
        # Канон: слоты не выставляются вручную; селектор сам обнаруживает ключи.
        self.assertNotIn("HARNESS_KEY_SLOT", self.text)


