"""P5.1: несколько NVIDIA_API_KEY_* — распределение issue по слотам ключей.

Контракт:
- прогон получает ровно один ключ на весь прогон;
- слот = ``issue % N`` (0 → N): разные issue уходят на разные ключи,
  повторный запуск той же issue — на тот же ключ;
- одиночный ``NVIDIA_API_KEY`` (без ``_1..N``) — старое поведение, один слот;
- нумерованные ключи читаются с 1 до первого пропуска;
- внутри прогона ключи не смешиваются (preflight/маршруты/сабагенты видят
  только выбранный ``NVIDIA_API_KEY``).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import key_slots  # noqa: E402

import yaml  # noqa: E402

from scripts import run_chain  # noqa: E402

WF = ROOT / ".github" / "workflows" / "agent.yml"
TU_WF = ROOT / ".github" / "workflows" / "test-user.yml"


def git(repo: Path, *args: str) -> None:
    import subprocess

    subprocess.run(["git", "-C", str(repo), *args], check=True,
                   capture_output=True, text=True)


def clean_env(**overrides: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("NVIDIA_API_KEY") and not k.startswith("HARNESS_KEY_SLOT")
    }
    env.update(overrides)
    return env


class AvailableKeysTest(unittest.TestCase):
    def test_numbered_keys_are_read_in_order(self) -> None:
        env = clean_env(NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_3="k3")
        self.assertEqual(key_slots.available_keys(env), {1: "k1", 2: "k2", 3: "k3"})
        self.assertEqual(key_slots.slot_count(env), 15)

    def test_numbering_stops_at_first_gap(self) -> None:
        env = clean_env(NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_4="k4")
        self.assertEqual(key_slots.available_keys(env), {1: "k1", 2: "k2"})

    def test_numbered_keys_beat_single_key(self) -> None:
        env = clean_env(NVIDIA_API_KEY="single", NVIDIA_API_KEY_1="k1")
        self.assertEqual(key_slots.available_keys(env), {1: "k1"})

    def test_single_key_fallback(self) -> None:
        env = clean_env(NVIDIA_API_KEY="single")
        self.assertEqual(key_slots.available_keys(env), {1: "single"})
        self.assertEqual(key_slots.slot_count(env), 5)

    def test_no_keys(self) -> None:
        env = clean_env()
        self.assertEqual(key_slots.available_keys(env), {})
        self.assertEqual(key_slots.slot_count(env), 1)

    def test_blank_values_are_ignored(self) -> None:
        env = clean_env(NVIDIA_API_KEY_1="   ")
        self.assertEqual(key_slots.available_keys(env), {})


class SlotForIssueTest(unittest.TestCase):
    def test_distribution_cycles_through_slots(self) -> None:
        self.assertEqual([key_slots.slot_for_issue(i, 3) for i in range(1, 8)],
                         [1, 2, 3, 1, 2, 3, 1])

    def test_issue_divisible_by_n_lands_on_slot_n(self) -> None:
        for issue in (3, 6, 9, 300):
            self.assertEqual(key_slots.slot_for_issue(issue, 3), 3)

    def test_single_slot_always_first(self) -> None:
        for issue in (1, 2, 100, 10**6):
            self.assertEqual(key_slots.slot_for_issue(issue, 1), 1)

    def test_every_slot_gets_equal_share(self) -> None:
        counts = {1: 0, 2: 0, 3: 0}
        for issue in range(1, 301):
            counts[key_slots.slot_for_issue(issue, 3)] += 1
        self.assertEqual(counts, {1: 100, 2: 100, 3: 100})

    def test_invalid_slots_rejected(self) -> None:
        with self.assertRaises(ValueError):
            key_slots.slot_for_issue(1, 0)

    def test_negative_issue_rejected(self) -> None:
        with self.assertRaises(ValueError):
            key_slots.slot_for_issue(-1, 3)


class ApplyKeySlotTest(unittest.TestCase):
    def test_selects_key_by_issue_and_pins_it_in_env(self) -> None:
        env = clean_env(NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_3="k3")
        expected = {1: "k1", 2: "k2", 3: "k3", 4: "k1", 5: "k2", 6: "k3"}
        for issue, key in expected.items():
            with self.subTest(issue=issue):
                env = clean_env(NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_3="k3")
                info = key_slots.apply_key_slot(issue, env)
                self.assertEqual(env["NVIDIA_API_KEY"], key)
                self.assertEqual(info["slot"], issue % 15 or 15)
                self.assertEqual(info["slots"], 15)
                self.assertTrue(info["configured"])
                self.assertEqual(info["source"], "numbered")

    def test_same_issue_gets_same_key_every_time(self) -> None:
        keys = []
        for _ in range(5):
            env = clean_env(NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2")
            key_slots.apply_key_slot(7, env)
            keys.append(env["NVIDIA_API_KEY"])
        self.assertEqual(len(set(keys)), 1)

    def test_no_mixing_numbered_keys_survive_untouched(self) -> None:
        env = clean_env(NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2")
        key_slots.apply_key_slot(1, env)
        self.assertEqual(env["NVIDIA_API_KEY_1"], "k1")
        self.assertEqual(env["NVIDIA_API_KEY_2"], "k2")
        self.assertEqual(env["NVIDIA_API_KEY"], "k1")

    def test_single_key_fallback_keeps_behaviour(self) -> None:
        env = clean_env(NVIDIA_API_KEY="only-key")
        info = key_slots.apply_key_slot(42, env)
        self.assertEqual(env["NVIDIA_API_KEY"], "only-key")
        self.assertEqual(info["slot"], 2)
        self.assertEqual(info["slots"], 5)
        self.assertEqual(info["source"], "single")
        self.assertTrue(info["configured"])

    def test_missing_keys_is_not_an_exception(self) -> None:
        env = clean_env()
        info = key_slots.apply_key_slot(13, env)
        self.assertFalse(info["configured"])
        self.assertEqual(info["source"], "none")
        self.assertNotIn("NVIDIA_API_KEY", env)

    def test_ci_slot_env_is_respected_and_key_not_rewrapped(self) -> None:
        # В CI ключ уже выбран workflow'ом (slot 3 из issue=4, N=3);
        # run_chain не должен пересобирать его из нумерованных секретов.
        env = clean_env(NVIDIA_API_KEY="ci-selected", HARNESS_KEY_SLOT="3", HARNESS_KEY_SLOTS="3")
        info = key_slots.apply_key_slot(4, env)
        self.assertEqual(info["slot"], 3)
        self.assertEqual(info["slots"], 3)
        self.assertEqual(env["NVIDIA_API_KEY"], "ci-selected")


class WorkflowSlotExpressionTest(unittest.TestCase):
    """Workflow должен раздавать ключи тем же правилом, что и Python-код."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load(WF.read_text(encoding="utf-8"))
        cls.on = cls.doc.get("on", cls.doc.get(True))

    def test_key_slot_input_exists_with_safe_default(self) -> None:
        slot = self.on["workflow_dispatch"]["inputs"]["key_slot"]
        self.assertEqual(slot["default"], "")
        self.assertFalse(slot["required"])

    def test_workflow_concurrency_is_per_issue_or_head(self) -> None:
        # Два агента одной issue не параллелятся, даже если один прогон
        # пришёл с key_slot, а другой (ручной) — без него. Issue-less прогон
        # ключуется по exact head SHA (base_sha), а не по issue.
        concurrency = self.doc["concurrency"]
        self.assertEqual(
            concurrency["group"],
            "work-agent-${{ inputs.target }}-${{ inputs.issue || inputs.base_sha || github.run_id }}",
        )
        self.assertEqual(concurrency["cancel-in-progress"], False)

    def test_job_concurrency_is_resolved_slot(self) -> None:
        # Сериализация по ключу: слот разрешён в plan (inputs.key_slot или
        # issue % N), job-level concurrency видит needs.outputs.
        agent = self.doc["jobs"]["agent"]
        self.assertEqual(agent["needs"], "plan")
        self.assertEqual(
            agent["concurrency"]["group"], "work-agent-slot-${{ needs.plan.outputs.slot }}"
        )
        self.assertEqual(agent["concurrency"]["cancel-in-progress"], False)

    def test_slot_step_computes_one_based_slot_in_plan(self) -> None:
        # Слот 1..N, тот же счёт, что в scripts/key_slots.py и core/dispatch.
        steps = self.doc["jobs"]["plan"]["steps"]
        slot_step = next(s for s in steps if s.get("name") == "Resolve key slot")
        self.assertEqual(slot_step["env"]["KEY_SLOT"], "${{ inputs.key_slot }}")
        self.assertIn("HARNESS_KEY_SLOTS", slot_step["env"]["KEY_SLOTS"])
        self.assertIn("JOB_TIMEOUT_MINUTES", slot_step["env"])
        script = slot_step["run"]
        self.assertIn("% SLOTS", script)
        self.assertIn("-eq 0", script)
        self.assertIn("SLOT=$SLOTS", script)
        # Нормализованный KEY_SLOTS, лимит job'а и бюджет цепочки уходят в outputs.
        self.assertIn('echo "slots=$SLOTS" >> "$GITHUB_OUTPUT"', script)
        self.assertIn('echo "timeout=$JOB_MINUTES" >> "$GITHUB_OUTPUT"', script)
        self.assertIn('"budget=$(( (JOB_MINUTES - 20) * 60 ))"', script)
        self.assertEqual(
            self.doc["jobs"]["plan"]["outputs"]["timeout"],
            "${{ steps.key-slot.outputs.timeout }}",
        )

    def test_secret_lookup_uses_dynamic_queue_selector_and_fails_closed(self) -> None:
        steps = self.doc["jobs"]["agent"]["steps"]
        run_step = next(s for s in steps if s.get("name") == "Run Hermes model chain")
        env = run_step["env"]
        # T107: ключ приходит из селектора очереди Q1 (динамическое имя
        # секрета), а не из ручного слота NVIDIA_API_KEY_<slot>.
        self.assertEqual(
            env["SLOT_KEY"],
            "${{ secrets[steps.nvidia-key.outputs.name] }}",
        )
        self.assertEqual(env["HARNESS_KEY_SLOT"], "${{ needs.plan.outputs.slot }}")
        self.assertEqual(env["HARNESS_KEY_SLOTS"], "${{ needs.plan.outputs.slots }}")
        # Нет секрета слота → шаг падает, а не берёт чужой ключ.
        self.assertIn("fail-closed", run_step["run"])
        self.assertIn('exit 1', run_step["run"])

    # T107: allowlist Q1 — base (legacy) + нечётные индексы 1..15 (MAX 16).
    Q1_ALLOWLIST = [
        "NVIDIA_API_KEY",
        "NVIDIA_API_KEY_1",
        "NVIDIA_API_KEY_3",
        "NVIDIA_API_KEY_5",
        "NVIDIA_API_KEY_7",
        "NVIDIA_API_KEY_9",
        "NVIDIA_API_KEY_11",
        "NVIDIA_API_KEY_13",
        "NVIDIA_API_KEY_15",
    ]

    def test_agent_selects_q1_key_via_queue_selector(self) -> None:
        # Exact selector command: queue issue, discriminator = issue,
        # декларативный конфиг work/fah.config.yml.
        step = next(s for s in self.doc["jobs"]["agent"]["steps"] if s.get("id") == "nvidia-key")
        self.assertEqual(step["name"], "Select NVIDIA key (Q1 issue queue)")
        run = step["run"]
        self.assertIn("select-queue", run)
        self.assertIn("--queue issue", run)
        self.assertIn("--config work/fah.config.yml", run)
        self.assertIn("--discriminator", run)
        self.assertEqual(step["env"]["DISCRIMINATOR"], "${{ inputs.issue }}")

    def test_agent_selector_env_is_explicit_q1_allowlist(self) -> None:
        # Явный allowlist env: base + нечётные Q1; ни одного чётного (Q2)
        # имени, ни одного toJSON(secrets)/ALL_SECRETS_JSON в workflow.
        step = next(s for s in self.doc["jobs"]["agent"]["steps"] if s.get("id") == "nvidia-key")
        env = step["env"]
        self.assertNotIn("ALL_SECRETS_JSON", env)
        self.assertEqual(sorted(env.keys()), sorted([*self.Q1_ALLOWLIST, "DISCRIMINATOR"]))
        for name in self.Q1_ALLOWLIST:
            self.assertEqual(env[name], "${{ secrets.%s }}" % name)
        text = WF.read_text(encoding="utf-8")
        self.assertNotIn("toJSON(secrets)", text)
        self.assertNotIn("ALL_SECRETS_JSON", text)

    def test_agent_chain_uses_dynamic_secret_name_only(self) -> None:
        # Выбор ключа динамический: literal secrets.NVIDIA_API_KEY_<N>
        # вне шага-селектора недопустим; в job env поимённого списка нет.
        text = WF.read_text(encoding="utf-8")
        selector = next(s for s in self.doc["jobs"]["agent"]["steps"] if s.get("id") == "nvidia-key")
        selector_blob = json.dumps(selector)
        for name in self.Q1_ALLOWLIST:
            self.assertNotIn("${{ secrets.%s }}" % name, selector_blob.replace('${{ secrets.%s }}' % name, ""))
        chain_env = next(
            s for s in self.doc["jobs"]["agent"]["steps"]
            if s.get("name") == "Run Hermes model chain"
        )["env"]
        self.assertNotIn("SINGLE_KEY", chain_env)
        self.assertEqual(
            chain_env["SLOT_KEY"],
            "${{ secrets[steps.nvidia-key.outputs.name] }}",
        )

    def test_agent_selector_run_has_no_literal_secret_names(self) -> None:
        # Селектор выбирает ключ динамически — литералов имён в run нет.
        step = next(s for s in self.doc["jobs"]["agent"]["steps"] if s.get("id") == "nvidia-key")
        for name in self.Q1_ALLOWLIST:
            self.assertNotIn(name, step["run"])

    def test_agent_empty_q1_fails_closed(self) -> None:
        # Пустая Q1: select-queue завершается с ошибкой (код 1), так что шаг
        # селектора красный без fallback; второй рубеж — пустой SLOT_KEY.
        chain = next(
            s for s in self.doc["jobs"]["agent"]["steps"]
            if s.get("name") == "Run Hermes model chain"
        )
        self.assertIn("fail-closed", chain["run"])
        self.assertIn("exit 1", chain["run"])
        self.assertIn('[ -z "${SLOT_KEY:-}" ]', chain["run"])

    def test_odd_even_partition_is_selector_not_slot_arithmetic(self) -> None:
        # odd/even partition живёт в key_slots.py; workflow не содержит
        # ручного `issue % N` выбора ключа. Слот в plan — только контракт
        # сериализации (test_slot_step_computes_one_based_slot_in_plan).
        selector = next(s for s in self.doc["jobs"]["agent"]["steps"] if s.get("id") == "nvidia-key")
        self.assertNotIn("% SLOTS", selector["run"])
        # В run-блоке chain-шага нет ручного слот-выбора ключа.
        chain = next(
            s for s in self.doc["jobs"]["agent"]["steps"]
            if s.get("name") == "Run Hermes model chain"
        )
        self.assertNotIn('NVIDIA_API_KEY="${SINGLE_KEY', chain["run"])
        self.assertNotIn('NVIDIA_API_KEY="$SLOT_KEY"', chain["run"].replace('export NVIDIA_API_KEY="$SLOT_KEY"', ""))

    def test_pyyaml_installed_before_q1_selector(self) -> None:
        # PyYAML обязателен для чтения work/fah.config.yml селектором и
        # ставится до шага Select NVIDIA key (Q1 issue queue).
        names = [s.get("name") for s in self.doc["jobs"]["agent"]["steps"]]
        install = next(s for s in self.doc["jobs"]["agent"]["steps"] if s.get("name") == "Install PyYAML (key selector config)")
        self.assertIn("PyYAML", install["run"])
        self.assertLess(
            names.index("Install PyYAML (key selector config)"),
            names.index("Select NVIDIA key (Q1 issue queue)"),
        )

    def test_only_selected_key_is_exposed_to_the_job(self) -> None:
        # job env не должен перечислять NVIDIA_API_KEY_1..N поимённо
        text = WF.read_text(encoding="utf-8")
        self.assertNotIn("secrets.NVIDIA_API_KEY_2", text)

    def test_no_arithmetic_operators_in_expressions(self) -> None:
        # GitHub expressions не поддерживают арифметику (%/*/-): она только
        # в bash (plan: слот и бюджет цепочки).
        import re

        text = WF.read_text(encoding="utf-8")
        for expr in re.findall(r"\$\{\{.*?\}\}", text):
            self.assertNotIn("%", expr, msg=expr)
            self.assertNotRegex(expr, r"\d\s*[*/+-]\s*\d", msg=expr)


class TaskPathQueueSelectorTest(unittest.TestCase):
    """T107 (follow-up): task-путь выбирает ключ селектором очереди Q1.

    Job task — reusable-вызов task-runner.yml без собственных шагов, поэтому
    селектор живёт в job plan, а caller передаёт секрет по имени из outputs.
    Ручной слот-выбор NVIDIA_API_KEY_<slot> и legacy-одиночка в caller'е
    недопустимы: только динамическое имя из steps.nvidia-key.outputs.name.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load(WF.read_text(encoding="utf-8"))
        cls.text = WF.read_text(encoding="utf-8")
        cls.plan = cls.doc["jobs"]["plan"]
        cls.selector = next(
            s for s in cls.plan["steps"] if s.get("id") == "nvidia-key"
        )
        cls.task_job = cls.doc["jobs"]["task"]

    # T107 allowlist Q1: base (legacy) + нечётные индексы 1..15 (MAX 16);
    # чётные — Q2 (service), в этот allowlist не входят.
    Q1_ALLOWLIST = [
        "NVIDIA_API_KEY",
        "NVIDIA_API_KEY_1",
        "NVIDIA_API_KEY_3",
        "NVIDIA_API_KEY_5",
        "NVIDIA_API_KEY_7",
        "NVIDIA_API_KEY_9",
        "NVIDIA_API_KEY_11",
        "NVIDIA_API_KEY_13",
        "NVIDIA_API_KEY_15",
    ]

    def test_plan_selects_q1_key_via_queue_selector(self) -> None:
        # Точная команда селектора: очередь issue, дискриминатор прогона,
        # декларативный конфиг корня репозитория (plan чекает work без path:).
        self.assertEqual(self.selector["name"], "Select NVIDIA key (Q1 issue queue, task path)")
        run = self.selector["run"]
        self.assertIn("select-queue", run)
        self.assertIn("--queue issue", run)
        self.assertIn("--config fah.config.yml", run)
        self.assertIn("--discriminator", run)
        self.assertEqual(
            self.selector["env"]["DISCRIMINATOR"],
            "${{ inputs.issue || inputs.base_sha || github.run_id }}",
        )

    def test_plan_selector_env_is_explicit_q1_allowlist(self) -> None:
        # Явный allowlist env: base + нечётные Q1; ни одного чётного (Q2)
        # имени; никаких toJSON(secrets)/ALL_SECRETS_JSON в workflow.
        env = self.selector["env"]
        self.assertNotIn("ALL_SECRETS_JSON", env)
        self.assertEqual(sorted(env.keys()), sorted(self.Q1_ALLOWLIST + ["DISCRIMINATOR"]))
        for name in self.Q1_ALLOWLIST:
            self.assertEqual(env[name], "${{ secrets.%s }}" % name)
        self.assertNotIn("toJSON(secrets)", self.text)
        self.assertNotIn("ALL_SECRETS_JSON", self.text)

    def test_plan_selector_run_has_no_literal_secret_names(self) -> None:
        # Селектор выбирает ключ динамически: литеральных имён секретов в
        # run-блоке нет (имена приходят только через allowlist env).
        for name in self.Q1_ALLOWLIST:
            self.assertNotIn(name, self.selector["run"])

    def test_task_job_uses_dynamic_secret_name_only(self) -> None:
        # Caller передаёт секрет строго по имени из outputs селектора; ручной
        # динамический format и legacy-одиночка удалены. Пин скоуплен на job
        # task: issue-путь (job agent) ещё держит свой слот-выбор — это зона
        # PR #144 и он здесь не трогается.
        key = self.task_job["secrets"]["NVIDIA_API_KEY"]
        self.assertEqual(key, "${{ secrets[needs.plan.outputs.nvidia_key_secret] }}")
        task_blob = str(self.task_job["secrets"])
        self.assertNotIn("format('NVIDIA_API_KEY_", task_blob)
        self.assertNotIn("secrets.NVIDIA_API_KEY }}", task_blob)
        self.assertNotIn("|| ''", task_blob)
        self.assertEqual(
            self.plan["outputs"]["nvidia_key_secret"],
            "${{ steps.nvidia-key.outputs.name }}",
        )

    def test_selector_step_preceded_by_checkout_and_pyyaml(self) -> None:
        # Селектор читает scripts/key_slots.py и fah.config.yml из репозитория:
        # checkout и PyYAML стоят до шага селектора (порядок обязателен).
        names = [s.get("name") for s in self.plan["steps"]]
        checkout = next(
            s for s in self.plan["steps"] if s.get("name") == "Checkout work (selector sources)"
        )
        install = next(
            s for s in self.plan["steps"] if s.get("name") == "Install PyYAML (key selector config)"
        )
        self.assertIn("persist-credentials", str(checkout.get("with") or {}))
        self.assertIn("python -m pip install", install["run"])
        self.assertIn("PyYAML", install["run"])
        self.assertLess(names.index("Checkout work (selector sources)"), names.index("Select NVIDIA key (Q1 issue queue, task path)"))
        self.assertLess(names.index("Install PyYAML (key selector config)"), names.index("Select NVIDIA key (Q1 issue queue, task path)"))

    def test_task_path_empty_q1_fails_closed(self) -> None:
        # Fail-closed: пустая Q1 роняет шаг селектора в plan (код 1, без
        # fallback на другую очередь); task job гейтится mode == 'task' и не
        # запускается при провале plan, тихой подмены ключа нет.
        self.assertNotIn("|| ''", self.task_job["secrets"]["NVIDIA_API_KEY"])
        self.assertEqual(self.plan["outputs"]["nvidia_key_secret"], "${{ steps.nvidia-key.outputs.name }}")
        self.assertIn("task", self.doc["jobs"]["task"]["if"])

    def test_agent_path_has_no_plan_selector_dependency(self) -> None:
        # Issue-путь (job agent) выбирает ключ своим селектором/слотом и не
        # зависит от plan-селектора task-пути (output nvidia_key_secret).
        agent_steps = self.doc["jobs"]["agent"]["steps"]
        chain = next(
            s for s in agent_steps if s.get("name") == "Run Hermes model chain"
        )
        self.assertNotIn("needs.plan.outputs.nvidia_key_secret", str(chain["env"]))
        for step in agent_steps:
            self.assertNotIn("needs.plan.outputs.nvidia_key_secret", str(step.get("env") or ""))
        # Caller-зависимость только у job task (needs: plan).
        self.assertEqual(self.doc["jobs"]["agent"]["needs"], "plan")


class RunChainKeySlotTest(unittest.TestCase):
    """Ключ, который видит preflight, — тот же, что записан в meta.json."""

    def test_preflight_and_meta_use_the_same_slot_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            workspace = root / "workspace"
            out = root / "out"
            out.mkdir()
            base.mkdir()
            git(base, "init", "-q")
            git(base, "config", "user.name", "test")
            git(base, "config", "user.email", "test@local")
            (base / "README.md").write_text("base\n", encoding="utf-8")
            git(base, "add", "-A")
            git(base, "commit", "-qm", "base")
            prompt_file = root / "prompt.txt"
            prompt_file.write_text("do the task", encoding="utf-8")
            chain_file = root / "chain.json"
            chain_file.write_text(json.dumps([{
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_NEMOTRON,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")
            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "8", "--base-sha", "a" * 40,
            ]
            env = clean_env(
                NVIDIA_API_KEY_1="key-one", NVIDIA_API_KEY_2="key-two",
                HARNESS2_ENABLED="0",
            )
            seen: list[str] = []

            def fake_preflight(route, *, timeout=300, seed=None):
                seen.append(os.environ.get("NVIDIA_API_KEY", ""))
                return {"exit": 1, "duration_s": 0.0, "error": "stop here"}

            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
                run_chain, "preflight_route", side_effect=fake_preflight
            ), mock.patch.object(
                run_chain, "call_orchestrated_subagent",
                return_value={"status": "failed", "error": "skip"},
            ):
                self.assertEqual(run_chain._main(argv), 1)

            self.assertEqual(seen, ["key-two"])  # issue 8: слот 8 → второй ключ (лимит 5)
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["key_slot"], 8)
            self.assertEqual(meta["key_slots"], 10)


class QueueKeyNamesTest(unittest.TestCase):
    """DYNAMIC_KEY_QUEUES: Q1/Q2 — динамическое обнаружение по чётности."""

    def test_q2_lists_even_numbered_keys_in_order(self) -> None:
        env = clean_env(NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_4="k4", NVIDIA_API_KEY_6="k6")
        self.assertEqual(
            key_slots.queue_key_names("service", env),
            ["NVIDIA_API_KEY_2", "NVIDIA_API_KEY_4", "NVIDIA_API_KEY_6"],
        )

    def test_q2_ignores_base_and_odd_keys(self) -> None:
        env = clean_env(
            NVIDIA_API_KEY="base", NVIDIA_API_KEY_1="k1",
            NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_3="k3",
        )
        self.assertEqual(key_slots.queue_key_names("service", env), ["NVIDIA_API_KEY_2"])

    def test_new_even_key_expands_rotation_without_vars_or_code(self) -> None:
        only_two = clean_env(NVIDIA_API_KEY_2="k2")
        with_four = clean_env(NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_4="k4")
        self.assertEqual(key_slots.queue_key_names("service", only_two), ["NVIDIA_API_KEY_2"])
        self.assertEqual(
            key_slots.queue_key_names("service", with_four),
            ["NVIDIA_API_KEY_2", "NVIDIA_API_KEY_4"],
        )
        # Стабильно по issue: disc 1 → _4, disc 2 → снова _2 (0 → первый).
        self.assertEqual(key_slots.select_queue_key_name("service", 1, with_four), "NVIDIA_API_KEY_4")
        self.assertEqual(key_slots.select_queue_key_name("service", 2, with_four), "NVIDIA_API_KEY_2")

    def test_numbering_gaps_do_not_break_discovery(self) -> None:
        env = clean_env(NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_5="k5", NVIDIA_API_KEY_6="k6")
        self.assertEqual(
            key_slots.queue_key_names("service", env),
            ["NVIDIA_API_KEY_2", "NVIDIA_API_KEY_6"],
        )

    def test_q1_prefers_odd_and_base_only_as_last_resort(self) -> None:
        odd = clean_env(NVIDIA_API_KEY="base", NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_3="k3")
        self.assertEqual(key_slots.queue_key_names("issue", odd), ["NVIDIA_API_KEY_1", "NVIDIA_API_KEY_3"])
        base = clean_env(NVIDIA_API_KEY="base")
        self.assertEqual(key_slots.queue_key_names("issue", base), ["NVIDIA_API_KEY"])

    def test_q2_missing_fails_closed_without_q1_fallback(self) -> None:
        env = clean_env(NVIDIA_API_KEY="q1-base-value", NVIDIA_API_KEY_1="q1-odd-value")
        with self.assertRaises(key_slots.QueueSelectionError) as cm:
            key_slots.select_queue_key_name("service", 5, env)
        message = str(cm.exception)
        self.assertIn("Q1", message)
        self.assertNotIn("q1-base-value", message)
        self.assertNotIn("q1-odd-value", message)

    def test_unknown_queue_rejected(self) -> None:
        with self.assertRaises(ValueError):
            key_slots.queue_key_names("legacy", clean_env())

    def test_existing_agent_slot_behaviour_is_untouched(self) -> None:
        # Q1-путь agent (available_keys/apply_key_slot) не изменился.
        env = clean_env(NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2")
        info = key_slots.apply_key_slot(4, env)
        self.assertEqual(env["NVIDIA_API_KEY"], "k2")
        self.assertEqual(info["slot"], 4)
        self.assertEqual(info["source"], "numbered")


class ConfigAliasTest(unittest.TestCase):
    """fah.config.yml: явный alias приоритетен; недоступен — динамика."""

    def test_available_alias_wins_regardless_of_discriminator(self) -> None:
        env = clean_env(NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_4="k4")
        for disc in (0, 1, 7, 42):
            with self.subTest(disc=disc):
                self.assertEqual(
                    key_slots.select_queue_key_name("service", disc, env, alias="NVIDIA_API_KEY_4"),
                    "NVIDIA_API_KEY_4",
                )

    def test_missing_alias_falls_back_to_dynamic_even(self) -> None:
        env = clean_env(NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_4="k4")
        self.assertEqual(
            key_slots.select_queue_key_name("service", 0, env, alias="NVIDIA_API_KEY_8"),
            "NVIDIA_API_KEY_2",
        )
        self.assertEqual(
            key_slots.select_queue_key_name("service", 1, env, alias="NVIDIA_API_KEY_8"),
            "NVIDIA_API_KEY_4",
        )

    def test_blank_alias_value_counts_as_missing(self) -> None:
        env = clean_env(NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_6="   ")
        self.assertEqual(
            key_slots.select_queue_key_name("service", 0, env, alias="NVIDIA_API_KEY_6"),
            "NVIDIA_API_KEY_2",
        )

    def test_repo_config_declares_q2_alias(self) -> None:
        cfg = key_slots.load_key_config(ROOT / "fah.config.yml")
        self.assertEqual(cfg.get("alias"), "NVIDIA_API_KEY_2")
        self.assertEqual(cfg.get("queue"), "service")

    def test_missing_config_file_means_dynamic_only(self) -> None:
        self.assertEqual(key_slots.load_key_config(ROOT / "no" / "such" / "fah.config.yml"), {})

    def test_invalid_config_fails_closed_without_content_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fah.config.yml"
            path.write_text("providers: [unclosed", encoding="utf-8")
            with self.assertRaises(key_slots.QueueSelectionError) as cm:
                key_slots.load_key_config(path)
            self.assertNotIn("unclosed", str(cm.exception))

    def test_config_oversize_and_symlink_fail_closed(self) -> None:
        config = (
            "providers:\n"
            "  nvidia-service:\n"
            "    secret: NVIDIA_API_KEY_2\n"
            "    queue: service\n"
            "    limit: 1\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "fah.config.yml"
            at_limit = config + "#" * (key_slots.MAX_CONFIG_BYTES - len(config))
            path.write_text(at_limit, encoding="utf-8")
            cfg = key_slots.load_key_config(path)
            self.assertEqual(cfg.get("alias"), "NVIDIA_API_KEY_2")

            path.write_text(at_limit + "x", encoding="utf-8")
            with self.assertRaises(key_slots.QueueSelectionError) as cm:
                key_slots.load_key_config(path)
            self.assertIn("cannot be read", str(cm.exception))

            victim = root / "victim.yml"
            victim.write_text(config, encoding="utf-8")
            link = root / "link.yml"
            link.symlink_to(victim)
            with self.assertRaises(key_slots.QueueSelectionError) as cm:
                key_slots.load_key_config(link)
            self.assertIn("cannot be read", str(cm.exception))

    def test_config_queue_mismatch_fails_closed(self) -> None:
        cfg = {"alias": "NVIDIA_API_KEY_2", "queue": "service"}
        with self.assertRaises(key_slots.QueueSelectionError):
            key_slots.resolve_queue_alias(cfg, "issue")
        self.assertEqual(key_slots.resolve_queue_alias(cfg, "service"), "NVIDIA_API_KEY_2")
        self.assertEqual(key_slots.resolve_queue_alias({}, "service"), "")


class ConfigAliasQueueValidationTest(unittest.TestCase):
    """T111: alias из конфига обязан принадлежать запрошенной очереди."""

    def test_q1_base_alias_rejected_for_q2_without_reading_it(self) -> None:
        # NVIDIA_API_KEY = Q1 (base): для Q2-потребителя это отказ,
        # значение не читается и не попадает в сообщение.
        env = clean_env(NVIDIA_API_KEY="q1-base-value", NVIDIA_API_KEY_2="k2")
        with self.assertRaises(key_slots.QueueSelectionError) as cm:
            key_slots.select_queue_key_name("service", 0, env, alias="NVIDIA_API_KEY")
        self.assertIn("Q1", str(cm.exception))
        self.assertNotIn("q1-base-value", str(cm.exception))

    def test_q1_odd_alias_rejected_for_q2(self) -> None:
        env = clean_env(NVIDIA_API_KEY_1="q1-odd-value", NVIDIA_API_KEY_2="k2")
        with self.assertRaises(key_slots.QueueSelectionError) as cm:
            key_slots.select_queue_key_name("service", 0, env, alias="NVIDIA_API_KEY_1")
        self.assertNotIn("q1-odd-value", str(cm.exception))

    def test_q2_even_alias_rejected_for_q1(self) -> None:
        env = clean_env(NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="q2-value")
        with self.assertRaises(key_slots.QueueSelectionError) as cm:
            key_slots.select_queue_key_name("issue", 0, env, alias="NVIDIA_API_KEY_2")
        self.assertNotIn("q2-value", str(cm.exception))

    def test_valid_even_alias_selected_for_q2(self) -> None:
        env = clean_env(NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_4="k4")
        self.assertEqual(
            key_slots.select_queue_key_name("service", 3, env, alias="NVIDIA_API_KEY_4"),
            "NVIDIA_API_KEY_4",
        )

    def test_valid_base_alias_selected_for_q1(self) -> None:
        env = clean_env(NVIDIA_API_KEY="base")
        self.assertEqual(
            key_slots.select_queue_key_name("issue", 0, env, alias="NVIDIA_API_KEY"),
            "NVIDIA_API_KEY",
        )

    def test_garbage_alias_rejected_without_echoing_it(self) -> None:
        env = clean_env(NVIDIA_API_KEY_2="k2", GARBAGE_ALIAS="garbage-value")
        with self.assertRaises(key_slots.QueueSelectionError) as cm:
            key_slots.select_queue_key_name("service", 0, env, alias="GARBAGE_ALIAS")
        self.assertNotIn("garbage-value", str(cm.exception))

    def test_alias_with_non_ascii_digits_rejected(self) -> None:
        env = clean_env(NVIDIA_API_KEY_2="k2")
        with self.assertRaises(key_slots.QueueSelectionError):
            key_slots.select_queue_key_name("service", 0, env, alias="NVIDIA_API_KEY_٢")


class SelectQueueCliTest(unittest.TestCase):
    """CLI: в $GITHUB_OUTPUT только name=..., значения никогда не печатаются.

    Значения секретов здесь — длинные уникальные маркеры, а не короткие
    ``v2``/``v4``/``v6``: путь конфига печатается в stderr (``alias from
    <path>``), и короткая подстрока может случайно встретиться в TMPDIR
    (флейк при ``TMPDIR=/tmp/v4tmp``).
    """

    def _run(self, *argv: str, secrets: dict[str, str] | None = None,
             github_output: Path | None = None) -> tuple[int, str, str]:
        env_patch: dict[str, str] = {
            "ALL_SECRETS_JSON": json.dumps(secrets or {}),
        }
        if github_output is not None:
            env_patch["GITHUB_OUTPUT"] = str(github_output)
        else:
            env_patch.pop("GITHUB_OUTPUT", None)
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env_patch), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = key_slots.select_queue_cli(["select-queue", *argv])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_writes_only_name_line_to_github_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "github-output.txt"
            # Нет конфига → чистая динамическая чётная ротация.
            code, out, err = self._run(
                "--queue", "service", "--discriminator", "1",
                "--config", str(Path(tmp) / "absent-fah.config.yml"),
                secrets={"NVIDIA_API_KEY_2": "secret-two", "NVIDIA_API_KEY_4": "secret-four"},
                github_output=output,
            )
            self.assertEqual(code, 0)
            self.assertEqual(output.read_text(encoding="utf-8"), "name=NVIDIA_API_KEY_4\n")
            self.assertEqual(out, "")
            self.assertIn("NVIDIA_API_KEY_4", err)
            self.assertNotIn("secret-two", err)
            self.assertNotIn("secret-four", err)

    def test_config_alias_priority_through_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "fah.config.yml"
            config.write_text(
                "providers:\n  nvidia:\n    secret: NVIDIA_API_KEY_4\n    queue: service\n",
                encoding="utf-8",
            )
            output = Path(tmp) / "github-output.txt"
            # Динамика по disc 0 выбрала бы _2; alias из конфига приоритетен.
            code, _, err = self._run(
                "--queue", "service", "--discriminator", "0", "--config", str(config),
                secrets={"NVIDIA_API_KEY_2": "secret-two", "NVIDIA_API_KEY_4": "secret-four"},
                github_output=output,
            )
            self.assertEqual(code, 0)
            self.assertEqual(output.read_text(encoding="utf-8"), "name=NVIDIA_API_KEY_4\n")
            self.assertNotIn("secret-two", err)
            self.assertNotIn("secret-four", err)

    def test_empty_queue_fails_closed_with_reason_and_no_values(self) -> None:
        code, _, err = self._run(
            "--queue", "service", "--discriminator", "3",
            secrets={"NVIDIA_API_KEY": "q1-base-value", "NVIDIA_API_KEY_1": "q1-odd-value"},
        )
        self.assertEqual(code, 1)
        self.assertIn("Q1", err)
        self.assertNotIn("q1-base-value", err)
        self.assertNotIn("q1-odd-value", err)

    def test_invalid_secrets_json_fails_closed_without_content_leak(self) -> None:
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"ALL_SECRETS_JSON": '{"NVIDIA_API_KEY_2": "leaked-value"'}), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = key_slots.select_queue_cli(["select-queue", "--queue", "service", "--discriminator", "0"])
        self.assertEqual(code, 1)
        self.assertIn("not valid JSON", stderr.getvalue())
        self.assertNotIn("leaked-value", stderr.getvalue())

    def _run_controlled(self, *argv: str, env: dict[str, str]) -> tuple[int, str, str]:
        # Полностью контролируемое окружение: проверяем приоритет источников.
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = key_slots.select_queue_cli(["select-queue", *argv])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_invalid_alias_fails_before_writing_github_output(self) -> None:
        # Q1-base alias при queue service → отказ ДО записи name= в $GITHUB_OUTPUT.
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "fah.config.yml"
            config.write_text(
                "providers:\n  nvidia:\n    secret: NVIDIA_API_KEY\n    queue: service\n",
                encoding="utf-8",
            )
            output = Path(tmp) / "github-output.txt"
            code, out, err = self._run_controlled(
                "--queue", "service", "--discriminator", "0", "--config", str(config),
                env={
                    "NVIDIA_API_KEY": "q1-base-value",
                    "NVIDIA_API_KEY_2": "secret-two",
                    "GITHUB_OUTPUT": str(output),
                },
            )
            self.assertEqual(code, 1)
            self.assertIn("queue", err)
            self.assertNotIn("q1-base-value", err)
            self.assertNotIn("secret-two", err)
            self.assertEqual(out, "")
            self.assertFalse(output.exists())

    def test_empty_json_does_not_fall_back_to_env(self) -> None:
        # "{}" задан → JSON-режим: os.environ-ключи НЕ подмешиваются.
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "github-output.txt"
            code, out, err = self._run_controlled(
                "--queue", "service", "--discriminator", "0",
                "--config", str(Path(tmp) / "absent-fah.config.yml"),
                env={
                    "ALL_SECRETS_JSON": "{}",
                    "NVIDIA_API_KEY_2": "env-value",
                    "GITHUB_OUTPUT": str(output),
                },
            )
            self.assertEqual(code, 1)
            self.assertIn("Q2", err)
            self.assertNotIn("env-value", err)
            self.assertEqual(out, "")
            self.assertFalse(output.exists())

    def test_invalid_json_does_not_fall_back_to_env(self) -> None:
        code, out, err = self._run_controlled(
            "--queue", "service", "--discriminator", "0",
            env={
                "ALL_SECRETS_JSON": '{"NVIDIA_API_KEY_2": "leaked-value"',
                "NVIDIA_API_KEY_2": "env-value",
            },
        )
        self.assertEqual(code, 1)
        self.assertIn("not valid JSON", err)
        self.assertNotIn("env-value", err)
        self.assertNotIn("leaked-value", err)
        self.assertEqual(out, "")

    def test_blank_json_uses_env_mode(self) -> None:
        # Env-режим только при отсутствии/пустом ALL_SECRETS_JSON.
        for blank in ("", "   "):
            with self.subTest(blank=repr(blank)):
                code, out, err = self._run_controlled(
                    "--queue", "service", "--discriminator", "0",
                    "--config", "/nonexistent/fah.config.yml",
                    env={"ALL_SECRETS_JSON": blank, "NVIDIA_API_KEY_2": "secret-two"},
                )
                self.assertEqual(code, 0)
                self.assertEqual(out, "name=NVIDIA_API_KEY_2\n")
                self.assertNotIn("secret-two", err)

    def _run_env_mode(self, *argv: str, env: dict[str, str],
                      github_output: Path | None = None) -> tuple[int, str, str]:
        # Env-режим (T110): ALL_SECRETS_JSON отсутствует; allowlist приходит
        # как отдельные переменные окружения (пустые = секрет отсутствует).
        env_patch = dict(env)
        env_patch.pop("ALL_SECRETS_JSON", None)
        if github_output is not None:
            env_patch["GITHUB_OUTPUT"] = str(github_output)
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, env_patch, clear=True), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = key_slots.select_queue_cli(["select-queue", *argv])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_env_mode_selects_even_key_and_ignores_empty_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "github-output.txt"
            code, out, err = self._run_env_mode(
                "--queue", "service", "--discriminator", "1",
                "--config", str(Path(tmp) / "absent-fah.config.yml"),
                env={
                    "NVIDIA_API_KEY": "q1-base",
                    "NVIDIA_API_KEY_2": "secret-two",
                    "NVIDIA_API_KEY_4": "",       # отсутствующий секрет → пустая строка
                    "NVIDIA_API_KEY_6": "secret-six",
                    "NVIDIA_API_KEY_16": "",
                },
                github_output=output,
            )
            self.assertEqual(code, 0)
            # Кандидаты: _2 и _6; discriminator 1 → второй кандидат.
            self.assertEqual(output.read_text(encoding="utf-8"), "name=NVIDIA_API_KEY_6\n")
            self.assertNotIn("secret-two", err)
            self.assertNotIn("secret-six", err)

    def test_env_mode_empty_queue_fails_closed(self) -> None:
        code, _, err = self._run_env_mode(
            "--queue", "service", "--discriminator", "3",
            env={"NVIDIA_API_KEY": "q1-base", "NVIDIA_API_KEY_1": "q1-odd"},
        )
        self.assertEqual(code, 1)
        self.assertIn("Q2", err)
        self.assertNotIn("q1-base", err)
        self.assertNotIn("q1-odd", err)

    def test_env_mode_alias_priority_from_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "fah.config.yml"
            config.write_text(
                "providers:\n  nvidia:\n    secret: NVIDIA_API_KEY_4\n    queue: service\n",
                encoding="utf-8",
            )
            output = Path(tmp) / "github-output.txt"
            code, _, err = self._run_env_mode(
                "--queue", "service", "--discriminator", "0",
                "--config", str(config),
                env={"NVIDIA_API_KEY_2": "secret-two", "NVIDIA_API_KEY_4": "secret-four"},
                github_output=output,
            )
            self.assertEqual(code, 0)
            self.assertEqual(output.read_text(encoding="utf-8"), "name=NVIDIA_API_KEY_4\n")
            self.assertNotIn("secret-four", err)

    def test_negative_discriminator_fails_closed_without_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = self._run(
                "--queue", "service", "--discriminator", "-5",
                "--config", str(Path(tmp) / "absent-fah.config.yml"),
                secrets={"NVIDIA_API_KEY_2": "secret-two-value"},
            )
        self.assertEqual(code, 1)
        self.assertNotIn("secret-two-value", err)


class TestUserWorkflowQueueTest(unittest.TestCase):
    """test-user.yml берёт ключ динамически: allowlist env + secrets[name] (T110)."""

    ALLOWLIST_KEYS = [
        "NVIDIA_API_KEY",
        "NVIDIA_API_KEY_2",
        "NVIDIA_API_KEY_4",
        "NVIDIA_API_KEY_6",
        "NVIDIA_API_KEY_8",
        "NVIDIA_API_KEY_10",
        "NVIDIA_API_KEY_12",
        "NVIDIA_API_KEY_14",
        "NVIDIA_API_KEY_16",
    ]

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = TU_WF.read_text(encoding="utf-8")
        cls.doc = yaml.safe_load(cls.text)
        cls.steps = cls.doc["jobs"]["review"]["steps"]

    def _step_by_name(self, name: str) -> dict:
        return next(s for s in self.steps if s.get("name") == name)

    def test_nvidia_key_step_uses_allowlist_env_and_config(self) -> None:
        step = next(s for s in self.steps if s.get("id") == "nvidia-key")
        env = step["env"]
        self.assertNotIn("ALL_SECRETS_JSON", env)
        for name in self.ALLOWLIST_KEYS:
            self.assertEqual(env[name], "${{ secrets.%s }}" % name)
        self.assertEqual(env["DISCRIMINATOR"], "${{ github.event.inputs.issue }}")
        run = step["run"]
        self.assertIn("select-queue", run)
        self.assertIn("--queue service", run)
        self.assertIn("--config fah.config.yml", run)
        self.assertIn("--discriminator", run)

    def test_workflow_has_no_tojson_secrets(self) -> None:
        # toJSON(secrets) = дамп всех секретов → флаг potentially malicious.
        self.assertNotIn("toJSON(secrets)", self.text)
        self.assertNotIn("ALL_SECRETS_JSON", self.text)

    def test_selector_run_block_has_no_literal_secret_names(self) -> None:
        # Селектор выбирает ключ динамически — литералов ключей в run быть не должно.
        step = next(s for s in self.steps if s.get("id") == "nvidia-key")
        for name in self.ALLOWLIST_KEYS:
            self.assertNotIn(name, step["run"])

    def test_review_steps_use_dynamic_secret_name(self) -> None:
        expected = "${{ secrets[steps.nvidia-key.outputs.name] }}"
        review = self._step_by_name("Test user review")
        self.assertEqual(review["env"]["NVIDIA_API_KEY"], expected)
        browser = self._step_by_name("Browser-driven multi-step probe")
        self.assertEqual(browser["env"]["NVIDIA_API_KEY"], expected)

    def test_no_literal_secret_name_outside_allowlist_step(self) -> None:
        # Литералы секретов допустимы только в allowlist env селектора;
        # остальные шаги берут ключ через secrets[steps.nvidia-key.outputs.name].
        for step in self.steps:
            if step.get("id") == "nvidia-key":
                continue
            blob = json.dumps(step)
            for name in self.ALLOWLIST_KEYS:
                self.assertNotIn(f"secrets.{name}", blob)

    def test_pyyaml_installed_before_key_selection(self) -> None:
        install = self._step_by_name("Install dependencies")
        self.assertIn("PyYAML", install["run"])
        names = [s.get("name") for s in self.steps]
        self.assertLess(
            names.index("Install dependencies"),
            names.index("Select NVIDIA key (Q2 service queue)"),
        )

    def test_repo_config_has_no_secret_values(self) -> None:
        raw = (ROOT / "fah.config.yml").read_text(encoding="utf-8")
        self.assertNotIn("nvapi", raw.lower())


class TwoQueueConfigTest(unittest.TestCase):
    """T106: единый queue-selector и двухочередный fah.config.yml."""

    Q1_ALIAS = "SECRET-LEAK-MARKER-Q1-ALIAS-1a2b3c"
    Q1_ODD = "SECRET-LEAK-MARKER-Q1-ODD-4d5e6f"
    Q2_ALIAS = "SECRET-LEAK-MARKER-Q2-ALIAS-7a8b9c"
    Q2_OTHER = "SECRET-LEAK-MARKER-Q2-OTHER-0d1e2f"

    def _run_cli(
        self,
        *argv: str,
        env: dict[str, str],
        github_output: Path | None = None,
    ) -> tuple[int, str, str]:
        patch = dict(env)
        patch.pop("ALL_SECRETS_JSON", None)
        if github_output is not None:
            patch["GITHUB_OUTPUT"] = str(github_output)
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, patch, clear=True), \
                contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = key_slots.select_queue_cli(["select-queue", *argv])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_repo_config_declares_two_named_nvidia_entries(self) -> None:
        cfg = key_slots.load_key_config(ROOT / "fah.config.yml")
        issue = cfg["providers"]["nvidia-issue"]
        service = cfg["providers"]["nvidia-service"]
        self.assertEqual(issue["secret"], "NVIDIA_API_KEY")
        self.assertEqual(issue["queue"], "issue")
        self.assertEqual(service["secret"], "NVIDIA_API_KEY_2")
        self.assertEqual(service["queue"], "service")
        # Selector выбирает provider-entry по запрошенной queue.
        self.assertEqual(key_slots.resolve_queue_alias(cfg, "issue"), "NVIDIA_API_KEY")
        self.assertEqual(key_slots.resolve_queue_alias(cfg, "service"), "NVIDIA_API_KEY_2")

    def test_cli_selects_alias_for_both_named_queues(self) -> None:
        env = clean_env(
            NVIDIA_API_KEY=self.Q1_ALIAS,
            NVIDIA_API_KEY_3=self.Q1_ODD,
            NVIDIA_API_KEY_2=self.Q2_ALIAS,
            NVIDIA_API_KEY_4=self.Q2_OTHER,
        )
        for queue, expected in (
            ("issue", "NVIDIA_API_KEY"),
            ("service", "NVIDIA_API_KEY_2"),
        ):
            with self.subTest(queue=queue), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "github-output.txt"
                code, out, err = self._run_cli(
                    "--queue", queue, "--discriminator", "1",
                    "--config", str(ROOT / "fah.config.yml"),
                    env=env, github_output=output,
                )
                self.assertEqual(code, 0, err)
                self.assertEqual(out, "")
                self.assertEqual(output.read_text(encoding="utf-8"), f"name={expected}\n")
                for value in (self.Q1_ALIAS, self.Q1_ODD, self.Q2_ALIAS, self.Q2_OTHER):
                    self.assertNotIn(value, out + err)

    def test_single_entry_nvidia_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "fah.config.yml"
            config.write_text(
                "providers:\n"
                "  nvidia:\n"
                "    secret: NVIDIA_API_KEY_3\n"
                "    queue: issue\n"
                "    limit: 5\n",
                encoding="utf-8",
            )
            cfg = key_slots.load_key_config(config)
            self.assertEqual(key_slots.resolve_queue_alias(cfg, "issue"), "NVIDIA_API_KEY_3")
            output = Path(tmp) / "github-output.txt"
            code, out, err = self._run_cli(
                "--queue", "issue", "--discriminator", "0",
                "--config", str(config),
                env={"NVIDIA_API_KEY_3": self.Q1_ODD,
                     "NVIDIA_API_KEY_5": "SECRET-LEAK-MARKER-OTHER-9z8y7x"},
                github_output=output,
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(output.read_text(encoding="utf-8"), "name=NVIDIA_API_KEY_3\n")
            self.assertNotIn(self.Q1_ODD, out + err)

    def test_multiple_matches_for_one_queue_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "fah.config.yml"
            config.write_text(
                "providers:\n"
                "  nvidia-issue:\n"
                "    secret: NVIDIA_API_KEY_2\n"
                "    queue: service\n"
                "    limit: 5\n"
                "  nvidia-service:\n"
                "    secret: NVIDIA_API_KEY_4\n"
                "    queue: service\n"
                "    limit: 5\n",
                encoding="utf-8",
            )
            cfg = key_slots.load_key_config(config)
            with self.assertRaises(key_slots.QueueSelectionError) as cm:
                key_slots.resolve_queue_alias(cfg, "service")
            self.assertIn("ambiguous", str(cm.exception))
            self.assertNotIn(self.Q2_OTHER, str(cm.exception))
            output = Path(tmp) / "github-output.txt"
            code, out, err = self._run_cli(
                "--queue", "service", "--discriminator", "0",
                "--config", str(config),
                env={"NVIDIA_API_KEY_2": self.Q2_ALIAS,
                     "NVIDIA_API_KEY_4": self.Q2_OTHER},
                github_output=output,
            )
            self.assertEqual(code, 1)
            self.assertIn("ambiguous", err)
            self.assertEqual(out, "")
            self.assertFalse(output.exists())
            for value in (self.Q2_ALIAS, self.Q2_OTHER):
                self.assertNotIn(value, out + err)

    def test_no_match_for_queue_is_clean_dynamic_without_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "fah.config.yml"
            config.write_text(
                "providers:\n"
                "  nvidia-issue:\n"
                "    secret: NVIDIA_API_KEY\n"
                "    queue: issue\n"
                "    limit: 5\n",
                encoding="utf-8",
            )
            cfg = key_slots.load_key_config(config)
            # Для service нет match → пустой alias, чистая динамика.
            self.assertEqual(key_slots.resolve_queue_alias(cfg, "service"), "")
            output = Path(tmp) / "github-output.txt"
            code, _, err = self._run_cli(
                "--queue", "service", "--discriminator", "1",
                "--config", str(config),
                env={"NVIDIA_API_KEY": self.Q1_ALIAS,
                     "NVIDIA_API_KEY_2": self.Q2_ALIAS,
                     "NVIDIA_API_KEY_4": self.Q2_OTHER},
                github_output=output,
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(output.read_text(encoding="utf-8"), "name=NVIDIA_API_KEY_4\n")
            # Q2 пуст, есть только Q1 → fail-closed, никакого Q2→Q1 fallback.
            code, out, err = self._run_cli(
                "--queue", "service", "--discriminator", "1",
                "--config", str(config),
                env={"NVIDIA_API_KEY": self.Q1_ALIAS},
            )
            self.assertEqual(code, 1)
            self.assertIn("Q2", err)
            self.assertNotIn(self.Q1_ALIAS, out + err)

    def test_auto_add_odd_three_to_q1_and_even_four_to_q2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            absent = str(Path(tmp) / "absent-fah.config.yml")
            # Q1: base сам по себе; после добавления _3 появляется в динамике.
            base_only = clean_env(NVIDIA_API_KEY=self.Q1_ALIAS)
            for disc in ("0", "1", "7"):
                with self.subTest(stage="base", disc=disc):
                    self.assertEqual(
                        key_slots.select_queue_key_name(
                            "issue", disc, base_only,
                            config=key_slots.load_key_config(absent),
                        ),
                        "NVIDIA_API_KEY",
                    )
            with_three = clean_env(
                NVIDIA_API_KEY=self.Q1_ALIAS,
                NVIDIA_API_KEY_3=self.Q1_ODD,
            )
            for disc in ("0", "5"):
                with self.subTest(stage="add_3", disc=disc):
                    self.assertEqual(
                        key_slots.select_queue_key_name(
                            "issue", disc, with_three,
                            config=key_slots.load_key_config(absent),
                        ),
                        "NVIDIA_API_KEY_3",
                    )
            # Q2: добавление _4 расширяет ротацию без правок конфига/кода.
            two_only = clean_env(NVIDIA_API_KEY_2=self.Q2_ALIAS)
            with_four = clean_env(
                NVIDIA_API_KEY_2=self.Q2_ALIAS,
                NVIDIA_API_KEY_4=self.Q2_OTHER,
            )
            self.assertEqual(
                key_slots.select_queue_key_name(
                    "service", 1, two_only,
                    config=key_slots.load_key_config(absent),
                ),
                "NVIDIA_API_KEY_2",
            )
            self.assertEqual(
                key_slots.select_queue_key_name(
                    "service", 1, with_four,
                    config=key_slots.load_key_config(absent),
                ),
                "NVIDIA_API_KEY_4",
            )

    def test_empty_queue_is_explicit_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "github-output.txt"
            code, out, err = self._run_cli(
                "--queue", "", "--discriminator", "0",
                "--config", str(Path(tmp) / "absent-fah.config.yml"),
                env={"NVIDIA_API_KEY_2": self.Q2_ALIAS},
                github_output=output,
            )
            self.assertEqual(code, 1)
            self.assertIn("unknown queue", err)
            self.assertEqual(out, "")
            self.assertFalse(output.exists())
            self.assertNotIn(self.Q2_ALIAS, out + err)
            with self.assertRaises(ValueError):
                key_slots.resolve_queue_alias({}, "")

    def test_legacy_single_entry_mismatch_still_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "fah.config.yml"
            config.write_text(
                "providers:\n"
                "  nvidia:\n"
                "    secret: NVIDIA_API_KEY_2\n"
                "    queue: service\n",
                encoding="utf-8",
            )
            cfg = key_slots.load_key_config(config)
            with self.assertRaises(key_slots.QueueSelectionError):
                key_slots.resolve_queue_alias(cfg, "issue")


class ShaDiscriminatorTest(unittest.TestCase):
    """T107 follow-up (BLOCKER B1): task-путь передаёт SHA вместо issue.

    В task-режиме agent.yml ``inputs.issue`` пуст и селектор получает
    40-символьный SHA из ``inputs.base_sha``. Раньше ``int(sha)`` ронял шаг
    при живых Q1-ключах — job task никогда не стартовал. Теперь hex-строка
    хэшируется детерминированно (int-путь issue не изменился).
    """

    SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4"
    EVEN_POOL = clean_env(NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_4="k4")
    ODD_POOL = clean_env(NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_3="k3")
    BASE_POOL = clean_env(NVIDIA_API_KEY="base")

    def test_sha_discriminator_is_accepted_and_deterministic(self) -> None:
        # Один и тот же SHA → один и тот же ключ (во всех очередях); регистр
        # hex не влияет (нормализация в нижний регистр до хэша). Очередь
        # соответствует пулу: чётные ключи — Q2, base/нечётные — Q1.
        for queue, pool in (
            ("issue", self.BASE_POOL),
            ("issue", self.ODD_POOL),
            ("service", self.EVEN_POOL),
        ):
            first = key_slots.select_queue_key_name(queue, self.SHA, pool)
            again = key_slots.select_queue_key_name(queue, self.SHA, pool)
            upper = key_slots.select_queue_key_name(queue, self.SHA.upper(), pool)
            with self.subTest(queue=queue, pool=sorted(k for k in pool if k.startswith("NVIDIA"))):
                self.assertEqual(first, again)
                self.assertEqual(first, upper)
                self.assertTrue(first.startswith("NVIDIA_API_KEY"))

    def test_sha_selection_follows_documented_formula(self) -> None:
        # Формула из docstring: int(sha256(hex_lower)[:16], 16) % len(pool).
        index = int(hashlib.sha256(self.SHA.encode("ascii")).hexdigest()[:16], 16)
        pool = ["NVIDIA_API_KEY_1", "NVIDIA_API_KEY_3"]
        self.assertEqual(
            key_slots.select_queue_key_name("issue", self.SHA, self.ODD_POOL),
            pool[index % len(pool)],
        )
        even = ["NVIDIA_API_KEY_2", "NVIDIA_API_KEY_4"]
        self.assertEqual(
            key_slots.select_queue_key_name("service", self.SHA, self.EVEN_POOL),
            even[index % len(even)],
        )

    def test_sha_differs_from_int_discriminator_but_stays_stable(self) -> None:
        # SHA не приводится к int и не совпадает с int-путём: разные формы —
        # разное распределение, но обе детерминированы.
        by_int = key_slots.select_queue_key_name("issue", 5, self.ODD_POOL)
        by_sha = key_slots.select_queue_key_name("issue", "5", self.ODD_POOL)
        self.assertEqual(by_int, by_sha)  # int-семантика не изменилась
        by_sha40 = key_slots.select_queue_key_name("issue", self.SHA, self.ODD_POOL)
        self.assertIn(by_sha40, ("NVIDIA_API_KEY_1", "NVIDIA_API_KEY_3"))

    def test_cli_accepts_sha_discriminator(self) -> None:
        # Live-путь гейта: CLI select-queue с SHA-дискриминатором — exit 0,
        # в $GITHUB_OUTPUT только имя; повторный вызов даёт то же имя.
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "github-output.txt"
            config = Path(tmp) / "fah.config.yml"
            config.write_text(
                "providers:\n"
                "  nvidia-issue:\n"
                "    secret: NVIDIA_API_KEY\n"
                "    queue: issue\n",
                encoding="utf-8",
            )
            argv = [
                "select-queue", "--queue", "issue",
                "--discriminator", self.SHA,
                "--config", str(config),
            ]
            env = {"NVIDIA_API_KEY": "k-base", "NVIDIA_API_KEY_1": "k1"}
            stdout, stderr = io.StringIO(), io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), \
                    contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = key_slots.select_queue_cli(argv)
            self.assertEqual(code, 0)
            self.assertEqual(stdout.getvalue(), "name=NVIDIA_API_KEY\n")
            self.assertNotIn("k-base", stderr.getvalue())

    def test_garbage_discriminator_fails_closed_without_echo(self) -> None:
        # Не-int/не-hex мусор — QueueSelectionError без угадывания; значения
        # секретов в сообщение не попадают (пустая строка не проверяется на
        # подстроку: она всегда "содержится" в любом сообщении).
        for garbage in ("not-a-sha!", "-5", "0xabc123", "12g4"):
            for queue in ("issue", "service"):
                with self.subTest(garbage=repr(garbage), queue=queue):
                    with self.assertRaises(key_slots.QueueSelectionError) as cm:
                        key_slots.select_queue_key_name(queue, garbage, self.EVEN_POOL)
                    message = str(cm.exception)
                    self.assertNotIn(garbage, message)
                    self.assertNotIn("k2", message)
                    self.assertNotIn("k4", message)

    def test_empty_discriminator_fails_closed_via_cli(self) -> None:
        # Пустой дискриминатор: fail-closed (код 1) при пустом alias — конфиг
        # отсутствует, до проверки дискриминатора доходит динамика очереди.
        code, out, err = SelectQueueCliTest._run(
            self, "--queue", "issue", "--discriminator", "",
            "--config", "no-such-fah.config.yml",
            secrets={"NVIDIA_API_KEY": "q1-base-value"},
        )
        self.assertEqual(code, 1)
        self.assertIn("discriminator", err)
        self.assertNotIn("q1-base-value", err)
        self.assertEqual(out, "")


if __name__ == "__main__":
    unittest.main()
