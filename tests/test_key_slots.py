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
        self.assertEqual(key_slots.slot_count(env), 3)

    def test_numbering_stops_at_first_gap(self) -> None:
        env = clean_env(NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_4="k4")
        self.assertEqual(key_slots.available_keys(env), {1: "k1", 2: "k2"})

    def test_numbered_keys_beat_single_key(self) -> None:
        env = clean_env(NVIDIA_API_KEY="single", NVIDIA_API_KEY_1="k1")
        self.assertEqual(key_slots.available_keys(env), {1: "k1"})

    def test_single_key_fallback(self) -> None:
        env = clean_env(NVIDIA_API_KEY="single")
        self.assertEqual(key_slots.available_keys(env), {1: "single"})
        self.assertEqual(key_slots.slot_count(env), 1)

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
                self.assertEqual(info["slot"], issue % 3 or 3)
                self.assertEqual(info["slots"], 3)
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
        self.assertEqual(info["slot"], 1)
        self.assertEqual(info["slots"], 1)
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

    def test_concurrency_group_is_slot_based(self) -> None:
        # P5.1: прогоны от core/dispatch попадают в группу слота (1 прогон
        # на слот → не больше N параллельных); ручные запуски без slot —
        # в прежнюю per-issue группу. % в GitHub expressions не работает,
        # поэтому сама группа арифметики не содержит.
        group = self.doc["concurrency"]["group"]
        self.assertIn("work-agent-slot-", group)
        self.assertIn("inputs.key_slot", group)
        self.assertIn("format('work-agent-{0}-{1}', inputs.target, inputs.issue)", group)
        self.assertEqual(self.doc["concurrency"]["cancel-in-progress"], False)
        steps = self.doc["jobs"]["agent"]["steps"]
        slot_step = next(s for s in steps if s.get("name") == "Resolve key slot")
        run = slot_step["run"]
        # Слот всегда считается в bash: KEY_SLOT от dispatch приоритетен,
        # иначе issue % SLOTS с маппингом 0 → N (как slot_for_issue).
        self.assertIn("SLOT=$((ISSUE_N % SLOTS))", run)
        self.assertIn('if [ "$SLOT" -eq 0 ]; then SLOT=$SLOTS; fi', run)
        self.assertIn('SLOT="${KEY_SLOT:-}"', run)

    def test_no_arithmetic_operators_in_expressions(self) -> None:
        # GitHub expressions не поддерживают % — вся арифметика только в bash.
        import re

        text = WF.read_text(encoding="utf-8")
        for expr in re.findall(r"\$\{\{.*?\}\}", text):
            self.assertNotIn("%", expr, msg=expr)

    def test_key_slot_step_computes_one_based_slot(self) -> None:
        # Слот 1..N, тот же счёт, что в scripts/key_slots.py и core/dispatch.
        steps = self.doc["jobs"]["agent"]["steps"]
        slot_step = next(s for s in steps if s.get("name") == "Resolve key slot")
        self.assertEqual(slot_step["env"]["KEY_SLOT"], "${{ inputs.key_slot }}")
        self.assertIn("HARNESS_KEY_SLOTS", slot_step["env"]["KEY_SLOTS"])
        script = slot_step["run"]
        self.assertIn("% SLOTS", script)
        self.assertIn("-eq 0", script)
        self.assertIn("SLOT=$SLOTS", script)

    def test_secret_lookup_uses_bash_computed_slot(self) -> None:
        steps = self.doc["jobs"]["agent"]["steps"]
        run_step = next(s for s in steps if s.get("name") == "Run Hermes model chain")
        env = run_step["env"]
        self.assertEqual(
            env["NVIDIA_API_KEY"],
            "${{ secrets[format('NVIDIA_API_KEY_{0}', steps.key-slot.outputs.slot)] || secrets.NVIDIA_API_KEY }}",
        )
        self.assertEqual(env["HARNESS_KEY_SLOT"], "${{ steps.key-slot.outputs.slot }}")

    def test_only_selected_key_is_exposed_to_the_job(self) -> None:
        # job env не должен перечислять NVIDIA_API_KEY_1..N поимённо
        text = WF.read_text(encoding="utf-8")
        self.assertNotIn("secrets.NVIDIA_API_KEY_2", text)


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
                "name": "only", "provider": "nvidia", "model": run_chain.NVIDIA_GLM53_FLASH,
                "key_env": "NVIDIA_API_KEY", "timeout_seconds": 3600,
            }]), encoding="utf-8")
            argv = [
                "--chain", str(chain_file), "--prompt", str(prompt_file),
                "--base", str(base), "--workspace", str(workspace), "--out", str(out),
                "--target", "sandbox", "--issue", "4", "--base-sha", "a" * 40,
            ]
            env = clean_env(NVIDIA_API_KEY_1="key-one", NVIDIA_API_KEY_2="key-two")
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

            self.assertEqual(seen, ["key-two"])  # issue 4 % 2 == 0 → слот 2
            meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["key_slot"], 2)
            self.assertEqual(meta["key_slots"], 2)


if __name__ == "__main__":
    unittest.main()
