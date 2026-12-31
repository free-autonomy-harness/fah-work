"""T117: multi-key в key_slots.py — SubQ, декларативная ёмкость, fail-closed.

Контракт (MULTI_KEY_SUPPORT.md, DYNAMIC_KEY_QUEUES.md, LAWS L9):

- SubQ-имена: ``SUBQ_API_KEY`` (ключ 1 = Q4) + ``SUBQ_API_KEY_2..16``
  (allowlist, ASCII-цифры); мусорные имена игнорируются;
- нумерация не обрывается на дыре: живые ключи после пропуска сохраняются;
- ёмкость на ключ объявляется декларативно: ``providers.<provider>.limit``
  в ``fah.config.yml`` (источник истины) + env-override
  ``HARNESS_KEY_LIMIT_<PROVIDER>``, а не константой кода;
  слоты = сумма лимитов живых ключей;
- слот k → ключ: NVIDIA -- k-е имя по кругу; SubQ -- канонический индекс
  ``(k-1)//limit + 1`` (Q6 = 11..15 при лимите 5); нет ключа слота →
  fail-closed, без подмены;
- 1 ключ = прежнее поведение; 2 ключа = резерв/новая очередь;
- значения ключей никогда не попадают в отчёты/ошибки/логи.
"""
from __future__ import annotations

import contextlib
import io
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

VALUE_1 = "subq-secret-value-one"
VALUE_2 = "subq-secret-value-two"
VALUE_4 = "subq-secret-value-four"


def clean_env(**overrides: str) -> dict[str, str]:
    # GITHUB_OUTPUT -- CI-пламбинг, а не данные теста: если он утекает в
    # mock.patch.dict(clear=True), _emit_outputs пишет в файл вместо stdout
    # и CLI-тесты видят пустой stdout (native CI краснел именно на этом).
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("NVIDIA_API_KEY", "SUBQ_API_KEY"))
        and not name.startswith(("HARNESS_KEY_SLOT", "HARNESS_KEY_LIMIT"))
        and name != "GITHUB_OUTPUT"
    }
    env.update(overrides)
    return env


class SubqDiscoveryTest(unittest.TestCase):
    def test_base_key_is_key_one(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1)
        self.assertEqual(
            key_slots.discover_provider_keys("subq", env), {1: "SUBQ_API_KEY"}
        )

    def test_second_key_is_reserve_queue(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2)
        self.assertEqual(
            key_slots.discover_provider_keys("subq", env),
            {1: "SUBQ_API_KEY", 2: "SUBQ_API_KEY_2"},
        )

    def test_gap_does_not_lose_live_keys(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2, SUBQ_API_KEY_4=VALUE_4)
        self.assertEqual(
            key_slots.discover_provider_keys("subq", env),
            {1: "SUBQ_API_KEY", 2: "SUBQ_API_KEY_2", 4: "SUBQ_API_KEY_4"},
        )

    def test_allowlist_ignores_garbage_names(self) -> None:
        env = clean_env(
            SUBQ_API_KEY=VALUE_1,
            SUBQ_API_KEY_1="garbage-one",
            SUBQ_API_KEY_0="garbage-zero",
            SUBQ_API_KEY_17="garbage-over-max",
            SUBQ_API_KEY_2x="garbage-suffix",
            SUBQ_API_KEY_02="garbage-leading-zero",
            SUBQ_API_KEY_٢="garbage-non-ascii",
            subq_api_key_2="garbage-lowercase",
            SUBQ_API_KEY_X="garbage-letter",
        )
        self.assertEqual(
            key_slots.discover_provider_keys("subq", env), {1: "SUBQ_API_KEY"}
        )

    def test_allowlist_upper_bound_is_sixteen(self) -> None:
        env = clean_env(SUBQ_API_KEY_16=VALUE_2, SUBQ_API_KEY_17="garbage")
        self.assertEqual(
            key_slots.discover_provider_keys("subq", env), {16: "SUBQ_API_KEY_16"}
        )

    def test_blank_values_are_ignored(self) -> None:
        env = clean_env(SUBQ_API_KEY="   ", SUBQ_API_KEY_2="")
        self.assertEqual(key_slots.discover_provider_keys("subq", env), {})

    def test_no_keys(self) -> None:
        self.assertEqual(key_slots.discover_provider_keys("subq", clean_env()), {})

    def test_unknown_provider_rejected(self) -> None:
        with self.assertRaises(ValueError):
            key_slots.discover_provider_keys("acme", clean_env())


class CanonicalIndexTest(unittest.TestCase):
    """Ведущий ноль (_01/_02) не канон ни в discovery, ни в alias, ни в слоте."""

    def test_leading_zero_key_is_never_selected(self) -> None:
        env = clean_env(
            NVIDIA_API_KEY_01="leading-zero-value",
            NVIDIA_API_KEY_3="k3",
        )
        # discovery и очередь видят только канонический _3.
        self.assertEqual(
            key_slots.discover_provider_keys("nvidia", env),
            {3: "NVIDIA_API_KEY_3"},
        )
        self.assertEqual(
            key_slots.queue_key_names("issue", env), ["NVIDIA_API_KEY_3"]
        )
        # Alias с ведущим нулём отвергается, даже если переменная живая.
        with self.assertRaises(key_slots.QueueSelectionError) as cm:
            key_slots.select_queue_key_name(
                "issue", 0, env, alias="NVIDIA_API_KEY_01"
            )
        self.assertNotIn("leading-zero-value", str(cm.exception))

    def test_leading_zero_is_not_a_slot_key(self) -> None:
        env = clean_env(NVIDIA_API_KEY_01="leading-zero-value")
        info = key_slots.apply_key_slot(1, env)
        self.assertFalse(info["configured"])
        self.assertEqual(info["source"], "none")
        self.assertNotIn("NVIDIA_API_KEY", env)


class DeclarativeLimitTest(unittest.TestCase):
    def test_unit_limit_without_declaration(self) -> None:
        self.assertEqual(
            key_slots.provider_key_limit("subq", clean_env(), config={}),
            {"limit": 1, "source": "default"},
        )

    def test_declared_subq_limit_via_env_override(self) -> None:
        env = clean_env(HARNESS_KEY_LIMIT_SUBQ="5")
        self.assertEqual(
            key_slots.provider_key_limit("subq", env, config={}),
            {"limit": 5, "source": "env:HARNESS_KEY_LIMIT_SUBQ"},
        )

    def test_config_limit_is_source_of_truth(self) -> None:
        config = key_slots.load_key_config(ROOT / "fah.config.yml")
        # Владелец 31.12: providers.subq удалён из shipped-конфига целиком;
        # без декларации лимит subq — дефолт 1 (source=default).
        self.assertNotIn("subq", config.get("providers") or {})
        self.assertEqual(
            key_slots.provider_key_limit("subq", clean_env(), config),
            {"limit": 1, "source": "default"},
        )
        self.assertEqual(
            key_slots.provider_key_limit("nvidia", clean_env(), config),
            {"limit": 5, "source": "config:providers.nvidia.limit"},
        )

    def test_env_override_beats_config(self) -> None:
        config = key_slots.load_key_config(ROOT / "fah.config.yml")
        env = clean_env(HARNESS_KEY_LIMIT_SUBQ="2")
        self.assertEqual(
            key_slots.provider_key_limit("subq", env, config),
            {"limit": 2, "source": "env:HARNESS_KEY_LIMIT_SUBQ"},
        )

    def test_slots_are_sum_of_live_key_limits(self) -> None:
        env = clean_env(
            SUBQ_API_KEY=VALUE_1,
            SUBQ_API_KEY_2=VALUE_2,
            SUBQ_API_KEY_4=VALUE_4,
            HARNESS_KEY_LIMIT_SUBQ="5",
        )
        # 3 живых ключа × лимит 5 = 15 слотов (не константа 4/5/50).
        self.assertEqual(key_slots.provider_slot_count("subq", env, config={}), 15)

    def test_two_keys_reserve_doubles_slots(self) -> None:
        one = clean_env(SUBQ_API_KEY=VALUE_1, HARNESS_KEY_LIMIT_SUBQ="5")
        two = clean_env(
            SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2,
            HARNESS_KEY_LIMIT_SUBQ="5",
        )
        self.assertEqual(key_slots.provider_slot_count("subq", one, config={}), 5)
        self.assertEqual(key_slots.provider_slot_count("subq", two, config={}), 10)

    def test_nvidia_one_task_per_key_is_declarative(self) -> None:
        env = clean_env(
            NVIDIA_API_KEY_1="n1", NVIDIA_API_KEY_2="n2",
            HARNESS_KEY_LIMIT_NVIDIA="1",
        )
        self.assertEqual(key_slots.provider_slot_count("nvidia", env, config={}), 2)

    def test_no_keys_keep_fixed_corridor(self) -> None:
        self.assertEqual(
            key_slots.provider_slot_count("subq", clean_env(), config={}), 1
        )

    def test_invalid_env_override_fails_closed_without_echo(self) -> None:
        for raw in ("0", "-1", "five", "5;leak", "٥"):
            with self.subTest(raw=raw):
                env = clean_env(HARNESS_KEY_LIMIT_SUBQ=raw)
                with self.assertRaises(key_slots.KeySlotError) as cm:
                    key_slots.provider_key_limit("subq", env, config={})
                self.assertNotIn(raw, str(cm.exception))

    def test_invalid_config_limit_fails_closed_without_echo(self) -> None:
        config = {"providers": {"subq": {"limit": "five-secret"}}}
        with self.assertRaises(key_slots.KeySlotError) as cm:
            key_slots.provider_key_limit("subq", clean_env(), config)
        self.assertNotIn("five-secret", str(cm.exception))

    def test_discovery_and_slot_count_agree_on_holey_numbering(self) -> None:
        # Дырявая нумерация: _2/_4 без _1 и без base. Discovery, slot_count
        # и resolve_key_for_slot обязаны описывать одно и то же множество:
        # слоты канонические (блоки живых индексов), а не плотный 1..N.
        env = clean_env(SUBQ_API_KEY_2=VALUE_2, SUBQ_API_KEY_4=VALUE_4)
        discovered = key_slots.discover_provider_keys("subq", env)
        self.assertEqual(discovered, {2: "SUBQ_API_KEY_2", 4: "SUBQ_API_KEY_4"})
        for limit_env, limit in (({}, 1), ({"HARNESS_KEY_LIMIT_SUBQ": "5"}, 5)):
            with self.subTest(limit=limit):
                probe = clean_env(SUBQ_API_KEY_2=VALUE_2, SUBQ_API_KEY_4=VALUE_4,
                                  **limit_env)
                slots = key_slots.provider_slot_count("subq", probe, config={})
                self.assertEqual(slots, len(discovered) * limit)
                canonical = key_slots.canonical_slot_numbers("subq", probe, config={})
                self.assertEqual(len(canonical), slots)
                names = [
                    key_slots.resolve_key_for_slot("subq", slot, probe, config={})["name"]
                    for slot in canonical
                ]
                # Каждый живой ключ получает ровно limit слотов, без потерь.
                for name in discovered.values():
                    self.assertEqual(names.count(name), limit)
                with self.assertRaises(key_slots.KeySlotError):
                    key_slots.resolve_key_for_slot(
                        "subq", max(canonical) + 1, probe, config={}
                    )

    def test_slot_count_wraps_holey_discovery_for_nvidia(self) -> None:
        # base = ключ 1, _2 и _4 живые: slot_count не теряет base и _4.
        env = clean_env(NVIDIA_API_KEY="base", NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_4="k4")
        discovered = key_slots.discover_provider_keys("nvidia", env)
        self.assertEqual(len(discovered), 3)
        self.assertEqual(key_slots.slot_count(env, config={}), len(discovered))
        self.assertEqual(
            {key_slots.resolve_key_for_slot("nvidia", slot, env, config={})["name"]
             for slot in range(1, len(discovered) + 1)},
            set(discovered.values()),
        )


class SlotMappingTest(unittest.TestCase):
    def test_slot_k_maps_to_canonical_key_blocks(self) -> None:
        env = clean_env(
            SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2,
            HARNESS_KEY_LIMIT_SUBQ="5",
        )
        names = [key_slots.resolve_key_for_slot("subq", slot, env, config={})["name"]
                 for slot in range(1, 11)]
        # Блоки по лимиту: 1..5 → Q4, 6..10 → Q5 (канонический индекс).
        self.assertEqual(
            names,
            ["SUBQ_API_KEY"] * 5 + ["SUBQ_API_KEY_2"] * 5,
        )

    def test_slot_beyond_limit_fails_closed(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2)
        with self.assertRaises(key_slots.KeySlotError) as cm:
            key_slots.resolve_key_for_slot("subq", 3, env, config={})
        message = str(cm.exception)
        self.assertIn("fail-closed", message)
        self.assertNotIn(VALUE_1, message)
        self.assertNotIn(VALUE_2, message)

    def test_slot_zero_fails_closed(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1)
        with self.assertRaises(key_slots.KeySlotError):
            key_slots.resolve_key_for_slot("subq", 0, env, config={})

    def test_no_keys_fails_closed(self) -> None:
        with self.assertRaises(key_slots.KeySlotError) as cm:
            key_slots.resolve_key_for_slot("subq", 1, clean_env(), config={})
        self.assertIn("no substitution", str(cm.exception))

    def test_never_substitutes_a_missing_key(self) -> None:
        # Живы только base (индекс 1) и _4 (индекс 4): слот 2 принадлежит
        # каноническому _2 и обязан упасть, а не «дорисовать» живой _4.
        env = clean_env(SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_4=VALUE_4)
        self.assertEqual(
            key_slots.resolve_key_for_slot("subq", 1, env, config={})["name"],
            "SUBQ_API_KEY",
        )
        with self.assertRaises(key_slots.KeySlotError) as cm:
            key_slots.resolve_key_for_slot("subq", 2, env, config={})
        self.assertIn("no substitution", str(cm.exception))
        self.assertNotIn(VALUE_1, str(cm.exception))
        self.assertNotIn(VALUE_4, str(cm.exception))

    def test_q6_slots_are_eleven_to_fifteen(self) -> None:
        # Q6 = SUBQ_API_KEY_3, канонический индекс 3: слоты 11..15 при лимите 5.
        env = clean_env(SUBQ_API_KEY_3=VALUE_2, HARNESS_KEY_LIMIT_SUBQ="5")
        for slot in range(11, 16):
            self.assertEqual(
                key_slots.resolve_key_for_slot("subq", slot, env, config={})["name"],
                "SUBQ_API_KEY_3",
            )
        for slot in (1, 5, 6, 10):
            with self.assertRaises(key_slots.KeySlotError):
                key_slots.resolve_key_for_slot("subq", slot, env, config={})

    def test_slot_at_allowlist_boundary(self) -> None:
        # Слот 80 -- последний слот индекса 16 при лимите 5: (80-1)//5+1 = 16.
        # Слот 81 считает индекс 17 -- за allowlist, fail-closed без значения.
        env = clean_env(SUBQ_API_KEY_16=VALUE_2, HARNESS_KEY_LIMIT_SUBQ="5")
        self.assertEqual(
            key_slots.resolve_key_for_slot("subq", 80, env, config={})["name"],
            "SUBQ_API_KEY_16",
        )
        with self.assertRaises(key_slots.KeySlotError) as cm:
            key_slots.resolve_key_for_slot("subq", 81, env, config={})
        self.assertIn("allowlist", str(cm.exception))
        self.assertNotIn(VALUE_2, str(cm.exception))

    def test_report_contains_no_values(self) -> None:
        env = clean_env(
            SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2,
            HARNESS_KEY_LIMIT_SUBQ="5",
        )
        report = key_slots.resolve_key_for_slot("subq", 7, env, config={})
        blob = repr(report)
        for value in (VALUE_1, VALUE_2):
            self.assertNotIn(value, blob)


class ApplyProviderSlotTest(unittest.TestCase):
    def test_selected_key_is_pinned_into_base_env(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2)
        info = key_slots.apply_provider_key_slot("subq", 2, env, config={})
        self.assertEqual(info["name"], "SUBQ_API_KEY_2")
        self.assertEqual(info["slot"], 2)
        self.assertEqual(env["SUBQ_API_KEY"], VALUE_2)
        self.assertTrue(info["configured"])

    def test_forced_slot_is_respected(self) -> None:
        env = clean_env(
            SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2,
            HARNESS_KEY_SLOT="1",
        )
        info = key_slots.apply_provider_key_slot("subq", 2, env, config={})
        self.assertEqual(info["name"], "SUBQ_API_KEY")
        self.assertEqual(env["SUBQ_API_KEY"], VALUE_1)

    def test_q6_only_uses_canonical_slots_without_ci_slot(self) -> None:
        # Без HARNESS_KEY_SLOT плотный issue % slots дал бы слот 1..5 и упал
        # бы на пустом Q4; кандидаты обязаны быть каноническими 11..15.
        env = clean_env(SUBQ_API_KEY_3=VALUE_2, HARNESS_KEY_LIMIT_SUBQ="5")
        self.assertEqual(
            key_slots.canonical_slot_numbers("subq", env, config={}),
            [11, 12, 13, 14, 15],
        )
        info = key_slots.apply_provider_key_slot("subq", 7, env, config={})
        self.assertEqual(info["name"], "SUBQ_API_KEY_3")
        self.assertEqual(info["slot"], 12)
        # slots -- ёмкость (1 ключ × 5), а не максимум канонического номера:
        # «slot 12 of 5» -- штатная наблюдаемость дырявой нумерации.
        self.assertEqual(info["slots"], 5)
        self.assertEqual(env["SUBQ_API_KEY"], VALUE_2)
        self.assertTrue(info["configured"])

    def test_forced_slot_beyond_limit_fails_closed(self) -> None:
        env = clean_env(
            SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2,
            HARNESS_KEY_SLOT="3",
        )
        with self.assertRaises(key_slots.KeySlotError):
            key_slots.apply_provider_key_slot("subq", 1, env, config={})

    def test_empty_numbered_key_is_not_a_slot(self) -> None:
        # _2 пуст: это не слот. Forced slot 2 за ёмкостью (1 живой ключ × 1)
        # fail-closed, а не wrap на живой _4.
        env = clean_env(
            SUBQ_API_KEY_2="", SUBQ_API_KEY_4=VALUE_4, HARNESS_KEY_SLOT="2",
        )
        with self.assertRaises(key_slots.KeySlotError):
            key_slots.apply_provider_key_slot("subq", 1, env, config={})
        self.assertNotIn("SUBQ_API_KEY", env)

    def test_negative_issue_fails_closed_before_key_choice(self) -> None:
        env = clean_env(SUBQ_API_KEY_2=VALUE_2)
        with self.assertRaises(ValueError) as cm:
            key_slots.apply_provider_key_slot("subq", -1, env, config={})
        self.assertIn("issue must be >= 0", str(cm.exception))
        # Подстановки не было: base-ключ не выставлен.
        self.assertNotIn("SUBQ_API_KEY", env)

    def test_no_keys_fails_closed(self) -> None:
        with self.assertRaises(key_slots.KeySlotError):
            key_slots.apply_provider_key_slot("subq", 1, clean_env())


class LegacyAgentSlotTest(unittest.TestCase):
    def test_numbering_gap_keeps_live_key_in_rotation(self) -> None:
        # Прежде обрыв на дыре терял _4: issue 3 уходил на _1.
        for issue, expected in ((1, "k1"), (2, "k2"), (3, "k4")):
            with self.subTest(issue=issue):
                env = clean_env(
                    NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2", NVIDIA_API_KEY_4="k4"
                )
                key_slots.apply_key_slot(issue, env)
                self.assertEqual(env["NVIDIA_API_KEY"], expected)

    def test_forced_slot_beyond_numbered_keys_fails_closed(self) -> None:
        env = clean_env(
            NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2", HARNESS_KEY_SLOT="11"
        )
        with self.assertRaises(key_slots.KeySlotError):
            key_slots.apply_key_slot(1, env)

    def test_single_key_forced_slot_keeps_legacy_contract(self) -> None:
        # Один base-ключ: слот CI больше 1 не «подменяет» ключ чужим,
        # потому что другого ключа нет — прежнее поведение сохранено.
        env = clean_env(NVIDIA_API_KEY="ci-selected", HARNESS_KEY_SLOT="3",
                        HARNESS_KEY_SLOTS="3")
        info = key_slots.apply_key_slot(4, env)
        self.assertEqual(info["slot"], 3)
        self.assertEqual(info["slots"], 3)
        self.assertEqual(env["NVIDIA_API_KEY"], "ci-selected")

    def test_base_key_is_kept_when_numbering_starts_at_two(self) -> None:
        # NVIDIA_API_KEY + NVIDIA_API_KEY_2 без _1: discovery видит 2 слота,
        # apply_key_slot не должен молча терять base-ключ.
        env = clean_env(NVIDIA_API_KEY="base-value", NVIDIA_API_KEY_2="k2")
        self.assertEqual(
            key_slots.discover_provider_keys("nvidia", env),
            {1: "NVIDIA_API_KEY", 2: "NVIDIA_API_KEY_2"},
        )
        self.assertEqual(key_slots.provider_slot_count("nvidia", env, config={}), 2)
        info = key_slots.apply_key_slot(1, env)
        self.assertEqual(info["slot"], 1)
        self.assertEqual(info["slots"], 10)
        self.assertEqual(env["NVIDIA_API_KEY"], "base-value")

    def test_forced_slot_two_is_valid_when_numbering_starts_at_two(self) -> None:
        env = clean_env(
            NVIDIA_API_KEY="base-value", NVIDIA_API_KEY_2="k2",
            HARNESS_KEY_SLOT="2",
        )
        info = key_slots.apply_key_slot(1, env)
        self.assertEqual(info["slot"], 2)
        self.assertEqual(env["NVIDIA_API_KEY"], "k2")

    def test_forced_slot_respects_per_key_limit(self) -> None:
        # 1 ключ × HARNESS_KEY_LIMIT_NVIDIA=2 = 2 слота: slot 2 валиден.
        env = clean_env(
            NVIDIA_API_KEY_1="k1",
            HARNESS_KEY_LIMIT_NVIDIA="2",
            HARNESS_KEY_SLOT="2",
        )
        info = key_slots.apply_key_slot(1, env)
        self.assertEqual(info["slot"], 2)
        self.assertEqual(env["NVIDIA_API_KEY"], "k1")

    def test_forced_slot_beyond_key_times_limit_fails_closed(self) -> None:
        env = clean_env(
            NVIDIA_API_KEY_1="k1",
            HARNESS_KEY_LIMIT_NVIDIA="2",
            HARNESS_KEY_SLOT="3",
        )
        with self.assertRaises(key_slots.KeySlotError):
            key_slots.apply_key_slot(1, env)

    def test_empty_numbered_key_is_not_replaced_by_next(self) -> None:
        # _2 пуст: ёмкость = 1 живой ключ × лимит 5. Forced slot 6 fail-closed,
        # без подмены пустого слота живым _1.
        env = clean_env(
            NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="", HARNESS_KEY_SLOT="6"
        )
        with self.assertRaises(key_slots.KeySlotError):
            key_slots.apply_key_slot(1, env)
        self.assertNotIn("NVIDIA_API_KEY", env)

    def test_apply_reports_same_capacity_as_slot_count(self) -> None:
        env = clean_env(NVIDIA_API_KEY_1="k1", HARNESS_KEY_LIMIT_NVIDIA="2")
        info = key_slots.apply_key_slot(1, env)
        self.assertEqual(info["slots"], key_slots.slot_count(env, config={}))
        self.assertEqual(info["slots"], 2)

    def test_local_slot_uses_slot_count_capacity(self) -> None:
        # 2 ключа × лимит 2 = 4 слота: issue 3 → слот 3 (не 1), ключ по кругу.
        env = clean_env(
            NVIDIA_API_KEY_1="k1", NVIDIA_API_KEY_2="k2",
            HARNESS_KEY_LIMIT_NVIDIA="2",
        )
        info = key_slots.apply_key_slot(3, env)
        self.assertEqual(info["slot"], 3)
        self.assertEqual(info["slots"], 4)
        self.assertEqual(env["NVIDIA_API_KEY"], "k1")


class SubqQueueTest(unittest.TestCase):
    def test_queue_lists_subq_keys_in_order(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2, SUBQ_API_KEY_4=VALUE_4)
        self.assertEqual(
            key_slots.queue_key_names("subq", env),
            ["SUBQ_API_KEY", "SUBQ_API_KEY_2", "SUBQ_API_KEY_4"],
        )

    def test_empty_queue_fails_closed(self) -> None:
        with self.assertRaises(key_slots.QueueSelectionError) as cm:
            key_slots.select_queue_key_name("subq", 0, clean_env())
        self.assertIn("SubQ", str(cm.exception))

    def test_alias_selected_from_config(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2,
                        SUBQ_API_KEY_4=VALUE_4)
        self.assertEqual(
            key_slots.select_queue_key_name("subq", 0, env, alias="SUBQ_API_KEY_4"),
            "SUBQ_API_KEY_4",
        )

    def test_garbage_alias_rejected_without_echo(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1, GARBAGE_ALIAS="garbage-value")
        for alias in ("SUBQ_API_KEY_1", "SUBQ_API_KEY_17", "GARBAGE_ALIAS"):
            with self.subTest(alias=alias):
                with self.assertRaises(key_slots.QueueSelectionError) as cm:
                    key_slots.select_queue_key_name("subq", 0, env, alias=alias)
                self.assertNotIn("garbage-value", str(cm.exception))

    def test_noncanonical_alias_index_rejected_like_discovery(self) -> None:
        # _02/_01 discovery игнорирует (ASCII-цифры без ведущих нулей);
        # alias не должен приниматься через int() вопреки discovery.
        env = clean_env(
            NVIDIA_API_KEY_2="nvidia-even-value", SUBQ_API_KEY_2=VALUE_2
        )
        for queue, alias in (
            ("service", "NVIDIA_API_KEY_02"),
            ("issue", "NVIDIA_API_KEY_01"),
            ("subq", "SUBQ_API_KEY_02"),
        ):
            with self.subTest(alias=alias):
                with self.assertRaises(key_slots.QueueSelectionError) as cm:
                    key_slots.select_queue_key_name(queue, 0, env, alias=alias)
                self.assertNotIn("nvidia-even-value", str(cm.exception))
                self.assertNotIn(VALUE_2, str(cm.exception))

    def test_degradation_to_nvidia_is_explicit_and_logged(self) -> None:
        env = clean_env(NVIDIA_API_KEY_1="nvidia-odd-value")
        messages: list[str] = []
        result = key_slots.select_queue_key_with_degradation(1, env, log=messages.append)
        self.assertTrue(result["degraded"])
        self.assertEqual(result["queue"], "issue")
        self.assertEqual(result["name"], "NVIDIA_API_KEY_1")
        self.assertEqual(len(messages), 1)
        self.assertIn("degradation", messages[0])
        self.assertIn("subq -> issue", messages[0])
        self.assertNotIn("nvidia-odd-value", messages[0])

    def test_no_degradation_log_when_subq_key_live(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1, NVIDIA_API_KEY_1="nvidia-odd-value")
        messages: list[str] = []
        result = key_slots.select_queue_key_with_degradation(0, env, log=messages.append)
        self.assertFalse(result["degraded"])
        self.assertEqual(result["queue"], "subq")
        self.assertEqual(messages, [])

    def test_no_silent_fallback_when_both_queues_empty(self) -> None:
        with self.assertRaises(key_slots.QueueSelectionError):
            key_slots.select_queue_key_with_degradation(0, clean_env(), log=lambda _: None)


class SubqPriorityTest(unittest.TestCase):
    """Q6-режим: порядок SubQ-очередей декларативный, подмены индексов нет."""

    VALUE_3 = "subq-secret-value-three"
    CONFIG = {
        "providers": {
            "subq": {
                "secret": "SUBQ_API_KEY",
                "queue": "subq",
                "limit": 5,
                "priority": {"issue": [3], "service": [1, 2]},
            }
        }
    }
    ENV = clean_env(
        SUBQ_API_KEY=VALUE_1,
        SUBQ_API_KEY_2=VALUE_2,
        SUBQ_API_KEY_3=VALUE_3,
    )

    def test_issue_queue_prefers_q6(self) -> None:
        self.assertEqual(
            key_slots.queue_key_names(
                "subq", self.ENV, purpose="issue", config=self.CONFIG
            ),
            ["SUBQ_API_KEY_3", "SUBQ_API_KEY", "SUBQ_API_KEY_2"],
        )
        self.assertEqual(
            key_slots.select_queue_key_name(
                "subq", 0, self.ENV, purpose="issue", config=self.CONFIG
            ),
            "SUBQ_API_KEY_3",
        )

    def test_service_queue_prefers_q4_q5(self) -> None:
        names = [
            key_slots.select_queue_key_name(
                "subq", disc, self.ENV, purpose="service", config=self.CONFIG
            )
            for disc in range(6)
        ]
        # Ротация внутри Q4/Q5: Q6 не берётся, пока живы предпочтительные.
        self.assertEqual(names, ["SUBQ_API_KEY", "SUBQ_API_KEY_2"] * 3)
        self.assertNotIn("SUBQ_API_KEY_3", names)

    def test_service_uses_q6_only_without_q4_q5(self) -> None:
        env = clean_env(SUBQ_API_KEY_3=self.VALUE_3)
        for disc in range(3):
            with self.subTest(disc=disc):
                self.assertEqual(
                    key_slots.select_queue_key_name(
                        "subq", disc, env, purpose="service", config=self.CONFIG
                    ),
                    "SUBQ_API_KEY_3",
                )

    def test_issue_stays_on_q6_for_discriminator_beyond_len(self) -> None:
        # Q6 закреплён за issue-потоком: disc больше длины очереди не
        # «прокручивает» его на Q4/Q5 (модульная ротация по всем именам дала
        # бы Q4 на disc=1 и Q4 снова на disc=4).
        for disc in range(7):
            with self.subTest(disc=disc):
                self.assertEqual(
                    key_slots.select_queue_key_name(
                        "subq", disc, self.ENV, purpose="issue", config=self.CONFIG
                    ),
                    "SUBQ_API_KEY_3",
                )

    def test_issue_falls_back_to_rotation_without_q6(self) -> None:
        env = clean_env(SUBQ_API_KEY=VALUE_1, SUBQ_API_KEY_2=VALUE_2)
        names = [
            key_slots.select_queue_key_name(
                "subq", disc, env, purpose="issue", config=self.CONFIG
            )
            for disc in range(4)
        ]
        self.assertEqual(names, ["SUBQ_API_KEY", "SUBQ_API_KEY_2"] * 2)

    def test_service_degradation_uses_q4_first(self) -> None:
        result = key_slots.select_queue_key_with_degradation(
            0, self.ENV, config=self.CONFIG, log=lambda _: None
        )
        self.assertEqual(result["name"], "SUBQ_API_KEY")
        self.assertFalse(result["degraded"])

    def test_priority_is_config_not_code(self) -> None:
        config = {"providers": {"subq": {"limit": 5, "priority": {"issue": [2]}}}}
        self.assertEqual(
            key_slots.select_queue_key_name(
                "subq", 0, self.ENV, purpose="issue", config=config
            ),
            "SUBQ_API_KEY_2",
        )

    def test_garbage_priority_fails_closed_without_echo(self) -> None:
        config = {"providers": {"subq": {"limit": 5, "priority": {"issue": [3, "x"]}}}}
        with self.assertRaises(key_slots.KeySlotError) as cm:
            key_slots.queue_key_names(
                "subq", self.ENV, purpose="issue", config=config
            )
        for value in (VALUE_1, VALUE_2, self.VALUE_3):
            self.assertNotIn(value, str(cm.exception))

    def test_no_priority_keeps_canonical_order(self) -> None:
        self.assertEqual(
            key_slots.queue_key_names("subq", self.ENV, config={}),
            ["SUBQ_API_KEY", "SUBQ_API_KEY_2", "SUBQ_API_KEY_3"],
        )

    def test_shorthand_priority_applies_to_issue_only(self) -> None:
        # priority без mapping (scalar или список) -- shorthand issue-потока:
        # service его не получает и остаётся на каноническом порядке.
        for shorthand, expected in (([2], [2]), (3, [3])):
            config = {"providers": {"subq": {"limit": 5, "priority": shorthand}}}
            with self.subTest(shorthand=shorthand):
                self.assertEqual(
                    key_slots.subq_key_priority("issue", config), expected
                )
                self.assertEqual(key_slots.subq_key_priority("service", config), [])

    def test_cli_purpose_orders_the_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "fah.config.yml"
            cfg.write_text(
                "providers:\n"
                "  subq:\n"
                "    limit: 5\n"
                "    priority:\n"
                "      issue: [3]\n"
                "      service: [1, 2]\n",
                encoding="utf-8",
            )
            for purpose, expected in (("issue", "SUBQ_API_KEY_3"), ("service", "SUBQ_API_KEY")):
                with self.subTest(purpose=purpose):
                    stdout = io.StringIO()
                    with mock.patch.dict(os.environ, self.ENV, clear=True), \
                            contextlib.redirect_stdout(stdout), \
                            contextlib.redirect_stderr(io.StringIO()):
                        code = key_slots.select_queue_cli(
                            [
                                "select-queue",
                                "--queue", "subq",
                                "--discriminator", "0",
                                "--purpose", purpose,
                                "--config", str(cfg),
                            ]
                        )
                    self.assertEqual(code, 0)
                    self.assertIn(f"name={expected}", stdout.getvalue())
                    for value in (VALUE_1, VALUE_2, self.VALUE_3):
                        self.assertNotIn(value, stdout.getvalue())

    def test_cli_purpose_beats_config_alias(self) -> None:
        # Реальный конфиг с ``secret``: alias-ветка вернула бы SUBQ_API_KEY до
        # учёта priority. При --purpose alias не передаётся, порядок -- из
        # providers.subq.priority; без --purpose прежнее alias-поведение.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "fah.config.yml"
            cfg.write_text(
                "providers:\n"
                "  subq:\n"
                "    secret: SUBQ_API_KEY\n"
                "    queue: subq\n"
                "    limit: 5\n"
                "    priority:\n"
                "      issue: [3]\n"
                "      service: [1, 2]\n",
                encoding="utf-8",
            )

            def run(*extra: str) -> str:
                stdout = io.StringIO()
                with mock.patch.dict(os.environ, self.ENV, clear=True), \
                        contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(io.StringIO()):
                    code = key_slots.select_queue_cli(
                        [
                            "select-queue",
                            "--queue", "subq",
                            "--discriminator", "0",
                            "--config", str(cfg),
                            *extra,
                        ]
                    )
                self.assertEqual(code, 0)
                return stdout.getvalue()

            self.assertIn("name=SUBQ_API_KEY\n", run())
            self.assertIn("name=SUBQ_API_KEY_3\n", run("--purpose", "issue"))
            self.assertIn("name=SUBQ_API_KEY\n", run("--purpose", "service"))

    def test_cli_purpose_keeps_nvidia_alias(self) -> None:
        # --purpose управляет только SubQ-порядком: на Q2 (service) не
        # декларативный NVIDIA alias сохраняется (disc 0 иначе ротировал бы
        # на _2 вместо alias _4).
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "fah.config.yml"
            cfg.write_text(
                "providers:\n"
                "  nvidia:\n"
                "    secret: NVIDIA_API_KEY_4\n"
                "    queue: service\n",
                encoding="utf-8",
            )
            env = clean_env(NVIDIA_API_KEY_2=VALUE_2, NVIDIA_API_KEY_4=VALUE_4)
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), \
                    contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(io.StringIO()):
                code = key_slots.select_queue_cli(
                    [
                        "select-queue",
                        "--queue", "service",
                        "--purpose", "service",
                        "--discriminator", "0",
                        "--config", str(cfg),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("name=NVIDIA_API_KEY_4\n", stdout.getvalue())


class RepoConfigTest(unittest.TestCase):
    def test_config_declares_subq_name_queue_and_limit(self) -> None:
        cfg = key_slots.load_key_config(ROOT / "fah.config.yml")
        # Владелец 31.12: providers.subq удалён из shipped-конфига целиком.
        self.assertNotIn("subq", cfg["providers"])
        self.assertEqual(cfg["providers"]["nvidia"]["limit"], 5)

    def test_config_providers_are_names_queues_limits(self) -> None:
        doc = yaml.safe_load((ROOT / "fah.config.yml").read_text(encoding="utf-8"))
        for provider, entry in doc["providers"].items():
            with self.subTest(provider=provider):
                self.assertLessEqual(
                    set(entry), {"secret", "queue", "limit", "priority"}
                )
                self.assertRegex(str(entry["secret"]), r"^[A-Z][A-Z0-9_]*$")
                self.assertIn(entry["queue"], {"issue", "service", "subq"})
                self.assertIsInstance(entry["limit"], int)
                self.assertGreaterEqual(entry["limit"], 1)

    def test_config_declares_subq_queue_priority(self) -> None:
        cfg = key_slots.load_key_config(ROOT / "fah.config.yml")
        # Приоритет subq жил в providers.subq: блок удалён владельцем 31.12,
        # priority machinery остаётся generic (синтетические конфиги выше).
        self.assertNotIn("subq", cfg["providers"])
        # Значений ключей в конфиге нет: только индексы/имена/лимиты.
        raw = (ROOT / "fah.config.yml").read_text(encoding="utf-8").lower()
        for marker in ("subq-secret", "sk-", "value="):
            self.assertNotIn(marker, raw)

    def test_config_has_no_secret_values(self) -> None:
        raw = (ROOT / "fah.config.yml").read_text(encoding="utf-8").lower()
        for marker in ("nvapi", "sk-", "subq-secret", "value="):
            self.assertNotIn(marker, raw)

    def test_subq_queue_mismatch_fails_closed(self) -> None:
        config = {"providers": {"subq": {"secret": "SUBQ_API_KEY", "queue": "service"}}}
        with self.assertRaises(key_slots.QueueSelectionError):
            key_slots.resolve_queue_alias(config, "subq")
        self.assertEqual(
            key_slots.resolve_queue_alias(
                {"providers": {"subq": {"secret": "SUBQ_API_KEY"}}}, "subq"
            ),
            "SUBQ_API_KEY",
        )


class SelectSlotCliTest(unittest.TestCase):
    def _run(self, *argv: str, env: dict[str, str],
             github_output: Path | None = None) -> tuple[int, str, str]:
        patch = dict(env)
        if github_output is not None:
            patch["GITHUB_OUTPUT"] = str(github_output)
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, patch, clear=True), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = key_slots.select_queue_cli(["select-slot", *argv])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_writes_names_and_counters_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "github-output.txt"
            code, out, err = self._run(
                "--provider", "subq", "--slot", "6",
                "--config", str(Path(tmp) / "absent-fah.config.yml"),
                env={
                    "SUBQ_API_KEY": VALUE_1,
                    "SUBQ_API_KEY_2": VALUE_2,
                    "HARNESS_KEY_LIMIT_SUBQ": "5",
                },
                github_output=output,
            )
            self.assertEqual(code, 0)
            self.assertEqual(out, "")
            written = output.read_text(encoding="utf-8")
            self.assertEqual(
                written,
                "name=SUBQ_API_KEY_2\n"
                "slot=6\n"
                "slots=10\n"
                "limit_per_key=5\n"
                "limit_source=env:HARNESS_KEY_LIMIT_SUBQ\n",
            )
            for value in (VALUE_1, VALUE_2):
                self.assertNotIn(value, written)
                self.assertNotIn(value, err)

    def test_config_limit_is_used_by_cli(self) -> None:
        # Shipped-конфиг subq больше не объявляет: CLI-путь с config-лимитом
        # проверяем на временном конфиге с явной декларацией subq.
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "fah.config.yml"
            cfg_path.write_text(
                "providers:\n"
                "  subq:\n"
                "    secret: SUBQ_API_KEY\n"
                "    queue: subq\n"
                "    limit: 5\n",
                encoding="utf-8",
            )
            code, out, err = self._run(
                "--provider", "subq", "--slot", "6",
                "--config", str(cfg_path),
                env={"SUBQ_API_KEY": VALUE_1, "SUBQ_API_KEY_2": VALUE_2},
            )
        self.assertEqual(code, 0)
        self.assertIn("slots=10\n", out)
        self.assertIn("limit_per_key=5\n", out)
        self.assertIn("limit_source=config:providers.subq.limit\n", out)
        self.assertNotIn(VALUE_1, out + err)
        self.assertNotIn(VALUE_2, out + err)

    def test_out_of_limit_fails_closed_without_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "github-output.txt"
            code, out, err = self._run(
                "--provider", "subq", "--slot", "11",
                "--config", str(Path(tmp) / "absent-fah.config.yml"),
                env={"SUBQ_API_KEY": VALUE_1, "SUBQ_API_KEY_2": VALUE_2,
                     "HARNESS_KEY_LIMIT_SUBQ": "5"},
                github_output=output,
            )
            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertFalse(output.exists())
            self.assertIn("fail-closed", err)
            self.assertNotIn(VALUE_1, err)
            self.assertNotIn(VALUE_2, err)


class RunAgentDeclarativeParallelTest(unittest.TestCase):
    def test_no_hardcoded_parallel_default(self) -> None:
        source = (ROOT / "scripts" / "run_agent.sh").read_text(encoding="utf-8")
        self.assertNotIn("HARNESS_SUBAGENT_MAX_PARALLEL:-4", source)
        self.assertIn(
            'MONITOR_PARALLEL_ARGS+=(--max-parallel "${HARNESS_SUBAGENT_MAX_PARALLEL}")',
            source,
        )


if __name__ == "__main__":
    unittest.main()
