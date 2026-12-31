"""P5.1/T117: несколько API-ключей (NVIDIA, SubQ) — распределение по слотам.

Один ключ = один раннер. Прогон получает ровно один ключ на весь прогон;
ключ выбирается детерминированно по номеру issue (``issue % N``), поэтому
разные issue уходят на разные ключи, а повторный запуск той же issue —
на тот же ключ.

Источники ключей:

1. Нумерованные секреты ``NVIDIA_API_KEY_1..16`` / ``SUBQ_API_KEY_2..16``:
   обнаружение идёт по allowlist без обрыва на дыре (живой ключ после
   пропуска не теряется).
2. Одиночные ``NVIDIA_API_KEY`` / ``SUBQ_API_KEY`` = ключ 1 (обратная
   совместимость: один ключ = один слот).

CI (work/agent) кладёт в окружение ``HARNESS_KEY_SLOT`` (и ``HARNESS_KEY_SLOTS``) —
слот, вычисленный тем же правилом (``issue % HARNESS_KEY_SLOTS``, 0 → N):
run_chain доверяет ему и не пересчитывает. Без ``HARNESS_KEY_SLOT`` слот
считается локально из доступных ключей.

Смешение ключей внутри прогона недопустимо: выбор делается один раз в
начале (``apply_key_slot`` из ``run_chain``), дальше весь прогон (preflight,
контейнеры маршрутов, сабагенты, монитор) видит только ``NVIDIA_API_KEY``.

Очереди ключей (DYNAMIC_KEY_QUEUES, 2026-12-17):

- Q1 ``issue`` — ``NVIDIA_API_KEY`` (base/legacy) + нечётные
  ``NVIDIA_API_KEY_1/3/5…``: выполнение issue (agent, target-задачи);
- Q2 ``service`` — только чётные ``NVIDIA_API_KEY_2/4/6…``: test-user,
  meta-review, shell/lessons/assembler. Никакого fallback на Q1.
- Q4/Q5/Q6 ``subq`` — ``SUBQ_API_KEY`` (ключ 1 = Q4) + ``SUBQ_API_KEY_2..16``
  (allowlist, ASCII-цифры; ``_2`` = Q5, ``_3`` = Q6): прямые SubQ-потоки.
  Деградация на NVIDIA — только явная, с записью причины в лог
  (``select_queue_key_with_degradation``).

Нумерация ключей НЕ обрывается на дыре: живые ключи после пропуска
сохраняются (``discover_provider_keys``). Лимит задач на ключ не
хардкодится: источник истины — ``providers.<provider>.limit`` в
``fah.config.yml``, env-override ``HARNESS_KEY_LIMIT_<PROVIDER>``
(NVIDIA 1, SubQ 5 задаёт деплой, не код); слоты = сумма лимитов живых
ключей (``provider_slot_count``). Номер слота → ключ:

- NVIDIA: слот k → k-е имя по кругу упорядоченного списка живых ключей;
- SubQ: слот k принадлежит КАНОНИЧЕСКОМУ индексу ``(k-1)//limit + 1``
  (Q4 = 1..limit, Q5 = limit+1..2*limit, Q6 = 2*limit+1..3*limit);
  ordinal-подмены нет.

Слота/ключа нет → fail-closed (``KeySlotError``): отсутствующий ключ
НИКОГДА не подменяется чужим.

``queue_key_names`` / ``select_queue_key_name`` реализуют динамическое
обнаружение: Python перечисляет имена с непустыми значениями — без
hardcode количества ключей. Источников значений два (T110, 2026-12-18):

- env-режим (основной): workflow передаёт секреты allowlist'ом как
  отдельные env-переменные (``NVIDIA_API_KEY`` + чётные
  ``NVIDIA_API_KEY_2…_16``); при отсутствии ``ALL_SECRETS_JSON`` CLI читает
  ``os.environ`` напрямую. Отсутствующие секреты приходят пустыми
  строками и игнорируются.
- JSON-режим (fallback/совместимость): workflow передаёт
  ``${{ toJSON(secrets) }}`` в env ``ALL_SECRETS_JSON``.

В outputs/логи попадает только ИМЯ ключа и размер очереди, никогда —
значения или JSON.

Декларативный ``fah.config.yml`` (обязателен в fah-репо с ключами):
``providers.<name>.secret`` / ``providers.subq.secret`` — явные alias'ы
(только имена, никаких значений), ``providers.<name>.queue`` — очередь
провайдера. Допускаются две именованные записи NVIDIA для одного repo
(``nvidia-issue`` с ``queue: issue`` и ``nvidia-service`` с
``queue: service``) и прежняя single-entry форма ``providers.nvidia``.
Selector выбирает provider-entry по запрошенной очереди: несколько match
для одной очереди — fail-closed как неоднозначность, нет match — чистая
динамика. Alias приоритетен, если доступен (есть в секретах с непустым
значением); иначе — динамический выбор из доступных ключей очереди:
добавление ``NVIDIA_API_KEY_4``/``SUBQ_API_KEY_2`` расширяет ротацию без
правок vars/кода. Очередь из конфига сверяется с запрошенной —
несовпадение legacy single-entry fail-closed (очереди нельзя подмешивать).
Alias проверяется до любого чтения значения: имя строго из allowlist
(``^NVIDIA_API_KEY(_[0-9]+)?$`` или ``^SUBQ_API_KEY(_[0-9]+)?$``) и
обязано принадлежать запрошенной очереди (Q1: base и нечётные, Q2: только
чётные, Q4/Q5: SubQ) — иначе fail-closed, имя не попадает ни в
``$GITHUB_OUTPUT``, ни в ``secrets[...]``.
CLI (env-режим, workflow-allowlist)::

    NVIDIA_API_KEY_2=… NVIDIA_API_KEY_4=… \\
        python scripts/key_slots.py \\
        select-queue --queue service --discriminator "$ISSUE" \\
        --config fah.config.yml

или JSON-режим (fallback): ``ALL_SECRETS_JSON=…`` с тем же вызовом.

Строка ``name=<KEY>`` дописывается в ``$GITHUB_OUTPUT`` (или печатается
в stdout, если ``GITHUB_OUTPUT`` не задан). Пустая очередь → fail-closed
с явной причиной, код выхода 1, очередь-назначение не подмешивается.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Mapping

KEY_PREFIX = "NVIDIA_API_KEY_"
SINGLE_KEY = "NVIDIA_API_KEY"
SUBQ_SINGLE_KEY = "SUBQ_API_KEY"
SUBQ_KEY_PREFIX = "SUBQ_API_KEY_"
SLOT_ENV = "HARNESS_KEY_SLOT"
SLOTS_ENV = "HARNESS_KEY_SLOTS"
DEFAULT_SLOTS = 1
DEFAULT_CONFIG_PATH = "fah.config.yml"

# Allowlist нумерации ключей (канон MULTI_KEY_SUPPORT): индексы 1..16.
MAX_KEY_INDEX = 16

# Лимит задач на ОДИН ключ не хардкодится по провайдеру: источник истины —
# ``providers.<provider>.limit`` в fah.config.yml, override —
# ``HARNESS_KEY_LIMIT_<PROVIDER>``. Не объявлен → нейтральный единичный
# лимит ключа. Провайдерные числа (NVIDIA 1, SubQ 5) живут в конфиге
# деплоя, не в коде.
LIMIT_ENV_PREFIX = "HARNESS_KEY_LIMIT_"
DEFAULT_KEY_LIMIT = 1
CONFIG_PROVIDERS = "providers"

# Провайдеры: base-имя ключа 1 и префикс нумерации. У SubQ ключ 1 = base,
# нумерованные идут с _2 (SUBQ_API_KEY_1 не существует по канону).
PROVIDER_NVIDIA = "nvidia"
PROVIDER_SUBQ = "subq"
_PROVIDER_KEYS: dict[str, dict] = {
    PROVIDER_NVIDIA: {"single": SINGLE_KEY, "prefix": KEY_PREFIX, "min_index": 1},
    PROVIDER_SUBQ: {"single": SUBQ_SINGLE_KEY, "prefix": SUBQ_KEY_PREFIX, "min_index": 2},
}

QUEUE_ISSUE = "issue"
QUEUE_SERVICE = "service"
QUEUE_SUBQ = "subq"
_QUEUES = (QUEUE_ISSUE, QUEUE_SERVICE, QUEUE_SUBQ)
_ALIAS_RE = re.compile(r"^NVIDIA_API_KEY(?:_([0-9]+))?$")
_SUBQ_ALIAS_RE = re.compile(r"^SUBQ_API_KEY(?:_([0-9]+))?$")
# Индекс ключа/лимита: строго ASCII-цифры, без ведущих нулей.
_ASCII_INDEX_RE = re.compile(r"^[1-9][0-9]*$")


class KeySlotError(RuntimeError):
    """Слот не имеет своего ключа или ёмкость объявлена неверно.

    Fail-closed: отсутствующий ключ НИКОГДА не подменяется чужим.
    Сообщения содержат только имена/счётчики/номера, никогда значения.
    """


def _live(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _provider_spec(provider: str) -> dict:
    spec = _PROVIDER_KEYS.get((provider or "").strip().lower())
    if spec is None:
        raise ValueError(
            f"unknown key provider {provider!r}: expected one of {sorted(_PROVIDER_KEYS)}"
        )
    return spec


def _numbered_names(provider: str, env: Mapping[str, str]) -> dict[int, str]:
    """Нумерованные ключи провайдера по allowlist, без обрыва на дыре.

    Имена строго ``<PREFIX><N>``: N — ASCII-цифры без ведущих нулей, в
    allowlist провайдера (SubQ: 2..16, NVIDIA: 1..16). Дыра в нумерации не
    теряет живые ключи после неё; мусорные имена игнорируются.
    """
    spec = _provider_spec(provider)
    prefix = spec["prefix"]
    found: dict[int, str] = {}
    for raw_name, raw_value in env.items():
        name = raw_name or ""
        if not name.startswith(prefix) or not _live(raw_value):
            continue
        suffix = name[len(prefix):]
        if not _ASCII_INDEX_RE.match(suffix):
            continue
        index = int(suffix)
        if index < spec["min_index"] or index > MAX_KEY_INDEX:
            continue
        found[index] = name
    return found


def discover_provider_keys(
    provider: str, env: Mapping[str, str] | None = None
) -> dict[int, str]:
    """Живые ключи провайдера {номер: ИМЯ}; base-имя = ключ 1, если _1 нет.

    Возвращаются только имена: значения никогда не покидают окружение.
    """
    env = os.environ if env is None else env
    spec = _provider_spec(provider)
    found = _numbered_names(provider, env)
    single = spec["single"]
    if 1 not in found and _live(env.get(single)):
        found[1] = single
    return found


def limit_env_name(provider: str) -> str:
    """Имя env-override лимита задач на ключ провайдера."""
    _provider_spec(provider)
    return f"{LIMIT_ENV_PREFIX}{provider.upper()}"


class _KeyConfig(dict):
    """Загруженный конфиг с именами provider-entry, реально бывших в YAML.

    ``providers.nvidia`` может быть синтезированной compatibility-записью
    при двух именованных ``nvidia-issue``/``nvidia-service``; выбор очереди
    видит только реальные записи (``raw_provider_names``).
    """

    raw_provider_names: frozenset[str] = frozenset()


def _raw_provider_items(config: Mapping) -> dict[str, dict]:
    """Реальные (не синтезированные) provider-entry конфига."""
    providers = config.get(CONFIG_PROVIDERS)
    if not isinstance(providers, Mapping):
        return {}
    raw = getattr(config, "raw_provider_names", None)
    if raw is None:
        raw = providers.keys()
    return {
        str(name): dict(entry)
        for name, entry in providers.items()
        if name in raw and isinstance(entry, Mapping)
    }


def _provider_config_entry(config: Mapping, provider: str) -> dict:
    """Декларативная запись провайдера из fah.config.yml (или {})."""
    providers = config.get(CONFIG_PROVIDERS)
    if isinstance(providers, Mapping):
        entry = providers.get(provider)
        if isinstance(entry, Mapping):
            return dict(entry)
        if provider == PROVIDER_NVIDIA:
            # Ручной config с именованными записями без synth-фасада.
            for name in ("nvidia-service", "nvidia-issue"):
                named = providers.get(name)
                if isinstance(named, Mapping):
                    return dict(named)
    if provider == PROVIDER_NVIDIA and (config.get("alias") or config.get("queue")):
        # Legacy flat-форма {"alias": ..., "queue": ...} (старые вызовы).
        return {
            "secret": str(config.get("alias") or ""),
            "queue": str(config.get("queue") or ""),
            "limit": config.get("limit"),
        }
    return {}


def provider_key_limit(
    provider: str,
    env: Mapping[str, str] | None = None,
    config: Mapping | None = None,
) -> dict:
    """Лимит задач на ОДИН ключ: env-override → fah.config.yml → единица.

    Источник истины — ``providers.<provider>.limit`` в ``fah.config.yml``;
    ``HARNESS_KEY_LIMIT_<PROVIDER>`` переопределяет его (деплой/тесты).
    Объявленное значение обязано быть положительным ASCII-целым, иначе
    fail-closed; само значение в ошибку не попадает.
    """
    _provider_spec(provider)
    env = os.environ if env is None else env
    override_name = limit_env_name(provider)
    raw = _live(env.get(override_name))
    if raw:
        if not _ASCII_INDEX_RE.match(raw):
            raise KeySlotError(
                f"{override_name} must be a positive ASCII integer; "
                "refusing to guess key limit"
            )
        return {"limit": int(raw), "source": f"env:{override_name}"}
    cfg = load_key_config(DEFAULT_CONFIG_PATH) if config is None else config
    declared = _provider_config_entry(cfg, provider).get("limit")
    text = "" if declared is None else str(declared).strip()
    if not text:
        return {"limit": DEFAULT_KEY_LIMIT, "source": "default"}
    if not _ASCII_INDEX_RE.match(text):
        raise KeySlotError(
            f"{DEFAULT_CONFIG_PATH}: providers.{provider}.limit must be a "
            "positive ASCII integer; refusing to guess key limit"
        )
    return {
        "limit": int(text),
        "source": f"config:providers.{provider}.limit",
    }


def _subq_index(name: str) -> int | None:
    """Канонический индекс SubQ-имени: ``SUBQ_API_KEY`` → 1, ``_N`` → N (2..16)."""
    if name == SUBQ_SINGLE_KEY:
        return 1
    match = _SUBQ_ALIAS_RE.match(name or "")
    if not match or match.group(1) is None:
        return None
    if not _ASCII_INDEX_RE.match(match.group(1)):
        return None
    index = int(match.group(1))
    return index if 2 <= index <= MAX_KEY_INDEX else None


def subq_key_priority(
    purpose: str = "issue", config: Mapping | None = None
) -> list[int]:
    """Приоритет SubQ-ключей для назначения: канонические индексы по порядку.

    Источник -- ``providers.subq.priority.<purpose>`` в ``fah.config.yml``
    (int или список int). Имена ключей (Q4/Q5/Q6) не хардкодятся: значение --
    канонический индекс, а не env-имя. Нет значения → [] (канонический
    порядок). Объявленный мусор → :class:`KeySlotError` (fail-closed, без
    подстановки чужого ключа); значения ключей в ошибку не попадают.
    """
    cfg = load_key_config(DEFAULT_CONFIG_PATH) if config is None else config
    entry = _provider_config_entry(cfg, PROVIDER_SUBQ)
    priority = entry.get("priority")
    if isinstance(priority, Mapping):
        raw = priority.get(purpose)
    elif purpose == "issue":
        # Shorthand: ``priority: 3`` / ``priority: [3]`` -- issue-приоритет.
        raw = priority
    else:
        raw = None
    if raw is None:
        return []
    values = raw if isinstance(raw, list) else [raw]
    parsed: list[int] = []
    for value in values:
        index: int | None
        if isinstance(value, bool):
            index = None
        else:
            try:
                index = int(str(value).strip())
            except (TypeError, ValueError):
                index = None
        if index is None or not 1 <= index <= MAX_KEY_INDEX:
            raise KeySlotError(
                f"providers.subq.priority.{purpose} must contain canonical "
                f"key indices 1..{MAX_KEY_INDEX}; refusing to guess the key order"
            )
        if index not in parsed:
            parsed.append(index)
    return parsed


def order_subq_key_names(
    names: list[str], purpose: str, config: Mapping | None = None
) -> list[str]:
    """Порядок SubQ-имён: приоритетные индексы первыми, затем канонический остаток.

    Меняется только ПОРЯДОК выбора: имя отсутствующего ключа не подменяется
    именем другого индекса (см. :func:`resolve_key_for_slot`).
    """
    if not names:
        return []
    by_index: dict[int, str] = {}
    for name in names:
        index = _subq_index(name)
        if index is not None:
            by_index[index] = name
    ordered: list[str] = []
    for index in subq_key_priority(purpose, config):
        name = by_index.get(index)
        if name is not None and name not in ordered:
            ordered.append(name)
    ordered.extend(name for name in names if name not in ordered)
    return ordered


def preferred_queue_candidates(
    kind: str,
    candidates: list[str],
    purpose: str | None,
    config: Mapping | None = None,
) -> list[str]:
    """Пул ротации для purpose: приоритетные живые ключи, иначе все кандидаты.

    ``priority`` -- предпочтение, а не просто сортировка: при ``issue: [3]``
    и живом Q6 весь issue-поток идёт на Q6 (одной очереди достаточно), Q4/Q5
    становятся fallback'ом только когда Q6 не сконфигурирован. При
    ``service: [1, 2]`` ротация идёт внутри Q4/Q5, Q6 -- только если Q4/Q5
    нет. Пустой/неприменимый приоритет → прежняя ротация по всем кандидатам.
    """
    if kind != QUEUE_SUBQ or purpose is None:
        return candidates
    priority = subq_key_priority(purpose, config)
    if not priority:
        return candidates
    by_index = {_subq_index(name): name for name in candidates}
    preferred = [by_index[index] for index in priority if index in by_index]
    return preferred or candidates


def provider_slot_count(
    provider: str,
    env: Mapping[str, str] | None = None,
    config: Mapping | None = None,
) -> int:
    """Слоты = сумма лимитов живых ключей; без ключей — прежний коридор."""
    env = os.environ if env is None else env
    keys = discover_provider_keys(provider, env)
    if not keys:
        return DEFAULT_SLOTS
    return len(keys) * provider_key_limit(provider, env, config)["limit"]


def resolve_key_for_slot(
    provider: str,
    slot: int,
    env: Mapping[str, str] | None = None,
    config: Mapping | None = None,
) -> dict:
    """Слот k → ключ k по КАНОНИЧЕСКОМУ индексу; нет ключа → fail-closed.

    SubQ: слот принадлежит индексу ``(k - 1) // limit + 1``
    (``SUBQ_API_KEY``=1/Q4, ``_2``=2/Q5, ``_3``=3/Q6, ...). Отсутствующий
    ключ индекса НЕ подменяется другим живым ключом: ordinal-подмена
    запрещена каноном. NVIDIA: прежний контракт -- слот указывает на живое
    имя по порядку (разреженные индексы не дают несуществующий секрет).

    ``slots`` в отчёте -- ЁМКОСТЬ (``живые ключи × limit``), а не максимум
    канонического номера: при дырявой нумерации канонический слот может быть
    больше ёмкости и это штатно наблюдаемо (например, жив только Q6:
    ``slot 12 of 5``). Потребитель обязан брать номера из
    :func:`canonical_slot_numbers`, а не ``range(1, slots + 1)``.

    Отчёт содержит только ИМЯ ключа и счётчики, никогда значение.
    """
    env = os.environ if env is None else env
    _provider_spec(provider)
    try:
        slot = int(slot)
    except (TypeError, ValueError):
        raise KeySlotError("slot must be an integer") from None
    keys = discover_provider_keys(provider, env)
    limit = provider_key_limit(provider, env, config)
    total = len(keys) * limit["limit"] if keys else 0
    if not keys:
        raise KeySlotError(
            f"no live {provider} key: slot {slot} has no key; "
            "fail-closed, no substitution"
        )
    if slot < 1:
        raise KeySlotError(
            f"slot {slot} is outside {provider} slots (1..); "
            "fail-closed, no substitution"
        )
    if provider == PROVIDER_SUBQ:
        index = (slot - 1) // limit["limit"] + 1
        if index > MAX_KEY_INDEX:
            raise KeySlotError(
                f"slot {slot} is outside {provider} allowlist 1..{MAX_KEY_INDEX}; "
                "fail-closed, no substitution"
            )
        if index not in keys:
            expected = (
                SUBQ_SINGLE_KEY if index == 1 else f"{SUBQ_KEY_PREFIX}{index}"
            )
            raise KeySlotError(
                f"slot {slot} belongs to {expected} which is not configured "
                f"({len(keys)} live {provider} key(s), limit {limit['limit']}); "
                "fail-closed, no substitution"
            )
        name = keys[index]
    else:
        if slot > total:
            raise KeySlotError(
                f"slot {slot} is outside {provider} slots 1..{total} "
                f"({len(keys)} key(s) x limit {limit['limit']}); "
                "fail-closed, no substitution"
            )
        ordered = [keys[index] for index in sorted(keys)]
        name = ordered[(slot - 1) % len(ordered)]
    return {
        "provider": provider,
        "slot": slot,
        "slots": total,
        "keys": len(keys),
        "limit_per_key": limit["limit"],
        "limit_source": limit["source"],
        "name": name,
    }


def canonical_slot_numbers(
    provider: str,
    env: Mapping[str, str] | None = None,
    config: Mapping | None = None,
) -> list[int]:
    """Живые КАНОНИЧЕСКИЕ номера слотов по возрастанию (для выбора без CI).

    SubQ: блоки по лимиту для каждого живого индекса -- при живом только Q6
    это 11..15, а не плотные 1..5 (плотный диапазон указывал бы на чужие
    индексы и падал бы fail-closed). NVIDIA: прежний контракт -- плотный
    ``1..keys*limit`` (слот -- позиция в упорядоченном списке имён).
    Пустой список -- живых ключей нет.
    """
    env = os.environ if env is None else env
    keys = discover_provider_keys(provider, env)
    if not keys:
        return []
    limit = provider_key_limit(provider, env, config)["limit"]
    if provider == PROVIDER_SUBQ:
        slots: list[int] = []
        for index in sorted(keys):
            start = (index - 1) * limit + 1
            slots.extend(range(start, start + limit))
        return slots
    return list(range(1, len(keys) * limit + 1))


def apply_provider_key_slot(
    provider: str,
    issue: int,
    env: Mapping[str, str] | None = None,
    config: Mapping | None = None,
) -> dict:
    """Выбрать слот/ключ провайдера и положить его в base-переменную.

    ``HARNESS_KEY_SLOT`` приоритетен, иначе слот берётся из живых
    канонических номеров (:func:`canonical_slot_numbers`): при живом только
    Q6 выпадают 11..15, а не плотные 1..5. Плотный ``issue % slots``
    остаётся только для случая без живых ключей (как раньше).
    Слот без ключа → :class:`KeySlotError` (никакой подмены чужим ключом).
    """
    target = os.environ if env is None else env  # type: ignore[assignment]
    spec = _provider_spec(provider)
    total = provider_slot_count(provider, target, config)
    forced = _live(target.get(SLOT_ENV))
    if _ASCII_INDEX_RE.match(forced):
        slot = int(forced)
    else:
        issue = int(issue)
        if issue < 0:
            raise ValueError("issue must be >= 0")
        candidates = canonical_slot_numbers(provider, target, config)
        if candidates:
            slot = candidates[(issue - 1) % len(candidates)]
        else:
            slot = slot_for_issue(issue, total)
    info = resolve_key_for_slot(provider, slot, target, config)
    value = _live(target.get(info["name"]))
    target[spec["single"]] = value
    info["configured"] = bool(value)
    return info


def _numbered_keys(env: Mapping[str, str]) -> dict[int, str]:
    """Legacy NVIDIA-нумерация для ``available_keys`` (обрыв на дыре).

    Сохранено ради существующего контракта ``available_keys``; новый код
    использует ``discover_provider_keys``.
    """
    keys: dict[int, str] = {}
    index = 1
    while True:
        value = (env.get(f"{KEY_PREFIX}{index}") or "").strip()
        if not value:
            break
        keys[index] = value
        index += 1
    return keys


def available_keys(env: Mapping[str, str] | None = None) -> dict[int, str]:
    """Пронумерованные ключи, иначе одиночный; {} если ключей нет."""
    env = os.environ if env is None else env
    numbered = _numbered_keys(env)
    if numbered:
        return numbered
    single = (env.get(SINGLE_KEY) or "").strip()
    return {1: single} if single else {}


def slot_count(
    env: Mapping[str, str] | None = None, config: Mapping | None = None
) -> int:
    """Число слотов = сумма лимитов живых ключей; минимум 1."""
    return max(DEFAULT_SLOTS, provider_slot_count(PROVIDER_NVIDIA, env, config))


def slot_for_issue(issue: int, slots: int) -> int:
    """Слот 1..N для issue: issue % N, где 0 → N. Детерминированно."""
    issue = int(issue)
    slots = int(slots)
    if slots < 1:
        raise ValueError("slots must be >= 1")
    if issue < 0:
        raise ValueError("issue must be >= 0")
    return issue % slots or slots


def apply_key_slot(issue: int | None, env: Mapping[str, str] | None = None) -> dict:
    """Выбрать ключ для issue (или no-issue прогона) в ``NVIDIA_API_KEY``.

    Нумерация читается без обрыва на дыре: живые ключи после пропуска не
    теряются. Слот: ``HARNESS_KEY_SLOT`` из окружения (CI), иначе
    ``issue % N``, где N — та же ёмкость, что у :func:`slot_count`
    (живые ключи × лимит на ключ). ``issue=None`` (issue-less прогон по
    ветке PR) не имеет дискриминатора: берётся ``HARNESS_KEY_SLOT``, а без
    него — слот 1. Если CI передал слот, у которого нет своего
    нумерованного ключа, — fail-closed (:class:`KeySlotError`), без
    подмены чужим ключом. Мутирует переданный env (по умолчанию
    ``os.environ``): дальше весь прогон видит только выбранный ключ.
    Возвращает описание выбора без значения ключа.
    """
    target = os.environ if env is None else env  # type: ignore[assignment]
    numbered = _numbered_names(PROVIDER_NVIDIA, target)
    # base-ключ = ключ 1, даже если нумерация начинается с _2: тот же
    # discovery, что у slot_count/resolve_key_for_slot (base не теряется).
    keys = discover_provider_keys(PROVIDER_NVIDIA, target)
    ordered = [keys[index] for index in sorted(keys)]
    total = len(ordered)
    # Та же ёмкость, что у slot_count(): ключи × лимит (или коридор 1).
    capacity = provider_slot_count(PROVIDER_NVIDIA, target)
    forced = _live(target.get(SLOT_ENV))
    if _ASCII_INDEX_RE.match(forced):
        slot = int(forced)
        if numbered:
            # Граница слота = ключи × лимит на ключ (как resolve_key_for_slot),
            # а не только число ключей: 1 ключ с лимитом 2 даёт слоты 1..2.
            resolve_key_for_slot(PROVIDER_NVIDIA, slot, target)
    elif issue is None:
        # Issue-less прогон: дискриминатора нет, слот задаёт CI (или 1).
        slot = 1
    else:
        slot = slot_for_issue(issue, capacity)
    if total:
        name = ordered[(slot - 1) % total]
        target[SINGLE_KEY] = _live(target.get(name))
        key = target[SINGLE_KEY]
    else:
        name = ""
        key = None
    slots_report = _live(target.get(SLOTS_ENV))
    if not numbered and slots_report.isdigit() and int(slots_report) >= 1:
        reported = int(slots_report)
    else:
        reported = capacity
    return {
        "slot": slot,
        "slots": reported,
        "configured": bool(key),
        "source": "numbered" if numbered else ("single" if key else "none"),
        "name": name,
    }


class QueueSelectionError(RuntimeError):
    """Очередь ключей пуста или выбор невозможен.

    Fail-closed: сообщения не содержат значений ключей — только имена,
    тип очереди и причину. Fallback между очередями запрещён каноном.
    """


def _queue_kind(queue: str) -> str:
    kind = (queue or "").strip().lower()
    if kind not in _QUEUES:
        raise ValueError(
            f"unknown queue {queue!r}: expected one of "
            f"'{QUEUE_ISSUE}' (Q1), '{QUEUE_SERVICE}' (Q2), '{QUEUE_SUBQ}' (Q4/Q5)"
        )
    return kind


def _queue_label(queue: str) -> str:
    if queue == QUEUE_ISSUE:
        return f"Q1 ({QUEUE_ISSUE})"
    if queue == QUEUE_SERVICE:
        return f"Q2 ({QUEUE_SERVICE})"
    return f"Q4/Q5 ({QUEUE_SUBQ})"


def _key_name_queue(name: str) -> str | None:
    """Очередь канонического имени ключа; ``None`` — имя не по канону.

    Проверяется только ИМЯ (никаких значений): ``NVIDIA_API_KEY`` (base) и
    нечётные ``_1/3/5…`` (allowlist 1..16) — Q1 ``issue``; чётные ``_2/4/6…``
    — Q2 ``service``; ``SUBQ_API_KEY`` и ``SUBQ_API_KEY_2..16`` — Q4/Q5
    ``subq``. ``SUBQ_API_KEY_1`` и индексы вне allowlist не существуют.
    """
    match = _ALIAS_RE.match(name)
    if match:
        if match.group(1) is None:
            return QUEUE_ISSUE
        # Та же строгая проверка индекса, что в discovery: ASCII-цифры без
        # ведущих нулей (_02 не канон, int() его бы принял).
        if not _ASCII_INDEX_RE.match(match.group(1)):
            return None
        index = int(match.group(1))
        if not 1 <= index <= MAX_KEY_INDEX:
            return None
        return QUEUE_SERVICE if index % 2 == 0 else QUEUE_ISSUE
    subq = _SUBQ_ALIAS_RE.match(name)
    if subq:
        if subq.group(1) is None:
            return QUEUE_SUBQ
        if not _ASCII_INDEX_RE.match(subq.group(1)):
            return None
        index = int(subq.group(1))
        if 2 <= index <= MAX_KEY_INDEX:
            return QUEUE_SUBQ
    return None


def _validate_queue_alias(alias: str, queue: str) -> None:
    """Fail-closed: alias обязан быть каноническим именем ключа этой очереди.

    Строго имя из allowlist (``NVIDIA_API_KEY[_N]`` / ``SUBQ_API_KEY[_N]``)
    и членство в очереди (Q1: base и нечётные, Q2: только чётные, Q4/Q5:
    SubQ). Значение секрета не читается: невалидное имя не должно попасть
    ни в ``$GITHUB_OUTPUT``, ни в ``secrets[...]``.
    """
    alias_queue = _key_name_queue(alias)
    if alias_queue is None:
        raise QueueSelectionError(
            "configured alias is not an allowlisted API key secret name "
            "(expected NVIDIA_API_KEY[_N] or SUBQ_API_KEY[_N]); refusing to use it"
        )
    if alias_queue != queue:
        raise QueueSelectionError(
            f"configured alias {alias} belongs to {_queue_label(alias_queue)} but "
            f"{_queue_label(queue)} was requested; refusing to mix key queues"
        )


def _numbered_env_keys(env: Mapping[str, str]) -> dict[int, str]:
    """Все ``NVIDIA_API_KEY_<N>`` с непустым значением → {N: имя}.

    Нумерация не обрывается на первой дыре: динамическое обнаружение
    перечисляет реальные секреты как есть (allowlist 1..16).
    """
    return _numbered_names(PROVIDER_NVIDIA, env)


def queue_key_names(
    queue: str,
    env: Mapping[str, str] | None = None,
    purpose: str | None = None,
    config: Mapping | None = None,
) -> list[str]:
    """Имена ключей очереди с непустыми значениями, по возрастанию номера.

    ``issue`` (Q1): нечётные ``NVIDIA_API_KEY_1/3/5…``; одиночный
    ``NVIDIA_API_KEY`` — только если нечётных нет (обратная совместимость
    agent). ``service`` (Q2): только чётные ``NVIDIA_API_KEY_2/4/6…`` —
    base/нечётные сюда никогда не подмешиваются. ``subq`` (Q4/Q5/Q6):
    ``purpose`` задаёт декларативный порядок предпочтения
    (``providers.subq.priority.<purpose>``); без purpose -- канонический.
    Возвращаются только имена, значения не раскрываются.
    """
    env = os.environ if env is None else env
    kind = _queue_kind(queue)
    if kind == QUEUE_SUBQ:
        subq = discover_provider_keys(PROVIDER_SUBQ, env)
        names = [subq[i] for i in sorted(subq)]
        if purpose is None:
            return names
        return order_subq_key_names(names, purpose, config)
    numbered = _numbered_env_keys(env)
    if kind == QUEUE_SERVICE:
        return [numbered[i] for i in sorted(numbered) if i % 2 == 0]
    odd = [numbered[i] for i in sorted(numbered) if i % 2 == 1]
    if odd:
        return odd
    if (env.get(SINGLE_KEY) or "").strip():
        return [SINGLE_KEY]
    return []


# fah.config.yml читается из checkout/--config: не грузим в память без лимита.
# 1 MiB — как MAX_META_BYTES в gitleaks_scan.py; конфиг ~2.6 KiB.
MAX_CONFIG_BYTES = 1024 * 1024


def _read_config_bytes(path: Path, limit: int = MAX_CONFIG_BYTES) -> bytes:
    """Прочитать обычный файл конфига без симлинка и не больше ``limit`` байт.

    Эталон — gitleaks_scan._read_regular_bytes: O_NOFOLLOW + S_ISREG по fstat
    (симлинк/каталог/FIFO → OSError), st_size > limit или рост после fstat →
    OSError(errno.EFBIG). Вызывающий переводит OSError в QueueSelectionError.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"not a regular file: {path.name}")
        if st.st_size > limit:
            raise OSError(
                errno.EFBIG, f"file is {st.st_size} bytes; limit is {limit}"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, limit + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise OSError(errno.EFBIG, f"file exceeds {limit} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def load_key_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Прочитать ``fah.config.yml`` → декларативные имена/очереди/лимиты.

    Структура: ``{"providers": {<name>: {"secret", "queue", "limit",
    "priority"}}}`` (плюс legacy flat ``alias``/``queue`` для NVIDIA).
    ``priority`` -- порядок ключей очереди по назначению (issue/service),
    каноническими индексами, не именами. В файле только ИМЕНА, очереди,
    лимиты и индексы, никаких значений. Нет файла → ``{}`` (работает чисто
    динамическое обнаружение). Битый YAML/структура — fail-closed:
    содержимое файла в ошибку не попадает.
    """
    config_path = Path(path)
    if not config_path.exists():
        return {}
    try:
        import yaml  # PyYAML — опциональная зависимость рантайма
    except ImportError:
        raise QueueSelectionError(
            f"cannot read {DEFAULT_CONFIG_PATH}: PyYAML is required to parse it; "
            "refusing to guess the key alias"
        ) from None
    try:
        raw = _read_config_bytes(config_path)
    except OSError as exc:
        raise QueueSelectionError(
            f"{DEFAULT_CONFIG_PATH} cannot be read: {exc}"
        ) from None
    try:
        data = yaml.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError):
        raise QueueSelectionError(f"{DEFAULT_CONFIG_PATH} is not valid YAML") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise QueueSelectionError(f"{DEFAULT_CONFIG_PATH} must be a YAML mapping")
    providers = data.get("providers")
    if not isinstance(providers, dict):
        return {}
    declared: dict[str, dict] = {}
    raw_names: set[str] = set()
    for name in providers:
        if not (
            name in _PROVIDER_KEYS
            or name == PROVIDER_NVIDIA
            or name.startswith(f"{PROVIDER_NVIDIA}-")
        ):
            continue
        entry = providers.get(name)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            raise QueueSelectionError(
                f"{DEFAULT_CONFIG_PATH}: providers.{name} must be a mapping"
            )
        declared[name] = {
            "secret": str(entry.get("secret") or "").strip(),
            "queue": str(entry.get("queue") or "").strip().lower(),
            "limit": entry.get("limit"),
            # Порядок очередей по назначению (индексы, не имена ключей).
            "priority": entry.get("priority"),
        }
        raw_names.add(name)
    if not declared:
        return {}
    if PROVIDER_NVIDIA not in declared:
        # Compatibility-фасад для старых вызовов, читающих
        # providers.nvidia/limit (реальные записи — nvidia-issue/-service).
        compat_name = next(
            (name for name in ("nvidia-service", "nvidia-issue") if name in declared),
            sorted(declared)[0] if sorted(declared) else "",
        )
        if compat_name:
            declared[PROVIDER_NVIDIA] = dict(declared[compat_name])
    result = _KeyConfig({"providers": declared})
    result.raw_provider_names = frozenset(raw_names)
    nvidia = declared.get(PROVIDER_NVIDIA)
    if nvidia is not None:
        # Legacy flat-форма: прежние вызовы читают "alias"/"queue".
        result["alias"] = nvidia["secret"]
        result["queue"] = nvidia["queue"]
    return result


def resolve_queue_alias(config: Mapping, queue: str) -> str:
    """Alias провайдера, выбранного по запрошенной очереди.

    Именованные записи (``nvidia-issue``/``nvidia-service`` и др.) и
    single-entry ``providers.nvidia`` выбираются по объявленной ``queue``:
    несколько match для одной очереди — fail-closed (неоднозначность); нет
    match — пустой alias (чистая динамика). Старое несовпадение очереди у
    единственной legacy-записи остаётся fail-closed: подмена очереди через
    конфиг запрещена (строгое разделение Q1/Q2/Q4/Q5).
    """
    kind = _queue_kind(queue)
    providers = config.get(CONFIG_PROVIDERS)
    if isinstance(providers, Mapping) and _raw_provider_items(config):
        items = _raw_provider_items(config)
        matches: list[tuple[str, dict]] = []
        legacy_mismatch: tuple[str, str] | None = None
        for name, entry in items.items():
            declared = str(entry.get("queue") or "").strip().lower()
            if declared == kind:
                matches.append((name, entry))
            elif not declared:
                # Прежняя legacy-запись без queue (nvidia/subq) совместима.
                if name == PROVIDER_NVIDIA and kind in (QUEUE_ISSUE, QUEUE_SERVICE):
                    matches.append((name, entry))
                elif name == PROVIDER_SUBQ and kind == QUEUE_SUBQ:
                    matches.append((name, entry))
            elif name == PROVIDER_NVIDIA and kind in (QUEUE_ISSUE, QUEUE_SERVICE):
                legacy_mismatch = (name, declared)
            elif name == PROVIDER_SUBQ and kind == QUEUE_SUBQ:
                legacy_mismatch = (name, declared)
        if len(matches) > 1:
            names = ", ".join(sorted(name for name, _ in matches))
            raise QueueSelectionError(
                f"{DEFAULT_CONFIG_PATH} has ambiguous provider entries for "
                f"queue {kind!r}: {names}; refusing to guess the key queue"
            )
        if len(matches) == 1:
            return str(matches[0][1].get("secret") or "").strip()
        if legacy_mismatch is not None:
            _, declared = legacy_mismatch
            raise QueueSelectionError(
                f"{DEFAULT_CONFIG_PATH} declares queue {declared!r} but {kind!r} "
                "was requested; refusing to mix key queues"
            )
        return ""
    # Legacy flat-форма {"alias": ..., "queue": ...} без providers.
    if not (config.get("alias") or config.get("queue")):
        return ""
    declared = str(config.get("queue") or "").strip().lower()
    alias = str(config.get("alias") or "").strip()
    if declared and declared != kind:
        raise QueueSelectionError(
            f"{DEFAULT_CONFIG_PATH} declares queue {declared!r} but {kind!r} "
            "was requested; refusing to mix key queues"
        )
    return alias


def _queue_discriminator_int(discriminator: int | str) -> int:
    """Дискриминатор select-queue → неотрицательное int, fail-closed.

    Принимаются ровно две формы (T107 follow-up, BLOCKER B1):

    - int-подобная: ``int`` или строка из ASCII-цифр (issue-путь, прежняя
      семантика ``issue % len(pool)``);
    - hex-строка (task-путь: SHA из ``inputs.base_sha``): стабильный хэш
      строки → int. Формула: ``int(sha256(hex_lower.encode("ascii"))
      .hexdigest()[:16], 16)`` — старшие 64 бита SHA-256 от hex-текста в
      нижнем регистре (без префикса ``0x``), диапазон ``0..2**64-1``.
      Формула детерминирована и задокументирована в docstring
      :func:`select_queue_key_name`.

    Всё остальное (пустая строка, минус, мусор, ``0x``-префикс) —
    :class:`QueueSelectionError` без угадывания; сам дискриминатор в
    сообщение не попадает.
    """
    if isinstance(discriminator, bool):
        raise QueueSelectionError(
            "discriminator must be an integer or a hex string (SHA)"
        )
    if isinstance(discriminator, int):
        if discriminator < 0:
            raise QueueSelectionError("discriminator must be >= 0")
        return discriminator
    text = str(discriminator or "").strip()
    if _ASCII_INDEX_RE.match(text):
        return int(text)
    if text and re.fullmatch(r"[0-9a-fA-F]+", text):
        digest = hashlib.sha256(text.lower().encode("ascii")).hexdigest()
        return int(digest[:16], 16)
    raise QueueSelectionError(
        "discriminator must be an integer or a hex string (SHA)"
    )


def select_queue_key_name(
    queue: str,
    discriminator: int | str,
    env: Mapping[str, str] | None = None,
    alias: str = "",
    purpose: str | None = None,
    config: Mapping | None = None,
) -> str:
    """Стабильно выбрать ИМЯ ключа очереди по дискриминатору.

    Дискриминатор — число или hex-строка:

    - int-подобная строка/число (issue-путь: ``github.event.inputs.issue``):
      прежняя семантика без изменений — ``index = int(discriminator) % len(pool)``,
      0 → первый кандидат;
    - hex-строка (task-путь: 40-символьный SHA в ``inputs.base_sha``,
      SHA-дискриминатор не приводится к int): stable-hash → неотрицательное
      int по формуле ``int(sha256(d.hex().encode("ascii")).hexdigest()[:16], 16)``
      (d — вход в нижнем регистре без ведущего "0x"; берутся старшие 64 бита
      дайджеста, 0 <= index < 2**64), затем тот же ``index % len(pool)``.
      Формула фиксирована кодом: один и тот же SHA всегда попадает на один и
      тот же ключ, изменения размера очереди единственный легальный способ
      переназначения.

    ``alias`` — явное имя секрета из ``fah.config.yml``: имя проверяется на
    канон и принадлежность очереди ДО чтения значения (см.
    :func:`_validate_queue_alias`); если доступен (есть в секретах с непустым
    значением), выбирается ВСЕГДА он; иначе — динамическое обнаружение
    очереди и индекс по дискриминатору (выше). ``pool`` для SubQ с
    ``purpose`` сужен приоритетом (:func:`preferred_queue_candidates`):
    issue при живом Q6 всегда берёт Q6, service ротирует Q4/Q5 и берёт Q6
    только при их отсутствии. Один и тот же дискриминатор всегда попадает на
    один и тот же ключ; добавление нового ключа очереди автоматически
    расширяет ротацию — без правок конфига/vars/кода.

    Fail-closed: пустая очередь → :class:`QueueSelectionError` с явной
    причиной (никакого fallback на другую очередь); не-int/не-hex мусор —
    тоже :class:`QueueSelectionError`, никакого угадывания. Значения ключей
    никогда не попадают в исключения — только имена кандидатов и размер
    очереди.
    """
    env = os.environ if env is None else env
    kind = _queue_kind(queue)
    alias = (alias or "").strip()
    if alias:
        # Сначала валидация ИМЕНИ (без чтения значения): невалидный alias
        # не должен дойти до $GITHUB_OUTPUT и secrets[...].
        _validate_queue_alias(alias, kind)
        if (env.get(alias) or "").strip():
            return alias
    candidates = queue_key_names(kind, env, purpose=purpose, config=config)
    if not candidates:
        if kind == QUEUE_SERVICE:
            raise QueueSelectionError(
                "no Q2 (service) key available: no even-numbered "
                "NVIDIA_API_KEY_<N> secret with a non-empty value; "
                "refusing to fall back to Q1 (NVIDIA_API_KEY / odd-numbered keys)"
            )
        if kind == QUEUE_SUBQ:
            raise QueueSelectionError(
                "no SubQ key available: no SUBQ_API_KEY or SUBQ_API_KEY_2..16 "
                "secret with a non-empty value"
            )
        raise QueueSelectionError(
            "no Q1 (issue) key available: no odd-numbered NVIDIA_API_KEY_<N> "
            "secret and no NVIDIA_API_KEY with a non-empty value"
        )
    try:
        disc = _queue_discriminator_int(discriminator)
    except QueueSelectionError:
        raise
    pool = preferred_queue_candidates(kind, candidates, purpose, config)
    return pool[disc % len(pool)]


def select_queue_key_with_degradation(
    discriminator: int | str,
    env: Mapping[str, str] | None = None,
    primary: str = QUEUE_SUBQ,
    fallback: str = QUEUE_ISSUE,
    reason: str = "",
    log=None,
    purpose: str = "service",
    config: Mapping | None = None,
) -> dict:
    """SubQ (Q4/Q5/Q6) первым; при отказе ВСЕХ SubQ-ключей — явная деградация.

    ``purpose`` (по умолчанию ``service``: meta-review/merge) задаёт порядок
    SubQ-ключей из ``providers.subq.priority.<purpose>``: сервисные контуры
    предпочитают Q4/Q5 и берут Q6 последним. Тихого fallback нет: причина
    деградации всегда пишется в лог (по умолчанию stderr) и возвращается в
    отчёте. Если и fallback-очередь пуста — fail-closed, без подмены.
    Значения ключей не логируются.
    """
    env = os.environ if env is None else env
    if log is None:
        def _log(message: str) -> None:
            print(message, file=sys.stderr)
        log = _log
    try:
        name = select_queue_key_name(
            primary, discriminator, env, purpose=purpose, config=config
        )
        return {"queue": primary, "name": name, "degraded": False, "reason": ""}
    except QueueSelectionError as exc:
        detail = reason or f"all {primary} keys unavailable: {exc}"
        try:
            name = select_queue_key_name(fallback, discriminator, env)
        except QueueSelectionError as fallback_exc:
            raise QueueSelectionError(
                f"{detail}; {fallback} fallback also unavailable: {fallback_exc}"
            ) from None
        log(f"key degradation: {primary} -> {fallback}: {detail}")
        return {
            "queue": fallback,
            "name": name,
            "degraded": True,
            "reason": detail,
        }


def _parse_secrets_json(raw: str) -> dict[str, str]:
    """``toJSON(secrets)`` → {name: value}; значения только str, не логируются."""
    try:
        from json_bounds import loads_bounded
    except ImportError:  # pragma: no cover
        from scripts.json_bounds import loads_bounded
    try:
        data = loads_bounded(raw)
    except (ValueError, RecursionError):
        raise QueueSelectionError("ALL_SECRETS_JSON is not valid JSON") from None
    if not isinstance(data, dict):
        raise QueueSelectionError("ALL_SECRETS_JSON must be a JSON object")
    return {str(name): value for name, value in data.items() if isinstance(value, str)}


def _emit_outputs(lines: list[str]) -> None:
    """GITHUB_OUTPUT или stdout: только имена/счётчики, никогда значения."""
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write("".join(line + "\n" for line in lines))
    else:
        for line in lines:
            print(line)


def select_queue_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select an API key NAME from a key queue/slot (never prints values)."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sel = sub.add_parser("select-queue", help="pick a key name from a queue")
    sel.add_argument(
        "--queue", required=True, help="issue (Q1) | service (Q2) | subq (Q4/Q5/Q6)"
    )
    sel.add_argument("--discriminator", required=True, help="issue number (integer >= 0)")
    sel.add_argument(
        "--purpose",
        choices=("issue", "service"),
        default=None,
        help=(
            "SubQ key pool from providers.subq.priority.<purpose> "
            "(issue: Q6 only while it is live; service: rotate Q4/Q5, "
            "Q6 last). Default: canonical rotation over all keys."
        ),
    )
    sel.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"declarative config path (default: {DEFAULT_CONFIG_PATH})",
    )
    slot = sub.add_parser("select-slot", help="pick a provider key name for a slot")
    slot.add_argument("--provider", required=True, choices=sorted(_PROVIDER_KEYS))
    slot.add_argument("--slot", required=True, help="slot number (integer >= 1)")
    slot.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"declarative config path (default: {DEFAULT_CONFIG_PATH})",
    )
    args = parser.parse_args(argv)
    if args.command == "select-queue":
        try:
            raw_json = os.environ.get("ALL_SECRETS_JSON")
            if raw_json is None or not raw_json.strip():
                # Env-режим (T110): ALL_SECRETS_JSON не задан — workflow
                # передаёт allowlist ключей как отдельные env-переменные;
                # пустые значения (отсутствующие секреты) игнорируются.
                # Fail-closed сохраняется: пустая очередь → QueueSelectionError.
                env = os.environ
            else:
                env = _parse_secrets_json(raw_json)
            config = load_key_config(args.config)
            # resolve_queue_alias валидирует объявленную очередь, но сам alias
            # при --purpose не передаётся для SubQ: alias-ветка выбора вернула
            # бы имя основного секрета до учёта priority и отменила бы
            # приоритет. NVIDIA-очереди (issue/service) purpose не
            # используют -- их декларативный alias сохраняется.
            alias = resolve_queue_alias(config, args.queue)
            if args.purpose is not None and _queue_kind(args.queue) == QUEUE_SUBQ:
                alias = ""
            name = select_queue_key_name(
                args.queue,
                args.discriminator,
                env,
                alias=alias,
                purpose=args.purpose,
                config=config,
            )
            size = len(
                queue_key_names(
                    args.queue, env, purpose=args.purpose, config=config
                )
            )
        except (KeySlotError, QueueSelectionError, ValueError) as exc:
            print(f"select-queue: {exc}", file=sys.stderr)
            return 1
        _emit_outputs([f"name={name}"])
        if alias and name == alias:
            print(f"select-queue: selected {name} (alias from {args.config})", file=sys.stderr)
        else:
            print(f"select-queue: selected {name} (queue size {size})", file=sys.stderr)
        return 0
    if args.command == "select-slot":
        try:
            info = resolve_key_for_slot(
                args.provider,
                args.slot,
                config=load_key_config(args.config),
            )
        except (KeySlotError, QueueSelectionError, ValueError) as exc:
            print(f"select-slot: {exc}", file=sys.stderr)
            return 1
        _emit_outputs([
            f"name={info['name']}",
            f"slot={info['slot']}",
            f"slots={info['slots']}",
            f"limit_per_key={info['limit_per_key']}",
            f"limit_source={info['limit_source']}",
        ])
        print(
            f"select-slot: selected {info['name']} "
            f"(slot {info['slot']} of {info['slots']})",
            file=sys.stderr,
        )
        return 0
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(select_queue_cli())
