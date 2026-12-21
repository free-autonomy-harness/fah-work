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
- Q4/Q5 ``subq`` — ``SUBQ_API_KEY`` (ключ 1) + ``SUBQ_API_KEY_2..16``
  (allowlist, ASCII-цифры): прямые SubQ-потоки. Деградация на NVIDIA —
  только явная, с записью причины в лог (``select_queue_key_with_degradation``).

Нумерация ключей НЕ обрывается на дыре: живые ключи после пропуска
сохраняются (``discover_provider_keys``). Лимит задач на ключ не
хардкодится: источник истины — ``providers.<provider>.limit`` в
``fah.config.yml``, env-override ``HARNESS_KEY_LIMIT_<PROVIDER>``
(NVIDIA 1, SubQ 5 задаёт деплой, не код); слоты = сумма лимитов живых
ключей (``provider_slot_count``). Слот k → ключ k по кругу; слота/ключа
нет → fail-closed (``KeySlotError``): отсутствующий ключ НИКОГДА не
подменяется чужим.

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
``providers.nvidia.secret`` / ``providers.subq.secret`` — явные alias'ы
(только имена, никаких значений), ``providers.<name>.queue`` — очередь
провайдера. Alias приоритетен, если доступен (есть в секретах с непустым
значением); иначе — динамический выбор из доступных ключей очереди:
добавление ``NVIDIA_API_KEY_4``/``SUBQ_API_KEY_2`` расширяет ротацию без
правок vars/кода. Очередь из конфига сверяется с запрошенной —
несовпадение fail-closed (очереди нельзя подмешивать).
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
import json
import os
import re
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


def _provider_config_entry(config: Mapping, provider: str) -> dict:
    """Декларативная запись провайдера из fah.config.yml (или {})."""
    providers = config.get(CONFIG_PROVIDERS)
    if isinstance(providers, Mapping):
        entry = providers.get(provider)
        if isinstance(entry, Mapping):
            return dict(entry)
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
    """Слот k → ключ k по кругу; нет ключа слота → fail-closed.

    Отсутствующий ключ никогда не подменяется чужим: слот вне
    ``1..slots`` или пустой набор ключей → :class:`KeySlotError`.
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
    if slot < 1 or slot > total:
        raise KeySlotError(
            f"slot {slot} is outside {provider} slots 1..{total} "
            f"({len(keys)} key(s) x limit {limit['limit']}); "
            "fail-closed, no substitution"
        )
    ordered = [keys[index] for index in sorted(keys)]
    return {
        "provider": provider,
        "slot": slot,
        "slots": total,
        "keys": len(ordered),
        "limit_per_key": limit["limit"],
        "limit_source": limit["source"],
        "name": ordered[(slot - 1) % len(ordered)],
    }


def apply_provider_key_slot(
    provider: str,
    issue: int,
    env: Mapping[str, str] | None = None,
    config: Mapping | None = None,
) -> dict:
    """Выбрать слот/ключ провайдера и положить его в base-переменную.

    ``HARNESS_KEY_SLOT`` приоритетен, иначе ``issue % slots`` (0 → N).
    Слот без ключа → :class:`KeySlotError` (никакой подмены чужим ключом).
    """
    target = os.environ if env is None else env  # type: ignore[assignment]
    spec = _provider_spec(provider)
    total = provider_slot_count(provider, target, config)
    forced = _live(target.get(SLOT_ENV))
    if _ASCII_INDEX_RE.match(forced):
        slot = int(forced)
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


def queue_key_names(queue: str, env: Mapping[str, str] | None = None) -> list[str]:
    """Имена ключей очереди с непустыми значениями, по возрастанию номера.

    ``issue`` (Q1): нечётные ``NVIDIA_API_KEY_1/3/5…``; одиночный
    ``NVIDIA_API_KEY`` — только если нечётных нет (обратная совместимость
    agent). ``service`` (Q2): только чётные ``NVIDIA_API_KEY_2/4/6…`` —
    base/нечётные сюда никогда не подмешиваются. Возвращаются только имена,
    значения не раскрываются.
    """
    env = os.environ if env is None else env
    kind = _queue_kind(queue)
    if kind == QUEUE_SUBQ:
        subq = discover_provider_keys(PROVIDER_SUBQ, env)
        return [subq[i] for i in sorted(subq)]
    numbered = _numbered_env_keys(env)
    if kind == QUEUE_SERVICE:
        return [numbered[i] for i in sorted(numbered) if i % 2 == 0]
    odd = [numbered[i] for i in sorted(numbered) if i % 2 == 1]
    if odd:
        return odd
    if (env.get(SINGLE_KEY) or "").strip():
        return [SINGLE_KEY]
    return []


def load_key_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    """Прочитать ``fah.config.yml`` → декларативные имена/очереди/лимиты.

    Структура: ``{"providers": {<name>: {"secret", "queue", "limit"}}}``
    (плюс legacy flat ``alias``/``queue`` для NVIDIA). В файле только ИМЕНА,
    очереди и лимиты, никаких значений. Нет файла → ``{}`` (работает чисто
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
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        raise QueueSelectionError(f"{DEFAULT_CONFIG_PATH} is not valid YAML") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise QueueSelectionError(f"{DEFAULT_CONFIG_PATH} must be a YAML mapping")
    providers = data.get("providers")
    if not isinstance(providers, dict):
        return {}
    declared: dict[str, dict] = {}
    for name in _PROVIDER_KEYS:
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
        }
    if not declared:
        return {}
    result: dict = {"providers": declared}
    nvidia = declared.get(PROVIDER_NVIDIA)
    if nvidia is not None:
        # Legacy flat-форма: прежние вызовы читают "alias"/"queue".
        result["alias"] = nvidia["secret"]
        result["queue"] = nvidia["queue"]
    return result


def resolve_queue_alias(config: Mapping, queue: str) -> str:
    """Alias из конфига с проверкой очереди; пусто → только динамика.

    Очередь из ``fah.config.yml`` должна совпадать с запрошенной: подмена
    очереди через конфиг запрещена (строгое разделение Q1/Q2/Q4/Q5).
    """
    kind = _queue_kind(queue)
    provider = PROVIDER_SUBQ if kind == QUEUE_SUBQ else PROVIDER_NVIDIA
    entry = _provider_config_entry(config, provider)
    declared = str(entry.get("queue") or "").strip().lower()
    alias = str(entry.get("secret") or "").strip()
    if declared and declared != kind:
        raise QueueSelectionError(
            f"{DEFAULT_CONFIG_PATH} declares queue {declared!r} but {kind!r} "
            "was requested; refusing to mix key queues"
        )
    return alias


def select_queue_key_name(
    queue: str,
    discriminator: int | str,
    env: Mapping[str, str] | None = None,
    alias: str = "",
) -> str:
    """Стабильно выбрать ИМЯ ключа очереди по дискриминатору (issue).

    ``alias`` — явное имя секрета из ``fah.config.yml``: имя проверяется на
    канон и принадлежность очереди ДО чтения значения (см.
    :func:`_validate_queue_alias`); если доступен (есть в секретах с непустым
    значением), выбирается ВСЕГДА он; иначе — динамическое обнаружение
    очереди, ``index = int(discriminator) % len(candidates)``, 0 → первый
    кандидат. Один и тот же issue всегда попадает на один и тот же ключ;
    добавление нового ключа очереди автоматически расширяет ротацию — без
    правок конфига/vars/кода.

    Fail-closed: пустая очередь → :class:`QueueSelectionError` с явной
    причиной (никакого fallback на другую очередь). Значения ключей никогда
    не попадают в исключения — только имена кандидатов и размер очереди.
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
    candidates = queue_key_names(kind, env)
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
        disc = int(str(discriminator).strip())
    except (TypeError, ValueError):
        raise QueueSelectionError(
            f"discriminator must be an integer, got {discriminator!r}"
        ) from None
    if disc < 0:
        raise QueueSelectionError(f"discriminator must be >= 0, got {disc}")
    return candidates[disc % len(candidates)]


def select_queue_key_with_degradation(
    discriminator: int | str,
    env: Mapping[str, str] | None = None,
    primary: str = QUEUE_SUBQ,
    fallback: str = QUEUE_ISSUE,
    reason: str = "",
    log=None,
) -> dict:
    """SubQ (Q4/Q5) первым; при отказе ВСЕХ SubQ-ключей — явная деградация.

    Тихого fallback нет: причина деградации всегда пишется в лог
    (по умолчанию stderr) и возвращается в отчёте. Если и fallback-очередь
    пуста — fail-closed, без подмены. Значения ключей не логируются.
    """
    env = os.environ if env is None else env
    if log is None:
        def _log(message: str) -> None:
            print(message, file=sys.stderr)
        log = _log
    try:
        name = select_queue_key_name(primary, discriminator, env)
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
        data = json.loads(raw)
    except json.JSONDecodeError:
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
        "--queue", required=True, help="issue (Q1) | service (Q2) | subq (Q4/Q5)"
    )
    sel.add_argument("--discriminator", required=True, help="issue number (integer >= 0)")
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
            alias = resolve_queue_alias(load_key_config(args.config), args.queue)
            name = select_queue_key_name(args.queue, args.discriminator, env, alias=alias)
            size = len(queue_key_names(args.queue, env))
        except (QueueSelectionError, ValueError) as exc:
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
