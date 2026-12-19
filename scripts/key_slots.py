"""P5.1: несколько NVIDIA API-ключей — распределение прогонов по слотам.

Один ключ = один раннер. Прогон получает ровно один ключ на весь прогон;
ключ выбирается детерминированно по номеру issue (``issue % N``), поэтому
разные issue уходят на разные ключи, а повторный запуск той же issue —
на тот же ключ.

Источники ключей (в порядке приоритета):

1. Нумерованные секреты ``NVIDIA_API_KEY_1..N`` (читаются с 1, остановка
   на первом пропуске — дыра в нумерации не превращается в слот).
2. Одиночный ``NVIDIA_API_KEY`` (обратная совместимость: один ключ =
   один слот, поведение прежнее).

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
``providers.nvidia.secret`` — явный alias (только имя, никаких значений),
``providers.nvidia.queue`` — очередь провайдера. Alias приоритетен, если
доступен (есть в секретах с непустым значением); иначе — динамический
чёт/нечет из доступных ключей: добавление ``NVIDIA_API_KEY_4``
расширяет ротацию без правок vars/кода. Очередь из конфига сверяется с
запрошенной — несовпадение fail-closed (очереди нельзя подмешивать).
Alias проверяется до любого чтения значения: имя строго
``^NVIDIA_API_KEY(_[0-9]+)?$`` и обязано принадлежать запрошенной очереди
(Q1: base и нечётные, Q2: только чётные) — иначе fail-closed, имя не
попадает ни в ``$GITHUB_OUTPUT``, ни в ``secrets[...]``.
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
SLOT_ENV = "HARNESS_KEY_SLOT"
SLOTS_ENV = "HARNESS_KEY_SLOTS"
DEFAULT_SLOTS = 1
DEFAULT_CONFIG_PATH = "fah.config.yml"

QUEUE_ISSUE = "issue"
QUEUE_SERVICE = "service"
_QUEUES = (QUEUE_ISSUE, QUEUE_SERVICE)
_NUMBERED_RE = re.compile(r"^NVIDIA_API_KEY_(\d+)$")
# Каноническое имя ключа: base или нумерованный, ТОЛЬКО ASCII-цифры (T111).
_ALIAS_RE = re.compile(r"^NVIDIA_API_KEY(?:_([0-9]+))?$")


def _numbered_keys(env: Mapping[str, str]) -> dict[int, str]:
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


def slot_count(env: Mapping[str, str] | None = None) -> int:
    """Число слотов = число настроенных ключей; минимум 1."""
    return max(DEFAULT_SLOTS, len(available_keys(env)))


def slot_for_issue(issue: int, slots: int) -> int:
    """Слот 1..N для issue: issue % N, где 0 → N. Детерминированно."""
    issue = int(issue)
    slots = int(slots)
    if slots < 1:
        raise ValueError("slots must be >= 1")
    if issue < 0:
        raise ValueError("issue must be >= 0")
    return issue % slots or slots


def apply_key_slot(issue: int, env: Mapping[str, str] | None = None) -> dict:
    """Выбрать ключ для issue и положить его в ``NVIDIA_API_KEY``.

    Слот: ``HARNESS_KEY_SLOT`` из окружения (CI), иначе ``issue % N`` по
    числу доступных ключей. Мутирует переданный env (по умолчанию
    ``os.environ``): дальше весь прогон видит только выбранный ключ.
    Возвращает описание выбора (без самого ключа — его нельзя печатать и
    класть в артефакты).
    """
    target = os.environ if env is None else env  # type: ignore[assignment]
    numbered = _numbered_keys(target)
    keys = numbered or (
        {1: (target.get(SINGLE_KEY) or "").strip()}
        if (target.get(SINGLE_KEY) or "").strip()
        else {}
    )
    total = len(keys)
    forced = (target.get(SLOT_ENV) or "").strip()
    if forced.isdigit() and int(forced) >= 1:
        slot = int(forced)
    elif total:
        slot = slot_for_issue(issue, total)
    else:
        slot = slot_for_issue(issue, DEFAULT_SLOTS)
    if total:
        key = keys[(slot - 1) % total + 1]
        target[SINGLE_KEY] = key
    else:
        key = None
    slots_report = (target.get(SLOTS_ENV) or "").strip()
    if not numbered and slots_report.isdigit() and int(slots_report) >= 1:
        reported = int(slots_report)
    else:
        reported = max(total, DEFAULT_SLOTS)
    return {
        "slot": slot,
        "slots": reported,
        "configured": bool(key),
        "source": "numbered" if numbered else ("single" if key else "none"),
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
            f"unknown queue {queue!r}: expected '{QUEUE_ISSUE}' (Q1) or '{QUEUE_SERVICE}' (Q2)"
        )
    return kind


def _queue_label(queue: str) -> str:
    return f"Q1 ({QUEUE_ISSUE})" if queue == QUEUE_ISSUE else f"Q2 ({QUEUE_SERVICE})"


def _key_name_queue(name: str) -> str | None:
    """Очередь канонического имени ключа; ``None`` — имя не по канону.

    Проверяется только ИМЯ (никаких значений): ``NVIDIA_API_KEY`` (base) и
    нечётные ``_1/3/5…`` — Q1 ``issue``; чётные ``_2/4/6…`` — Q2 ``service``.
    """
    match = _ALIAS_RE.match(name)
    if not match:
        return None
    if match.group(1) is None:
        return QUEUE_ISSUE
    return QUEUE_SERVICE if int(match.group(1)) % 2 == 0 else QUEUE_ISSUE


def _validate_queue_alias(alias: str, queue: str) -> None:
    """Fail-closed: alias обязан быть каноническим именем ключа этой очереди.

    Строго ``^NVIDIA_API_KEY(_[0-9]+)?$`` и членство в очереди (Q1: base и
    нечётные, Q2: только чётные). Значение секрета не читается: невалидное
    имя не должно попасть ни в ``$GITHUB_OUTPUT``, ни в ``secrets[...]``.
    """
    alias_queue = _key_name_queue(alias)
    if alias_queue is None:
        raise QueueSelectionError(
            "configured alias is not a NVIDIA_API_KEY secret name "
            "(expected NVIDIA_API_KEY or NVIDIA_API_KEY_<N>); refusing to use it"
        )
    if alias_queue != queue:
        raise QueueSelectionError(
            f"configured alias {alias} belongs to {_queue_label(alias_queue)} but "
            f"{_queue_label(queue)} was requested; refusing to mix key queues"
        )


def _numbered_env_keys(env: Mapping[str, str]) -> dict[int, str]:
    """Все ``NVIDIA_API_KEY_<N>`` с непустым значением → {N: имя}.

    В отличие от ``_numbered_keys``, нумерация не обрывается на первой дыре:
    динамическое обнаружение перечисляет реальные секреты как есть.
    """
    found: dict[int, str] = {}
    for raw_name, raw_value in env.items():
        match = _NUMBERED_RE.match(raw_name or "")
        if not match:
            continue
        value = raw_value.strip() if isinstance(raw_value, str) else ""
        if not value:
            continue
        found[int(match.group(1))] = raw_name
    return found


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
    numbered = _numbered_env_keys(env)
    if kind == QUEUE_SERVICE:
        return [numbered[i] for i in sorted(numbered) if i % 2 == 0]
    odd = [numbered[i] for i in sorted(numbered) if i % 2 == 1]
    if odd:
        return odd
    if (env.get(SINGLE_KEY) or "").strip():
        return [SINGLE_KEY]
    return []


def load_key_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, str]:
    """Прочитать ``fah.config.yml`` → ``{"alias": …, "queue": …}``.

    В файле только ИМЕНА и очередь, никаких значений. Нет файла → ``{}``
    (работает чисто динамическое обнаружение). Битый YAML/структура —
    fail-closed: содержимое файла в ошибку не попадает.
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
    nvidia = providers.get("nvidia") if isinstance(providers, dict) else None
    if nvidia is None:
        return {}
    if not isinstance(nvidia, dict):
        raise QueueSelectionError(
            f"{DEFAULT_CONFIG_PATH}: providers.nvidia must be a mapping"
        )
    return {
        "alias": str(nvidia.get("secret") or "").strip(),
        "queue": str(nvidia.get("queue") or "").strip().lower(),
    }


def resolve_queue_alias(config: Mapping[str, str], queue: str) -> str:
    """Alias из конфига с проверкой очереди; пусто → только динамика.

    Очередь из ``fah.config.yml`` должна совпадать с запрошенной: подмена
    очереди через конфиг запрещена (строгое разделение Q1/Q2).
    """
    kind = _queue_kind(queue)
    declared = str(config.get("queue") or "").strip().lower()
    if declared and declared != kind:
        raise QueueSelectionError(
            f"{DEFAULT_CONFIG_PATH} declares queue {declared!r} but {kind!r} "
            "was requested; refusing to mix key queues"
        )
    return str(config.get("alias") or "").strip()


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


def _parse_secrets_json(raw: str) -> dict[str, str]:
    """``toJSON(secrets)`` → {name: value}; значения только str, не логируются."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise QueueSelectionError("ALL_SECRETS_JSON is not valid JSON") from None
    if not isinstance(data, dict):
        raise QueueSelectionError("ALL_SECRETS_JSON must be a JSON object")
    return {str(name): value for name, value in data.items() if isinstance(value, str)}


def select_queue_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select an NVIDIA key NAME from a key queue (never prints values)."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sel = sub.add_parser("select-queue", help="pick a key name from a queue")
    sel.add_argument("--queue", required=True, help="issue (Q1) | service (Q2)")
    sel.add_argument("--discriminator", required=True, help="issue number (integer >= 0)")
    sel.add_argument(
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
        line = f"name={name}"
        github_output = os.environ.get("GITHUB_OUTPUT")
        if github_output:
            with open(github_output, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        else:
            print(line)
        if alias and name == alias:
            print(f"select-queue: selected {name} (alias from {args.config})", file=sys.stderr)
        else:
            print(f"select-queue: selected {name} (queue size {size})", file=sys.stderr)
        return 0
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(select_queue_cli())
