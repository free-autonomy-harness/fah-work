#!/usr/bin/env python3
"""Harness²-схема A/B/C для browser test-user.

Схема (модифицированная шаблонная Harness², план item 2):
- Кандидат A («голый»): браузерный сеанс БЕЗ знания начального задания —
  свободное осмысленное исследование (клики, скролл, переходы), в reason
  модель отмечает, что понятно/сломано/неудобно;
- Кандидат B («знает задание»): тот же браузерный цикл, но с начальным
  заданием (целью) — целенаправленные действия к цели;
- Ассемблер C: получает задание и сводки сессий A и B, проводит СВОЙ
  браузерный сеанс (кликает по спорным местам сам) и отдельным вызовом
  модели возвращает итог JSON `{confirmed: [...], unconfirmed: [...],
  rationale}`; парсинг fail-closed. В результаты (confirmed/findings)
  попадает только подтверждённое собственным сеансом C и прошедшее
  порог подтверждения из конфига; остальное — unconfirmed.

Вся конфигурация схемы — секция ``test_user.harness2`` в ``fah.config.yml``
(или файл из ``TEST_USER_SCHEME_CONFIG``); параметров схемы в коде нет.
Ключи секции (все обязательны):
  enabled: bool                       — включена ли схема (значение из
                                        fah.config.yml; сейчас true);
  parallel: bool                      — запускать A и B параллельно;
  candidate_timeout_seconds: number   — дедлайн параллельного запуска A/B;
  assembler_timeout_seconds: number   — дедлайн сеанса ассемблера C;
  candidates: [2 элемента]            — ровно A и B, у каждого:
      name: "A" | "B"
      strategy: "explore" | "goal"    — шаблон промпта (explore — без задания,
                                        goal — с заданием; согласован с knows_task)
      knows_task: bool                — знает ли сеанс начальное задание
      max_steps: int >= 2             — бюджет шагов сеанса
      model_route: str                — имя маршрута из scripts/model_chain*.json
  assembler:
      strategy: "verify"              — шаблон промпта ассемблера
      knows_task: bool (true)         — C обязан знать задание
      max_steps: int >= 2
      model_route: str
  confirmation:
      min_evidence_steps: int >= 0    — минимум реальных шагов собственного
                                        сеанса C (evidence[]), иначе все
                                        confirmed понижаются в unconfirmed

Env-override (fail-closed, мусор = ошибка, не тихий дефолт):
  TEST_USER_SCHEME                           — 1/true/on/yes | 0/false/off/no
  TEST_USER_SCHEME_CONFIG                    — путь к fah.config.yml
  TEST_USER_SCHEME_PARALLEL                  — bool
  TEST_USER_SCHEME_CANDIDATE_TIMEOUT_SECONDS — число > 0
  TEST_USER_SCHEME_ASSEMBLER_TIMEOUT_SECONDS — число > 0
  TEST_USER_SCHEME_MAX_STEPS                 — max_steps кандидатов A/B (>= 2)
  TEST_USER_SCHEME_ASSEMBLER_MAX_STEPS       — max_steps ассемблера C (>= 2)
  TEST_USER_SCHEME_MIN_EVIDENCE_STEPS        — порог подтверждения (>= 0)

Артефакты: ``out/harness2/A|B|C/`` — полные манифест/трасса/скриншоты
каждого сеанса (не меняются); ``out/harness2/scheme-report.json`` — сводка
схемы: confirmed/unconfirmed/rationale/findings и ошибки (fail-closed).
"""
from __future__ import annotations

import errno
import json
import math
import os
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from assembler_layer import AssemblerLayerError, run_parallel_ordered
from model_chains import chains
from test_user_browser import (
    MANIFEST_NAME,
    PROMPT_STRATEGIES,
    TRACE_NAME,
    BrowserUnavailable,
    BrowserUserError,
    DecisionModel,
    redact_obj,
    record_url,
    run_browser_session,
    scrub,
)

SCHEME_SCHEMA = "test-user-browser-scheme/v1"
SCHEME_DIR = "harness2"
SCHEME_REPORT_NAME = "scheme-report.json"
FINDINGS_NAME = "test-user-browser-findings.json"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "fah.config.yml"

CANDIDATE_NAMES = ("A", "B")
CANDIDATE_STRATEGIES = ("explore", "goal")
ASSEMBLER_STRATEGY = "verify"

ENV_ENABLED = "TEST_USER_SCHEME"
ENV_CONFIG_PATH = "TEST_USER_SCHEME_CONFIG"
ENV_PARALLEL = "TEST_USER_SCHEME_PARALLEL"
ENV_CANDIDATE_TIMEOUT = "TEST_USER_SCHEME_CANDIDATE_TIMEOUT_SECONDS"
ENV_ASSEMBLER_TIMEOUT = "TEST_USER_SCHEME_ASSEMBLER_TIMEOUT_SECONDS"
ENV_CANDIDATE_MAX_STEPS = "TEST_USER_SCHEME_MAX_STEPS"
ENV_ASSEMBLER_MAX_STEPS = "TEST_USER_SCHEME_ASSEMBLER_MAX_STEPS"
ENV_MIN_EVIDENCE_STEPS = "TEST_USER_SCHEME_MIN_EVIDENCE_STEPS"
# Fail-soft деградация при пустом задании (issue не прочитан): A explore + C
# verify без цели, goal-кандидат B пропускается. По умолчанию выключено —
# пустое задание остаётся fail-closed ошибкой конфига.
ENV_TASK_OPTIONAL = "TEST_USER_TASK_OPTIONAL"

TRUE_VALUES = ("1", "true", "yes", "on")
FALSE_VALUES = ("0", "false", "no", "off")

# Пределы длины текста в промптах/сводках — защита от раздувания запроса,
# не параметры схемы (число кандидатов/шагов/пороги — только из конфига).
MAX_SUMMARY_CHARS = 6000
MAX_FINALIZE_PROMPT_CHARS = 20000

# Локальные файлы схемы (fah.config.yml, manifest/trace сеансов) не читаем в
# память без лимита. 1 MiB — как MAX_META_BYTES в gitleaks_scan.py и
# MAX_CONFIG_BYTES в key_slots.py/harness2.py.
MAX_CONFIG_BYTES = 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
MAX_TRACE_BYTES = 1024 * 1024


def _read_bounded_bytes(
    path: Path, limit: int, *, what: str, no_follow: bool = True
) -> bytes:
    """Прочитать обычный файл не больше ``limit`` байт (не более limit+1).

    Эталон — gitleaks_scan._read_regular_bytes: O_NOFOLLOW на открытии +
    S_ISREG по fstat (симлинк/каталог/FIFO → OSError), st_size > limit или
    рост после fstat → OSError(errno.EFBIG). ``no_follow=False`` — только для
    операторского конфига: сохраняет прежнее разыменование симлинка.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    if no_follow:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"not a regular file: {what}")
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


class SchemeError(Exception):
    """Fail-closed ошибка схемы; to_dict() совместим с manifest.error."""

    def __init__(self, error_class: str, message: str, *, source: str = "scheme") -> None:
        super().__init__(message)
        self.error_class = error_class
        self.source = source
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {
            "class": self.error_class,
            "source": self.source,
            "message": scrub(str(self.message))[:400],
        }


@dataclass(frozen=True)
class CandidateConfig:
    name: str
    strategy: str
    knows_task: bool
    max_steps: int
    model_route: str
    model: str = ""


@dataclass(frozen=True)
class AssemblerConfig:
    strategy: str
    knows_task: bool
    max_steps: int
    model_route: str
    model: str = ""


@dataclass(frozen=True)
class ConfirmationConfig:
    min_evidence_steps: int


@dataclass(frozen=True)
class SchemeConfig:
    enabled: bool
    parallel: bool
    candidate_timeout_seconds: float
    assembler_timeout_seconds: float
    candidates: tuple[CandidateConfig, ...]
    assembler: AssemblerConfig
    confirmation: ConfirmationConfig


@dataclass(frozen=True)
class ModelSpec:
    """Параметры одного сеанса, передаваемые фабрике модели."""

    role: str  # "A" | "B" | "C"
    strategy: str
    knows_task: bool
    task_text: str | None
    context: str
    model: str
    model_route: str
    max_steps: int
    out_dir: Path


# ---------------------------------------------------------------------------
# Конфигурация: fah.config.yml -> test_user.harness2 (+ env override).
# ---------------------------------------------------------------------------


def _req_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise SchemeError("action", f"{where}: expected bool, got {type(value).__name__}", source="config")
    return value


def _safe_repr(value: Any) -> str:
    """repr для текста ошибки, не падающий на int >4300 цифр."""
    try:
        text = repr(value)
    except (ValueError, OverflowError):
        bits = getattr(value, "bit_length", None)
        return f"<int ~{bits()} bits>" if callable(bits) else f"<{type(value).__name__}>"
    return text


def _req_int(value: Any, where: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemeError("action", f"{where}: expected int, got {type(value).__name__}", source="config")
    if value < minimum:
        raise SchemeError(
            "action", f"{where}: must be >= {minimum}, got {_safe_repr(value)}", source="config"
        )
    return value


def _req_positive_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemeError(
            "action",
            f"{where}: expected finite number > 0, got {_safe_repr(value)}",
            source="config",
        )
    try:
        number = float(value)
    except (OverflowError, ValueError):
        # Гигантский int (напр. YAML 10**400) не конвертируется в float:
        # контракт — SchemeError, а не сырой OverflowError.
        raise SchemeError(
            "action",
            f"{where}: expected finite number > 0, got {_safe_repr(value)}",
            source="config",
        ) from None
    if not math.isfinite(number) or number <= 0:
        raise SchemeError(
            "action",
            f"{where}: expected finite number > 0, got {_safe_repr(value)}",
            source="config",
        )
    return number


def _req_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SchemeError("action", f"{where}: expected non-empty string", source="config")
    return value.strip()


def _req_obj(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SchemeError("action", f"{where}: expected mapping", source="config")
    return value


def _check_keys(mapping: Mapping[str, Any], *, required: set[str], where: str) -> None:
    missing = sorted(required - set(mapping))
    if missing:
        raise SchemeError("action", f"{where}: missing keys: {', '.join(missing)}", source="config")
    unknown = sorted(set(mapping) - required)
    if unknown:
        raise SchemeError("action", f"{where}: unknown keys: {', '.join(unknown)}", source="config")


def _parse_candidates(raw: Any) -> tuple[CandidateConfig, ...]:
    if not isinstance(raw, list) or len(raw) != len(CANDIDATE_NAMES):
        raise SchemeError(
            "action",
            f"test_user.harness2.candidates: expected list of {len(CANDIDATE_NAMES)} (A, B)",
            source="config",
        )
    specs: list[CandidateConfig] = []
    for idx, item in enumerate(raw):
        where = f"test_user.harness2.candidates[{idx}]"
        obj = _req_obj(item, where)
        _check_keys(
            obj,
            required={"name", "strategy", "knows_task", "max_steps", "model_route"},
            where=where,
        )
        name = _req_str(obj["name"], f"{where}.name")
        if name not in CANDIDATE_NAMES:
            raise SchemeError(
                "action", f"{where}.name: must be one of {CANDIDATE_NAMES}, got {name!r}", source="config"
            )
        strategy = _req_str(obj["strategy"], f"{where}.strategy")
        if strategy not in CANDIDATE_STRATEGIES:
            raise SchemeError(
                "action",
                f"{where}.strategy: must be one of {CANDIDATE_STRATEGIES}, got {strategy!r}",
                source="config",
            )
        knows_task = _req_bool(obj["knows_task"], f"{where}.knows_task")
        # Семантика схемы: explore — голый (без задания), goal — знает задание.
        if strategy == "explore" and knows_task:
            raise SchemeError("action", f"{where}: strategy 'explore' must have knows_task=false", source="config")
        if strategy == "goal" and not knows_task:
            raise SchemeError("action", f"{where}: strategy 'goal' must have knows_task=true", source="config")
        specs.append(
            CandidateConfig(
                name=name,
                strategy=strategy,
                knows_task=knows_task,
                max_steps=_req_int(obj["max_steps"], f"{where}.max_steps", minimum=2),
                model_route=_req_str(obj["model_route"], f"{where}.model_route"),
            )
        )
    specs.sort(key=lambda spec: spec.name)
    if tuple(spec.name for spec in specs) != CANDIDATE_NAMES:
        raise SchemeError("action", "test_user.harness2.candidates: names must be unique A and B", source="config")
    if specs[0].strategy == specs[1].strategy:
        raise SchemeError("action", "test_user.harness2.candidates: strategies must differ", source="config")
    return tuple(specs)


def _parse_assembler(raw: Any) -> AssemblerConfig:
    where = "test_user.harness2.assembler"
    obj = _req_obj(raw, where)
    _check_keys(obj, required={"strategy", "knows_task", "max_steps", "model_route"}, where=where)
    strategy = _req_str(obj["strategy"], f"{where}.strategy")
    if strategy != ASSEMBLER_STRATEGY or strategy not in PROMPT_STRATEGIES:
        raise SchemeError(
            "action", f"{where}.strategy: must be {ASSEMBLER_STRATEGY!r}, got {strategy!r}", source="config"
        )
    knows_task = _req_bool(obj["knows_task"], f"{where}.knows_task")
    if not knows_task:
        raise SchemeError("action", f"{where}.knows_task: assembler must know the task", source="config")
    return AssemblerConfig(
        strategy=strategy,
        knows_task=knows_task,
        max_steps=_req_int(obj["max_steps"], f"{where}.max_steps", minimum=2),
        model_route=_req_str(obj["model_route"], f"{where}.model_route"),
    )


def parse_section(section: Any) -> SchemeConfig:
    """Строгий разбор секции test_user.harness2 (fail-closed)."""
    where = "test_user.harness2"
    obj = _req_obj(section, where)
    _check_keys(
        obj,
        required={
            "enabled",
            "parallel",
            "candidate_timeout_seconds",
            "assembler_timeout_seconds",
            "candidates",
            "assembler",
            "confirmation",
        },
        where=where,
    )
    confirmation = _req_obj(obj["confirmation"], f"{where}.confirmation")
    _check_keys(confirmation, required={"min_evidence_steps"}, where=f"{where}.confirmation")
    return SchemeConfig(
        enabled=_req_bool(obj["enabled"], f"{where}.enabled"),
        parallel=_req_bool(obj["parallel"], f"{where}.parallel"),
        candidate_timeout_seconds=_req_positive_number(
            obj["candidate_timeout_seconds"], f"{where}.candidate_timeout_seconds"
        ),
        assembler_timeout_seconds=_req_positive_number(
            obj["assembler_timeout_seconds"], f"{where}.assembler_timeout_seconds"
        ),
        candidates=_parse_candidates(obj["candidates"]),
        assembler=_parse_assembler(obj["assembler"]),
        confirmation=ConfirmationConfig(
            min_evidence_steps=_req_int(
                confirmation["min_evidence_steps"], f"{where}.confirmation.min_evidence_steps", minimum=0
            )
        ),
    )


def _env_bool(name: str, env: Mapping[str, str]) -> bool | None:
    raw = str(env.get(name, "") or "").strip().lower()
    if not raw:
        return None
    if raw in TRUE_VALUES:
        return True
    if raw in FALSE_VALUES:
        return False
    raise SchemeError("action", f"{name}: expected boolean value, got {raw!r}", source="config")


def _env_number(name: str, env: Mapping[str, str], *, kind: type) -> float | int | None:
    raw = str(env.get(name, "") or "").strip()
    if not raw:
        return None
    try:
        value: float | int = int(raw) if kind is int else float(raw)
    except ValueError as exc:
        raise SchemeError("action", f"{name}: expected {kind.__name__}, got {raw!r}", source="config") from exc
    return value


def load_config(
    path: str | Path | None = None, *, env: Mapping[str, str] | None = None
) -> SchemeConfig | None:
    """Прочитать секцию test_user.harness2; None = схема не настроена (выкл).

    Мусор в секции/env — SchemeError (не тихий дефолт). Секция есть, но
    enabled=false — валидный конфиг с enabled=False (старое поведение).
    """
    env_map = os.environ if env is None else env
    raw_path: str | Path = (
        path if path is not None else (str(env_map.get(ENV_CONFIG_PATH, "") or "").strip() or DEFAULT_CONFIG_PATH)
    )
    config_path = Path(raw_path)
    try:
        text = _read_bounded_bytes(
            config_path,
            MAX_CONFIG_BYTES,
            what="scheme config",
            no_follow=False,
        ).decode("utf-8")
    except OSError as exc:
        raise SchemeError("action", f"cannot read config {config_path}: {exc}", source="config") from exc
    try:
        import yaml
    except Exception as exc:  # noqa: BLE001
        raise SchemeError("action", f"PyYAML is required to read {config_path}: {exc}", source="config") from exc
    try:
        document = yaml.safe_load(text)
    except Exception as exc:  # noqa: BLE001
        raise SchemeError("action", f"invalid YAML in {config_path}: {exc}", source="config") from exc
    if document is None:
        document = {}
    if not isinstance(document, dict):
        raise SchemeError("action", f"{config_path}: top-level must be a mapping", source="config")
    test_user = document.get("test_user")
    section: Any = None
    if test_user is not None:
        if not isinstance(test_user, dict):
            raise SchemeError("action", "test_user section must be a mapping", source="config")
        section = test_user.get("harness2")
    env_enabled = _env_bool(ENV_ENABLED, env_map)
    if section is None:
        if env_enabled:
            raise SchemeError(
                "action", "test_user.harness2 section is missing in config", source="config"
            )
        return None
    config = parse_section(section)

    # Env-override применяется поверх валидного конфига.
    if env_enabled is not None:
        config = replace(config, enabled=env_enabled)
    env_parallel = _env_bool(ENV_PARALLEL, env_map)
    if env_parallel is not None:
        config = replace(config, parallel=env_parallel)
    env_cand_timeout = _env_number(ENV_CANDIDATE_TIMEOUT, env_map, kind=float)
    if env_cand_timeout is not None:
        config = replace(
            config,
            candidate_timeout_seconds=_req_positive_number(
                env_cand_timeout, ENV_CANDIDATE_TIMEOUT
            ),
        )
    env_asm_timeout = _env_number(ENV_ASSEMBLER_TIMEOUT, env_map, kind=float)
    if env_asm_timeout is not None:
        config = replace(
            config,
            assembler_timeout_seconds=_req_positive_number(env_asm_timeout, ENV_ASSEMBLER_TIMEOUT),
        )
    env_cand_steps = _env_number(ENV_CANDIDATE_MAX_STEPS, env_map, kind=int)
    if env_cand_steps is not None:
        steps = _req_int(env_cand_steps, ENV_CANDIDATE_MAX_STEPS, minimum=2)
        config = replace(
            config,
            candidates=tuple(replace(spec, max_steps=steps) for spec in config.candidates),
        )
    env_asm_steps = _env_number(ENV_ASSEMBLER_MAX_STEPS, env_map, kind=int)
    if env_asm_steps is not None:
        config = replace(
            config,
            assembler=replace(
                config.assembler,
                max_steps=_req_int(env_asm_steps, ENV_ASSEMBLER_MAX_STEPS, minimum=2),
            ),
        )
    env_min_evidence = _env_number(ENV_MIN_EVIDENCE_STEPS, env_map, kind=int)
    if env_min_evidence is not None:
        config = replace(
            config,
            confirmation=ConfirmationConfig(
                min_evidence_steps=_req_int(env_min_evidence, ENV_MIN_EVIDENCE_STEPS, minimum=0)
            ),
        )
    return config


def resolve_model_route(route_name: str) -> str:
    """Маршрут из scripts/model_chain*.json -> id модели (fail-closed)."""
    for _path, chain in chains():
        for route in chain:
            if not isinstance(route, dict) or route.get("name") != route_name:
                continue
            model = str(route.get("model") or "").strip()
            if not model:
                raise SchemeError("action", f"model route {route_name!r} has no model", source="config")
            return model
    raise SchemeError("action", f"model route not found in model_chain*.json: {route_name!r}", source="config")


def _config_view(config: SchemeConfig) -> dict[str, Any]:
    return {
        "parallel": config.parallel,
        "candidate_timeout_seconds": config.candidate_timeout_seconds,
        "assembler_timeout_seconds": config.assembler_timeout_seconds,
        "candidates": [
            {
                "name": spec.name,
                "strategy": spec.strategy,
                "knows_task": spec.knows_task,
                "max_steps": spec.max_steps,
                "model_route": spec.model_route,
            }
            for spec in config.candidates
        ],
        "assembler": {
            "strategy": config.assembler.strategy,
            "knows_task": config.assembler.knows_task,
            "max_steps": config.assembler.max_steps,
            "model_route": config.assembler.model_route,
        },
        "confirmation": {"min_evidence_steps": config.confirmation.min_evidence_steps},
    }


# ---------------------------------------------------------------------------
# Сеансы A/B/C: сводки трасс и промпты ассемблера.
# ---------------------------------------------------------------------------


def summarize_session(out_dir: Path, manifest: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Компактная сводка сеанса из его manifest/trace (только чтение)."""
    out_dir = Path(out_dir)
    if manifest is None:
        try:
            manifest = json.loads(
                _read_bounded_bytes(
                    out_dir / MANIFEST_NAME,
                    MAX_JSON_BYTES,
                    what=MANIFEST_NAME,
                    no_follow=True,
                ).decode("utf-8")
            )
        except (OSError, ValueError, RecursionError):
            manifest = {}
    events: list[dict[str, Any]] = []
    try:
        lines = (
            _read_bounded_bytes(
                out_dir / TRACE_NAME,
                MAX_TRACE_BYTES,
                what=TRACE_NAME,
                no_follow=True,
            )
            .decode("utf-8")
            .splitlines()
        )
    except OSError:
        lines = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(record, dict):
            continue
        observation = record.get("observation") if isinstance(record.get("observation"), dict) else {}
        error = record.get("error") if isinstance(record.get("error"), dict) else None
        events.append(
            {
                "step": record.get("step"),
                "action": record.get("action"),
                "target": scrub(str(record.get("target") or "")),
                "reason": scrub(str(record.get("reason") or "")),
                "url": record_url(str(observation.get("url") or "")),
                "title": scrub(str(observation.get("title") or "")),
                "result": record.get("result"),
                "error": scrub(str(error.get("message") or "")) if error else "",
            }
        )
    evidence = manifest.get("evidence") if isinstance(manifest, Mapping) else []
    return {
        "ok": bool(manifest.get("ok")) if isinstance(manifest, Mapping) else False,
        "stopped_reason": str(manifest.get("stopped_reason") or "unknown")
        if isinstance(manifest, Mapping)
        else "unknown",
        "steps": int(manifest.get("steps") or 0) if isinstance(manifest, Mapping) else 0,
        "actions_seen": dict(manifest.get("actions_seen") or {})
        if isinstance(manifest, Mapping) and isinstance(manifest.get("actions_seen"), dict)
        else {},
        "error": manifest.get("error") if isinstance(manifest, Mapping) else None,
        "evidence_steps": len(evidence) if isinstance(evidence, list) else 0,
        "events": events,
    }


def render_session_summary(label: str, summary: Mapping[str, Any] | None) -> str:
    """Текстовая сводка сеанса для контекста ассемблера C."""
    if summary is None:
        return f"{label}: сводка отсутствует (сеанс не запускался)"
    lines = [
        f"{label}: ok={bool(summary.get('ok'))} stopped={summary.get('stopped_reason')} "
        f"steps={summary.get('steps')} evidence_steps={summary.get('evidence_steps')} "
        f"actions={json.dumps(summary.get('actions_seen') or {}, ensure_ascii=False)}"
    ]
    if summary.get("error"):
        lines.append(f"  error: {json.dumps(summary['error'], ensure_ascii=False)}")
    for event in summary.get("events") or []:
        if not isinstance(event, Mapping):
            continue
        line = (
            f"  шаг {event.get('step')}: {event.get('action') or '?'} "
            f"{event.get('target') or ''} — {event.get('reason') or ''}"
        )
        if event.get("url"):
            line += f" [{event.get('url')}"
            if event.get("title"):
                line += f" — {event.get('title')}"
            line += "]"
        if event.get("result") != "ok":
            line += f" !! {event.get('result')} {event.get('error') or ''}"
        lines.append(line)
    text = "\n".join(lines)
    if len(text) > MAX_SUMMARY_CHARS:
        return text[: MAX_SUMMARY_CHARS - 1] + "…"
    return text


def build_assembler_context(candidate_summaries: Mapping[str, Mapping[str, Any]]) -> str:
    """Контекст для сеанса C: спорные наблюдения обоих кандидатов."""
    parts: list[str] = []
    for name in CANDIDATE_NAMES:
        summary = candidate_summaries.get(name)
        if summary is None:
            parts.append(f"Кандидат {name}: сводка отсутствует (сеанс не запускался)")
            continue
        label = f"Кандидат {name} (голый, без задания)" if name == "A" else f"Кандидат {name} (знает задание)"
        parts.append(render_session_summary(label, summary))
    return "\n\n".join(parts)


def consolidation_prompt(
    *,
    task_text: str,
    a_summary: Mapping[str, Any],
    b_summary: Mapping[str, Any],
    c_summary: Mapping[str, Any],
    min_evidence_steps: int,
) -> str:
    """Промпт финального вывода ассемблера C (JSON confirmed/unconfirmed)."""
    goal_block = (task_text or "").strip() or (
        "(задание не передано — goal-кандидат B пропущен; "
        "проверяй только наблюдения A и свой сеанс C)"
    )
    prompt = (
        "Ты — ассемблер C в схеме test-user Harness² (A/B/C).\n"
        "A — голый сеанс без знания задания (свободное исследование).\n"
        "B — сеанс, знающий начальное задание (цель).\n"
        "Ты уже провёл СВОЙ браузерный сеанс проверки спорных мест (сводка ниже).\n\n"
        f"Начальное задание пользователя (цель):\n{goal_block}\n\n"
        f"Сводка сеанса A:\n{render_session_summary('A', a_summary)}\n\n"
        f"Сводка сеанса B:\n{render_session_summary('B', b_summary)}\n\n"
        f"Сводка ТВОЕГО сеанса проверки C:\n{render_session_summary('C', c_summary)}\n\n"
        "Правила подтверждения:\n"
        "- в confirmed включай ТОЛЬКО находки, которые ты реально подтвердил "
        "своими действиями в сеансе C (клик/скролл/переход/наблюдение);\n"
        "- всё спорное, непроверенное или не подтверждённое твоим сеансом — в unconfirmed;\n"
        f"- порог подтверждения: минимум {min_evidence_steps} реальных шагов сеанса C "
        "(иначе подтверждения будут понижены автоматически);\n"
        "- не выдумывай пункты, которых нет в наблюдениях A, B или C.\n\n"
        "Верни ТОЛЬКО JSON-объект без markdown:\n"
        '{"confirmed": ["подтверждённый пункт", ...], '
        '"unconfirmed": ["неподтверждённый пункт", ...], '
        '"rationale": "краткое обоснование без секретов"}'
    )
    if len(prompt) > MAX_FINALIZE_PROMPT_CHARS:
        return prompt[: MAX_FINALIZE_PROMPT_CHARS - 1] + "…"
    return prompt


# ---------------------------------------------------------------------------
# Fail-closed парсинг итога ассемблера и правила подтверждения.
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise SchemeError("model", "assembler verdict is empty", source="assembler")
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        except RecursionError:
            raise SchemeError(
                "model", "assembler verdict JSON is too deeply nested", source="assembler"
            ) from None
        except ValueError:
            # Huge-int литерал (>4300 цифр) даёт ValueError из парсера.
            raise SchemeError(
                "model", "assembler verdict JSON has an invalid number", source="assembler"
            ) from None
        if isinstance(obj, dict):
            return obj
    raise SchemeError(
        "model", f"assembler verdict is not valid JSON: {text[:200]!r}", source="assembler"
    )


def _normalize_item(item: Any, where: str) -> str:
    if isinstance(item, str):
        value = item.strip()
    elif isinstance(item, dict) and isinstance(item.get("text"), str):
        value = item["text"].strip()
    else:
        raise SchemeError(
            "model", f"{where}: item must be a non-empty string or {{'text': str}}", source="assembler"
        )
    if not value:
        raise SchemeError("model", f"{where}: item must be non-empty", source="assembler")
    return scrub(value)


def parse_assembler_verdict(text: str) -> dict[str, Any]:
    """JSON ассемблера -> {confirmed, unconfirmed, rationale}; fail-closed.

    - не JSON / не объект / нет confirmed|unconfirmed|rationale / не тот тип —
      SchemeError (класс model); подтверждения при этом пусты (fail-closed);
    - пустой или нестроковый пункт — ошибка;
    - дубль в confirmed — ошибка;
    - пункт одновременно в confirmed и unconfirmed — НЕ подтверждён: остаётся
      только в unconfirmed (fail-closed, результаты не раздуваются).
    """
    obj = _extract_json_object(text)
    for key in ("confirmed", "unconfirmed", "rationale"):
        if key not in obj:
            raise SchemeError("model", f"assembler verdict missing {key!r}", source="assembler")
    if not isinstance(obj["confirmed"], list):
        raise SchemeError("model", "assembler verdict: 'confirmed' must be a list", source="assembler")
    if not isinstance(obj["unconfirmed"], list):
        raise SchemeError("model", "assembler verdict: 'unconfirmed' must be a list", source="assembler")
    if not isinstance(obj["rationale"], str):
        raise SchemeError("model", "assembler verdict: 'rationale' must be a string", source="assembler")
    confirmed: list[str] = []
    for idx, item in enumerate(obj["confirmed"]):
        value = _normalize_item(item, f"confirmed[{idx}]")
        if value in confirmed:
            raise SchemeError(
                "model", f"assembler verdict: duplicate confirmed item {value[:80]!r}", source="assembler"
            )
        confirmed.append(value)
    unconfirmed: list[str] = []
    for idx, item in enumerate(obj["unconfirmed"]):
        value = _normalize_item(item, f"unconfirmed[{idx}]")
        if value not in unconfirmed:
            unconfirmed.append(value)
    # Спорный пункт (есть в обоих списках) не подтверждён.
    disputed = set(unconfirmed)
    confirmed = [item for item in confirmed if item not in disputed]
    return {
        "confirmed": confirmed,
        "unconfirmed": unconfirmed,
        "rationale": scrub(obj["rationale"].strip()),
    }


def apply_confirmation_rules(
    parsed: Mapping[str, Any],
    *,
    evidence_steps: int,
    confirmation: ConfirmationConfig,
) -> dict[str, Any]:
    """Порог подтверждения из конфига: мало шагов C -> все confirmed в unconfirmed."""
    confirmed = list(parsed.get("confirmed") or [])
    unconfirmed = list(parsed.get("unconfirmed") or [])
    demoted: list[str] = []
    if confirmed and evidence_steps < confirmation.min_evidence_steps:
        demoted = list(confirmed)
        for item in confirmed:
            if item not in unconfirmed:
                unconfirmed.append(item)
        confirmed = []
    return {
        "confirmed": confirmed,
        "unconfirmed": unconfirmed,
        "rationale": str(parsed.get("rationale") or ""),
        "demoted": demoted,
        "evidence_steps": evidence_steps,
    }


def confirmed_finding(index: int, text: str) -> dict[str, str]:
    """Подтверждённая находка в форме Finding test_user (status=confirmed)."""
    return {
        "id": f"browser-confirmed-{index}",
        "kind": "broken",
        "text": text,
        "status": "confirmed",
        "reason": "browser_verified",
        "witness": "",
        "badge": "[confirmed]",
    }


# ---------------------------------------------------------------------------
# Оркестрация A/B/C.
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _session_entry(
    *,
    name: str,
    strategy: str,
    knows_task: bool,
    spec_dir: Path,
    out_dir: Path,
    manifest: Mapping[str, Any] | None,
    error: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rel = spec_dir.relative_to(out_dir).as_posix()
    if manifest is None:
        return {
            "name": name,
            "strategy": strategy,
            "knows_task": knows_task,
            "out_dir": rel,
            "manifest": None,
            "trace": None,
            "ok": False,
            "stopped_reason": "error",
            "steps": 0,
            "evidence_steps": 0,
            "error": dict(error) if error else None,
        }
    evidence = manifest.get("evidence") if isinstance(manifest.get("evidence"), list) else []
    return {
        "name": name,
        "strategy": strategy,
        "knows_task": knows_task,
        "out_dir": rel,
        "manifest": f"{rel}/{MANIFEST_NAME}",
        "trace": f"{rel}/{TRACE_NAME}",
        "ok": bool(manifest.get("ok")),
        "stopped_reason": str(manifest.get("stopped_reason") or "unknown"),
        "steps": int(manifest.get("steps") or 0),
        "evidence_steps": len(evidence),
        "error": manifest.get("error"),
    }


def run_scheme(
    *,
    live_url: str,
    allowed_prefixes: Sequence[str],
    task_text: str | None,
    config: SchemeConfig,
    out_dir: Path,
    driver_factory: Callable[[], Any],
    model_factory: Callable[[ModelSpec], DecisionModel],
    task_optional: bool = False,
) -> dict[str, Any]:
    """Выполнить A/B/C и вернуть (и записать) scheme-report.

    Исключения наружу не выпускаются для штатных сбоев: ошибка попадает в
    report["error"], confirmed остаётся пустым (fail-closed). Нет браузера —
    явный skip (ok=True, skipped=True, stopped_reason="skipped").

    ``task_optional=True`` (env ``TEST_USER_TASK_OPTIONAL`` в CLI): пустое
    задание не ошибка — goal-кандидат, знающий задание, пропускается
    (``report["skipped_candidates"]``), explore-кандидат A и ассемблер C
    идут без цели; B-сводка в контексте C помечается как отсутствующая.
    """
    out_dir = Path(out_dir)
    scheme_root = out_dir / SCHEME_DIR
    scheme_root.mkdir(parents=True, exist_ok=True)
    report_path = scheme_root / SCHEME_REPORT_NAME
    report: dict[str, Any] = {
        "schema": SCHEME_SCHEMA,
        "enabled": True,
        "live_url": record_url(live_url),
        "ok": False,
        "skipped": False,
        "stopped_reason": "error",
        "skip_reason": None,
        "task_chars": len((task_text or "").strip()),
        "config": _config_view(config),
        "candidates": {},
        "skipped_candidates": [],
        "assembler": None,
        "confirmed": [],
        "unconfirmed": [],
        "demoted": [],
        "rationale": "",
        "findings": [],
        "total_steps": 0,
        "error": None,
        "started_at": _utc_now(),
        "finished_at": None,
    }

    findings_path = out_dir / FINDINGS_NAME

    def finish() -> dict[str, Any]:
        report["finished_at"] = _utc_now()
        safe = redact_obj(report)
        try:
            report_path.write_text(
                json.dumps(safe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as exc:  # noqa: BLE001
            print(f"[test-user-scheme] cannot write {report_path}: {exc}", file=sys.stderr)
        # Подтверждённые находки — в форме test-user-findings.json (Finding
        # dict'ы со status=confirmed), чтобы их мог читать общий путь отчёта.
        findings_payload = {
            "version": 1,
            "source": "test_user_scheme",
            "ok": safe.get("ok"),
            "error": safe.get("error"),
            "findings": safe.get("findings") or [],
            "confirmed": safe.get("confirmed") or [],
            "unconfirmed": safe.get("unconfirmed") or [],
            "counts": {
                "mismatches": len(safe.get("confirmed") or []),
                "tasks_created": 0,
                "would_create": 0,
                "duplicates_suppressed": 0,
                "dropped": 0,
                "unverified": len(safe.get("unconfirmed") or []),
            },
        }
        try:
            findings_path.write_text(
                json.dumps(findings_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:  # noqa: BLE001
            print(f"[test-user-scheme] cannot write {findings_path}: {exc}", file=sys.stderr)
        return safe

    def mark_skipped(reason: str) -> dict[str, Any]:
        report["ok"] = True
        report["skipped"] = True
        report["stopped_reason"] = "skipped"
        report["skip_reason"] = scrub(str(reason))[:400]
        return finish()

    try:
        task = (task_text or "").strip()
        for spec in config.candidates:
            if spec.knows_task and not task:
                if task_optional:
                    report["skipped_candidates"].append(
                        {"name": spec.name, "reason": "initial task text is empty"}
                    )
                    report["candidates"][spec.name] = {
                        "name": spec.name,
                        "strategy": spec.strategy,
                        "knows_task": spec.knows_task,
                        "out_dir": f"{SCHEME_DIR}/{spec.name}",
                        "manifest": None,
                        "trace": None,
                        "ok": False,
                        "skipped": True,
                        "skip_reason": "initial task text is empty",
                        "stopped_reason": "skipped",
                        "steps": 0,
                        "evidence_steps": 0,
                        "error": None,
                    }
                    continue
                raise SchemeError(
                    "action",
                    f"candidate {spec.name} knows_task=true requires initial task text",
                    source="config",
                )
        if config.assembler.knows_task and not task and not task_optional:
            raise SchemeError(
                "action", "assembler knows_task=true requires initial task text", source="config"
            )
        candidate_specs: list[ModelSpec] = []
        for spec in config.candidates:
            if spec.knows_task and not task:
                continue
            candidate_specs.append(
                ModelSpec(
                    role=spec.name,
                    strategy=spec.strategy,
                    knows_task=spec.knows_task,
                    task_text=task if spec.knows_task else None,
                    context="",
                    model=resolve_model_route(spec.model_route),
                    model_route=spec.model_route,
                    max_steps=spec.max_steps,
                    out_dir=scheme_root / spec.name,
                )
            )

        def run_candidate(spec: ModelSpec) -> dict[str, Any]:
            spec.out_dir.mkdir(parents=True, exist_ok=True)
            try:
                driver = driver_factory()
            except BrowserUnavailable as exc:
                return {"skipped": True, "skip_reason": exc.message}
            try:
                try:
                    model = model_factory(spec)
                except BrowserUserError as exc:
                    return {"skipped": False, "manifest": None, "error": exc.to_dict()}
                manifest = run_browser_session(
                    driver,
                    model,
                    spec.out_dir,
                    live_url=live_url,
                    allowed_prefixes=allowed_prefixes,
                    max_steps=spec.max_steps,
                    model_name=spec.model,
                )
                return {"skipped": False, "manifest": manifest, "error": None}
            finally:
                driver.close()

        try:
            if config.parallel:
                raw_results = run_parallel_ordered(
                    candidate_specs,
                    run_candidate,
                    max_workers=len(candidate_specs),
                    timeout=config.candidate_timeout_seconds,
                )
            else:
                raw_results = [run_candidate(spec) for spec in candidate_specs]
        except AssemblerLayerError as exc:
            raise SchemeError("action", f"candidates failed: {exc}", source="scheme") from exc

        results = list(zip(candidate_specs, raw_results, strict=True))
        for _spec, result in results:
            if result.get("skipped"):
                return mark_skipped(str(result.get("skip_reason") or "browser unavailable"))

        summaries: dict[str, dict[str, Any]] = {}
        candidate_manifests: dict[str, dict[str, Any] | None] = {}
        for spec, result in results:
            manifest = result.get("manifest")
            candidate_manifests[spec.role] = manifest
            report["candidates"][spec.role] = _session_entry(
                name=spec.role,
                strategy=spec.strategy,
                knows_task=spec.knows_task,
                spec_dir=spec.out_dir,
                out_dir=out_dir,
                manifest=manifest,
                error=result.get("error"),
            )
            summaries[spec.role] = summarize_session(spec.out_dir, manifest)
        report["total_steps"] = sum(int(entry.get("steps") or 0) for entry in report["candidates"].values())

        ran_candidates = [spec.role for spec in candidate_specs]
        ok_candidates = [name for name in ran_candidates if candidate_manifests.get(name) and candidate_manifests[name].get("ok")]
        if not ok_candidates:
            details = []
            for name in ran_candidates:
                entry = report["candidates"][name]
                details.append(f"{name}: {json.dumps(entry.get('error'), ensure_ascii=False)}")
            label = "all candidates failed" if report["skipped_candidates"] else "both candidates failed"
            raise SchemeError(
                "model", label + ": " + "; ".join(details), source="scheme"
            )

        context = build_assembler_context(summaries)
        c_spec = ModelSpec(
            role="C",
            strategy=config.assembler.strategy,
            knows_task=config.assembler.knows_task,
            task_text=task if config.assembler.knows_task else None,
            context=context,
            model=resolve_model_route(config.assembler.model_route),
            model_route=config.assembler.model_route,
            max_steps=config.assembler.max_steps,
            out_dir=scheme_root / "C",
        )
        holder: dict[str, Any] = {}

        def run_assembler(_spec: ModelSpec) -> dict[str, Any]:
            c_spec.out_dir.mkdir(parents=True, exist_ok=True)
            try:
                driver = driver_factory()
            except BrowserUnavailable as exc:
                return {"skipped": True, "skip_reason": exc.message}
            try:
                try:
                    model = model_factory(c_spec)
                except BrowserUserError as exc:
                    return {"skipped": False, "manifest": None, "error": exc.to_dict()}
                holder["model"] = model
                manifest = run_browser_session(
                    driver,
                    model,
                    c_spec.out_dir,
                    live_url=live_url,
                    allowed_prefixes=allowed_prefixes,
                    max_steps=c_spec.max_steps,
                    model_name=c_spec.model,
                )
                return {"skipped": False, "manifest": manifest, "error": None}
            finally:
                driver.close()

        try:
            c_result = run_parallel_ordered(
                [c_spec], run_assembler, max_workers=1, timeout=config.assembler_timeout_seconds
            )[0]
        except AssemblerLayerError as exc:
            raise SchemeError("action", f"assembler session failed: {exc}", source="assembler") from exc
        if c_result.get("skipped"):
            return mark_skipped(str(c_result.get("skip_reason") or "browser unavailable"))
        c_manifest = c_result.get("manifest")
        report["assembler"] = _session_entry(
            name="C",
            strategy=c_spec.strategy,
            knows_task=c_spec.knows_task,
            spec_dir=c_spec.out_dir,
            out_dir=out_dir,
            manifest=c_manifest,
            error=c_result.get("error"),
        )
        report["total_steps"] += int(report["assembler"].get("steps") or 0)
        if c_manifest is None:
            err = c_result.get("error") or {}
            raise SchemeError(
                str(err.get("class") or "action"),
                f"assembler model failed: {err.get('message') or 'unknown'}",
                source=str(err.get("source") or "assembler"),
            )
        if not c_manifest.get("ok"):
            err = c_manifest.get("error") if isinstance(c_manifest.get("error"), dict) else {}
            raise SchemeError(
                str(err.get("class") or "action"),
                f"assembler session failed: {err.get('message') or c_manifest.get('stopped_reason')}",
                source=str(err.get("source") or "assembler"),
            )

        c_summary = summarize_session(c_spec.out_dir, c_manifest)
        prompt = consolidation_prompt(
            task_text=task,
            a_summary=summaries.get("A"),
            b_summary=summaries.get("B"),
            c_summary=c_summary,
            min_evidence_steps=config.confirmation.min_evidence_steps,
        )
        model = holder.get("model")
        if model is None:
            raise SchemeError("action", "assembler model instance missing", source="assembler")
        try:
            raw = model.finalize(prompt)
        except BrowserUserError as exc:
            raise SchemeError(exc.error_class, exc.message, source=exc.source) from exc
        parsed = parse_assembler_verdict(raw)
        evidence_steps = len(c_manifest.get("evidence") or [])
        applied = apply_confirmation_rules(
            parsed, evidence_steps=evidence_steps, confirmation=config.confirmation
        )
        report["confirmed"] = applied["confirmed"]
        report["unconfirmed"] = applied["unconfirmed"]
        report["rationale"] = applied["rationale"]
        report["demoted"] = applied["demoted"]
        report["findings"] = [
            confirmed_finding(idx, text)
            for idx, text in enumerate(applied["confirmed"], start=1)
        ]
        report["ok"] = True
        report["stopped_reason"] = "completed"
        return finish()
    except SchemeError as exc:
        report["ok"] = False
        report["stopped_reason"] = "error"
        report["error"] = exc.to_dict()
        report["confirmed"] = []
        report["findings"] = []
        return finish()
    except BrowserUserError as exc:
        report["ok"] = False
        report["stopped_reason"] = "error"
        report["error"] = exc.to_dict()
        report["confirmed"] = []
        report["findings"] = []
        return finish()
