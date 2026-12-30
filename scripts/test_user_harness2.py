#!/usr/bin/env python3
"""Test-user Harness² phase 1+2+3: parallel A|B sessions, verifier C, findings.

Phase 3: CONFIRMED-находки (verified_findings) публикуются в standalone
артефакт ``test-user-findings.json`` (схема ``test-user-findings/v1``) в
--out-dir, если ``test_user.harness2_abc.enabled: true`` и
``publish.write_findings: true`` (дефолт publish.write_findings=true; без
секции publish действует дефолт). Это НЕ запись в memory/published.json.
Формат: {schema, generated_at, base_url, task_source, findings: [{id, source,
kind, detail, evidence_steps, url, confirmed_by_C, first_seen_step}],
unconfirmed_count}; id — стабильный sha256-хеш от normalized kind+detail+url.
Запись атомарная (уникальный O_CREAT|O_EXCL|O_NOFOLLOW tmp + os.replace по
dir_fd); существующий findings-файл перед перезаписью читается bounded-read —
oversize/симлинк/не-регулярный → чистая ошибка, старый файл не затирается.

Включение в daily (пока НЕ подключено, только документация): выставить
``test_user.harness2_abc.enabled: true`` в fah.config.yml и добавить в
daily.yml шаг ``test_user_harness2`` ПОСЛЕ основного test-user шага
(workflow в этой фазе не меняется, пока enabled=false).

Test-user Harness² phase 1+2: parallel A|B sessions, verifier C, report v2.

Кандидат A («голый») — сессия БЕЗ знания задания: свободное исследование UI.
Кандидат B («знает задание») — та же браузерная сессия, но с начальным
заданием (целью из issue/файла). Обе сессии идут параллельно (threads через
assembler_layer.run_parallel_ordered) и переиспользуют драйвер/цикл
scripts/test_user_browser.py (run_browser_session, PlaywrightDriver,
NvidiaDecisionModel, BrowserDriver/DecisionModel) без копипасты.

Phase 2: ПОСЛЕ A|B последовательно запускается кандидат C (верификатор,
strategy=verify, knows_task=true, prompt_strategy=verify): его задача строится
из спорных мест находок A и B (расхождение kind/detail + все broken) и
исходного задания; вход C — обе трассы+находки A/B (bounded read). Находка
A/B CONFIRMED, если сессия C дала matching-находку (детерминированное
правило: normalized kind + normalized detail, normalize = lower + collapse
whitespace; без fuzzy) и у сессии C >= ``confirmation.min_evidence_steps``
evidence-шагов; иначе UNCONFIRMED.

Артефакты (--out-dir):
- ``testuser-harness2-report.json`` — отчёт (схема
  ``testuser-harness2-report/v2``): v1-поля candidates {A: {task, trace_path,
  findings[], metrics}, B: {...}}, config_snapshot, generated_at + phase 2:
  candidate_C {status, trace_path, findings[], metrics, disputed_spots_count,
  ...}, verified_findings[], unconfirmed_findings[];
- ``testuser-harness2-digest.md`` — краткий markdown-дайджест (включая
  секции verified/unconfirmed);
- ``A/``, ``B/`` и ``C/`` — полные артефакты сессий (trace, manifest, скриншоты).

Конфигурация — соседняя секция ``test_user.harness2_abc`` в fah.config.yml
(рядом с существующей ``test_user.harness2``, которую строго парсит
test_user_scheme.py; добавление ключей внутрь неё сломало бы схему A/B/C).
Все параметры (число сессий/кандидатов, модели, шаги, таймауты, base_url,
кандидат C, порог подтверждения) берутся из секции; в коде только
именованные дефолты-капы для bounded read/текста. Секции ``candidate_C`` и
``confirmation`` опциональны парой: без них — совместимый phase 1 режим
(A|B без C, candidate_C=null, verified/unconfirmed пусты).
Без ``enabled: true`` скрипт пишет noop-отчёт со status=disabled и выходит 0.

Fail-closed: task-file и config читаются bounded-read (limit+1, O_NOFOLLOW,
fstat S_ISREG) — oversize/symlink/не-регулярный файл дают чистую ошибку
(exit 2, без traceback). Секреты в артефакты не попадают (redact_obj).
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import re
import stat
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from assembler_layer import AssemblerLayerError, run_parallel_ordered  # noqa: E402
from model_chains import chains  # noqa: E402
from redact import redact  # noqa: E402
from repo_scope import canonical_repo  # noqa: E402
from test_user_browser import (  # noqa: E402
    MANIFEST_NAME,
    TRACE_NAME,
    BrowserUnavailable,
    BrowserUserError,
    DecisionModel,
    NvidiaDecisionModel,
    PlaywrightDriver,
    normalize_prefix,
    record_url,
    redact_obj,
    run_browser_session,
    scrub,
)
import test_user_task as tut  # noqa: E402

REPORT_SCHEMA = "testuser-harness2-report/v2"
REPORT_NAME = "testuser-harness2-report.json"
DIGEST_NAME = "testuser-harness2-digest.md"
FINDINGS_SCHEMA = "test-user-findings/v1"
FINDINGS_NAME = "test-user-findings.json"
DEFAULT_WRITE_FINDINGS = True
SECTION_PATH = ("test_user", "harness2_abc")
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "fah.config.yml"
ENV_CONFIG_PATH = "TEST_USER_HARNESS2_CONFIG"
ENV_ISSUE_REPO = "TEST_USER_HARNESS2_ISSUE_REPO"

CANDIDATE_NAMES = ("A", "B")
CANDIDATE_STRATEGIES = ("explore", "goal")
VERIFIER_NAME = "C"
VERIFIER_STRATEGY = "verify"
FINDING_KINDS = ("clear", "unclear", "broken", "note")

# Bounded reads (волна bounded reads, паттерн gitleaks_scan._read_regular_bytes):
# лимит+1, O_NOFOLLOW на открытии, S_ISREG по fstat, EFBIG при превышении.
# 1 MiB — как max_bytes по умолчанию в gitleaks_scan._read_regular_bytes
# (MAX_META_BYTES) и как MAX_CONFIG_BYTES/MAX_JSON_BYTES волны.
MAX_CONFIG_BYTES = 1024 * 1024
MAX_TRACE_BYTES = 1024 * 1024
MAX_TASK_BYTES = 65536  # как review_fix_run.MAX_TASK_BYTES (task input)
MAX_FINDINGS_BYTES = 1024 * 1024  # bounded-read существующего findings-файла

# Пределы текста в отчёте (защита от раздувания артефакта, не параметры схемы).
MAX_FINDING_CHARS = 400
MAX_ERROR_CHARS = 400
MAX_VERIFY_TASK_CHARS = 8000  # кап текста задания C (не параметр схемы)


class Harness2Error(ValueError):
    """Fail-closed ошибка phase 1; to_dict() совместим с manifest.error."""

    def __init__(self, error_class: str, message: str, *, source: str = "config") -> None:
        super().__init__(message)
        self.error_class = error_class
        self.source = source
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {
            "class": self.error_class,
            "source": self.source,
            "message": scrub(str(self.message))[:MAX_ERROR_CHARS],
        }


@dataclass(frozen=True)
class CandidateConfig:
    name: str
    strategy: str
    knows_task: bool
    max_steps: int
    model_route: str


@dataclass(frozen=True)
class ConfirmationConfig:
    min_evidence_steps: int


@dataclass(frozen=True)
class PublishConfig:
    write_findings: bool


@dataclass(frozen=True)
class Harness2Config:
    enabled: bool
    parallel: bool
    session_timeout_seconds: float
    base_url: str
    candidates: tuple[CandidateConfig, ...]
    candidate_c: CandidateConfig | None = None
    confirmation: ConfirmationConfig | None = None
    publish: PublishConfig = PublishConfig(write_findings=DEFAULT_WRITE_FINDINGS)


# ---------------------------------------------------------------------------
# Bounded file reads.
# ---------------------------------------------------------------------------


def read_bounded_bytes(path: str | Path, limit: int, *, what: str) -> bytes:
    """Прочитать обычный файл не больше ``limit`` байт (не более limit+1).

    Эталон — gitleaks_scan._read_regular_bytes: O_NOFOLLOW + S_ISREG по
    fstat (симлинк/каталог/FIFO → OSError), st_size > limit или рост после
    fstat → OSError(errno.EFBIG). Никакого чтения всего файла в память.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"not a regular file: {what}")
        if st.st_size > limit:
            raise OSError(errno.EFBIG, f"file is {st.st_size} bytes; limit is {limit}")
        chunks: list[bytes] = []
        total = 0
        while total <= limit:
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


# ---------------------------------------------------------------------------
# Config: fah.config.yml -> test_user.harness2_abc (fail-closed).
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _req_bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise Harness2Error(
            "action", f"{where}: expected bool, got {type(value).__name__}", source="config"
        )
    return value


def _req_int(value: Any, where: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise Harness2Error(
            "action", f"{where}: expected int, got {type(value).__name__}", source="config"
        )
    if value < minimum:
        raise Harness2Error(
            "action", f"{where}: must be >= {minimum}, got {value}", source="config"
        )
    return value


def _req_positive_number(value: Any, where: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise Harness2Error(
            "action", f"{where}: expected finite number > 0, got {value!r}", source="config"
        )
    return float(value)


def _req_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Harness2Error(
            "action", f"{where}: expected non-empty string", source="config"
        )
    return value.strip()


def _req_obj(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise Harness2Error("action", f"{where}: expected mapping", source="config")
    return value


def _check_keys(
    mapping: Mapping[str, Any],
    *,
    required: set[str],
    where: str,
    optional: set[str] | None = None,
) -> None:
    missing = sorted(required - set(mapping))
    if missing:
        raise Harness2Error(
            "action", f"{where}: missing keys: {', '.join(missing)}", source="config"
        )
    allowed = required | (optional or set())
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise Harness2Error(
            "action", f"{where}: unknown keys: {', '.join(unknown)}", source="config"
        )


def normalize_base_url(value: Any, where: str, *, source: str = "config") -> str:
    """Валидировать base_url (https) и вернуть канонический префикс с «/»."""
    raw = value.strip() if isinstance(value, str) else ""
    if not raw:
        raise Harness2Error(
            "action", f"{where}: expected non-empty https URL", source=source
        )
    try:
        return normalize_prefix(raw)
    except BrowserUserError as exc:
        raise Harness2Error(
            "action", f"{where}: invalid base_url ({scrub(str(exc))})", source=source
        ) from exc


def _parse_candidates(raw: Any) -> tuple[CandidateConfig, ...]:
    where = "test_user.harness2_abc.candidates"
    if not isinstance(raw, list) or len(raw) != len(CANDIDATE_NAMES):
        raise Harness2Error(
            "action", f"{where}: expected list of {len(CANDIDATE_NAMES)} (A, B)", source="config"
        )
    specs: list[CandidateConfig] = []
    for idx, item in enumerate(raw):
        item_where = f"{where}[{idx}]"
        obj = _req_obj(item, item_where)
        _check_keys(
            obj,
            required={"name", "strategy", "knows_task", "max_steps", "model_route"},
            where=item_where,
        )
        name = _req_str(obj["name"], f"{item_where}.name")
        if name not in CANDIDATE_NAMES:
            raise Harness2Error(
                "action",
                f"{item_where}.name: must be one of {CANDIDATE_NAMES}, got {name!r}",
                source="config",
            )
        strategy = _req_str(obj["strategy"], f"{item_where}.strategy")
        if strategy not in CANDIDATE_STRATEGIES:
            raise Harness2Error(
                "action",
                f"{item_where}.strategy: must be one of {CANDIDATE_STRATEGIES}, got {strategy!r}",
                source="config",
            )
        knows_task = _req_bool(obj["knows_task"], f"{item_where}.knows_task")
        if strategy == "explore" and knows_task:
            raise Harness2Error(
                "action", f"{item_where}: strategy 'explore' must have knows_task=false",
                source="config",
            )
        if strategy == "goal" and not knows_task:
            raise Harness2Error(
                "action", f"{item_where}: strategy 'goal' must have knows_task=true",
                source="config",
            )
        specs.append(
            CandidateConfig(
                name=name,
                strategy=strategy,
                knows_task=knows_task,
                max_steps=_req_int(obj["max_steps"], f"{item_where}.max_steps", minimum=2),
                model_route=_req_str(obj["model_route"], f"{item_where}.model_route"),
            )
        )
    specs.sort(key=lambda spec: spec.name)
    if tuple(spec.name for spec in specs) != CANDIDATE_NAMES:
        raise Harness2Error(
            "action", f"{where}: names must be unique A and B", source="config"
        )
    if specs[0].strategy == specs[1].strategy:
        raise Harness2Error(
            "action", f"{where}: strategies must differ", source="config"
        )
    return tuple(specs)


def _parse_verifier(raw: Any) -> CandidateConfig:
    """Разбор test_user.harness2_abc.candidate_C (verify, knows_task=true)."""
    where = "test_user.harness2_abc.candidate_C"
    obj = _req_obj(raw, where)
    _check_keys(
        obj,
        required={"name", "strategy", "knows_task", "max_steps", "model_route"},
        where=where,
    )
    name = _req_str(obj["name"], f"{where}.name")
    if name != VERIFIER_NAME:
        raise Harness2Error(
            "action", f"{where}.name: must be {VERIFIER_NAME!r}, got {name!r}", source="config"
        )
    strategy = _req_str(obj["strategy"], f"{where}.strategy")
    if strategy != VERIFIER_STRATEGY:
        raise Harness2Error(
            "action",
            f"{where}.strategy: must be {VERIFIER_STRATEGY!r}, got {strategy!r}",
            source="config",
        )
    knows_task = _req_bool(obj["knows_task"], f"{where}.knows_task")
    if not knows_task:
        raise Harness2Error(
            "action", f"{where}: strategy 'verify' must have knows_task=true", source="config"
        )
    return CandidateConfig(
        name=name,
        strategy=strategy,
        knows_task=knows_task,
        max_steps=_req_int(obj["max_steps"], f"{where}.max_steps", minimum=2),
        model_route=_req_str(obj["model_route"], f"{where}.model_route"),
    )


def _parse_confirmation(raw: Any) -> ConfirmationConfig:
    """Разбор test_user.harness2_abc.confirmation (min_evidence_steps >= 0)."""
    where = "test_user.harness2_abc.confirmation"
    obj = _req_obj(raw, where)
    _check_keys(obj, required={"min_evidence_steps"}, where=where)
    return ConfirmationConfig(
        min_evidence_steps=_req_int(
            obj["min_evidence_steps"], f"{where}.min_evidence_steps", minimum=0
        )
    )


def _parse_publish(raw: Any) -> PublishConfig:
    """Разбор test_user.harness2_abc.publish (write_findings: bool)."""
    where = "test_user.harness2_abc.publish"
    obj = _req_obj(raw, where)
    _check_keys(obj, required={"write_findings"}, where=where)
    return PublishConfig(
        write_findings=_req_bool(obj["write_findings"], f"{where}.write_findings")
    )


def parse_section(section: Any) -> Harness2Config:
    """Строгий разбор секции test_user.harness2_abc (fail-closed).

    Phase 1 ключи обязательны; phase 2 ключи ``candidate_C`` и ``confirmation``
    опциональны, но только парой (иначе fail-closed — неполная phase 2).
    Phase 3 ключ ``publish`` опционален (отсутствует → write_findings=true).
    """
    where = "test_user.harness2_abc"
    obj = _req_obj(section, where)
    required = {"enabled", "parallel", "session_timeout_seconds", "base_url", "candidates"}
    optional = {"candidate_C", "confirmation", "publish"}
    _check_keys(obj, required=required, where=where, optional=optional)
    has_c = "candidate_C" in obj
    has_conf = "confirmation" in obj
    if has_c != has_conf:
        missing = "confirmation" if has_c else "candidate_C"
        raise Harness2Error(
            "action",
            f"{where}: phase 2 keys candidate_C and confirmation must be provided together "
            f"(missing {missing})",
            source="config",
        )
    return Harness2Config(
        enabled=_req_bool(obj["enabled"], f"{where}.enabled"),
        parallel=_req_bool(obj["parallel"], f"{where}.parallel"),
        session_timeout_seconds=_req_positive_number(
            obj["session_timeout_seconds"], f"{where}.session_timeout_seconds"
        ),
        base_url=normalize_base_url(obj["base_url"], f"{where}.base_url"),
        candidates=_parse_candidates(obj["candidates"]),
        candidate_c=_parse_verifier(obj["candidate_C"]) if has_c else None,
        confirmation=_parse_confirmation(obj["confirmation"]) if has_conf else None,
        publish=(
            _parse_publish(obj["publish"]) if "publish" in obj else PublishConfig(
                write_findings=DEFAULT_WRITE_FINDINGS
            )
        ),
    )


def load_config(
    path: str | Path | None = None, *, env: Mapping[str, str] | None = None
) -> Harness2Config | None:
    """Прочитать секцию test_user.harness2_abc; None = секции нет (выкл).

    Мусор в секции/битый YAML/oversize/симлинк — Harness2Error (fail-closed).
    """
    env_map = os.environ if env is None else env
    raw_path: str | Path = (
        path
        if path is not None
        else (str(env_map.get(ENV_CONFIG_PATH, "") or "").strip() or DEFAULT_CONFIG_PATH)
    )
    config_path = Path(raw_path)
    try:
        raw = read_bounded_bytes(config_path, MAX_CONFIG_BYTES, what="config")
    except OSError as exc:
        raise Harness2Error(
            "action", f"cannot read config {config_path}: {exc}", source="config"
        ) from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Harness2Error(
            "action", f"config {config_path} is not valid UTF-8: {exc}", source="config"
        ) from exc
    try:
        import yaml
    except Exception as exc:  # noqa: BLE001
        raise Harness2Error(
            "action", f"PyYAML is required to read {config_path}: {exc}", source="config"
        ) from exc
    try:
        document = yaml.safe_load(text)
    except Exception as exc:  # noqa: BLE001
        raise Harness2Error(
            "action", f"invalid YAML in {config_path}: {exc}", source="config"
        ) from exc
    if document is None:
        document = {}
    if not isinstance(document, dict):
        raise Harness2Error(
            "action", f"{config_path}: top-level must be a mapping", source="config"
        )
    test_user = document.get(SECTION_PATH[0])
    if test_user is None:
        return None
    if not isinstance(test_user, dict):
        raise Harness2Error("action", "test_user section must be a mapping", source="config")
    section = test_user.get(SECTION_PATH[1])
    if section is None:
        return None
    return parse_section(section)


def resolve_model_route(route_name: str) -> str:
    """Маршрут из scripts/model_chain*.json -> id модели (fail-closed)."""
    for _path, chain in chains():
        for route in chain:
            if not isinstance(route, dict) or route.get("name") != route_name:
                continue
            model = str(route.get("model") or "").strip()
            if not model:
                raise Harness2Error(
                    "action", f"model route {route_name!r} has no model", source="config"
                )
            return model
    raise Harness2Error(
        "action", f"model route not found in model_chain*.json: {route_name!r}", source="config"
    )


def config_snapshot(
    config: Harness2Config | None, resolved: Mapping[str, str] | None = None
) -> dict[str, Any] | None:
    if config is None:
        return None
    resolved = resolved or {}
    snapshot: dict[str, Any] = {
        "enabled": config.enabled,
        "parallel": config.parallel,
        "session_timeout_seconds": config.session_timeout_seconds,
        "base_url": config.base_url,
        "candidates": [
            {
                "name": spec.name,
                "strategy": spec.strategy,
                "knows_task": spec.knows_task,
                "max_steps": spec.max_steps,
                "model_route": spec.model_route,
                "model": resolved.get(spec.name, ""),
            }
            for spec in config.candidates
        ],
    }
    if config.candidate_c is not None:
        spec = config.candidate_c
        snapshot["candidate_C"] = {
            "name": spec.name,
            "strategy": spec.strategy,
            "knows_task": spec.knows_task,
            "max_steps": spec.max_steps,
            "model_route": spec.model_route,
            "model": resolved.get(spec.name, ""),
        }
    if config.confirmation is not None:
        snapshot["confirmation"] = {
            "min_evidence_steps": config.confirmation.min_evidence_steps
        }
    snapshot["publish"] = {"write_findings": config.publish.write_findings}
    return snapshot


# ---------------------------------------------------------------------------
# Task inputs: --task-file (bounded) / --issue (existing fetch_issue).
# ---------------------------------------------------------------------------


def read_task_file(path: str | Path) -> str:
    try:
        raw = read_bounded_bytes(path, MAX_TASK_BYTES, what="task file")
    except OSError as exc:
        raise Harness2Error(
            "action", f"cannot read task file {Path(path).name}: {exc}", source="arg"
        ) from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Harness2Error(
            "action", f"task file is not valid UTF-8: {exc}", source="arg"
        ) from exc
    text = text.strip()
    if not text:
        raise Harness2Error("action", "task file is empty", source="arg")
    return text


def issue_task_text(issue_number: int, *, env: Mapping[str, str] | None = None) -> str:
    env_map = os.environ if env is None else env
    token = str(env_map.get("GH_TOKEN", "") or "").strip()
    if not token:
        raise Harness2Error("action", "--issue requires GH_TOKEN", source="arg")
    repo_override = str(env_map.get(ENV_ISSUE_REPO, "") or "").strip()
    try:
        repo = repo_override or canonical_repo("core")
    except Exception as exc:  # noqa: BLE001
        raise Harness2Error(
            "action", f"cannot resolve issue repo: {scrub(str(exc))}", source="config"
        ) from exc
    try:
        issue = tut.fetch_issue(repo, int(issue_number), token)
    except Exception as exc:  # noqa: BLE001 — сеть/HTTP/токен: чистый отказ
        raise Harness2Error(
            "transport",
            f"cannot fetch issue {issue_number}: {scrub(f'{type(exc).__name__}: {exc}')[:200]}",
            source="issue",
        ) from exc
    if not isinstance(issue, Mapping):
        raise Harness2Error(
            "action", f"issue {issue_number} response is not an object", source="issue"
        )
    text = tut.issue_task_text(issue)
    if not text.strip():
        raise Harness2Error(
            "action", f"issue {issue_number} has no title/body", source="issue"
        )
    return text.strip()


# ---------------------------------------------------------------------------
# Findings / metrics from session trace.
# ---------------------------------------------------------------------------

_UNCLEAR_MARKERS = ("непонятно", "неясно", "не ясно", "неудобно", "unclear", "confus")
_BROKEN_MARKERS = ("сломано", "сломана", "не работает", "ошибк", "битый", "broken")
_CLEAR_MARKERS = ("понятно", "работает", "удобно", "ясно", "clear")


def classify_reason(text: str) -> str:
    """Грубая машинная категория наблюдения: unclear/broken/clear/note."""
    low = text.lower()
    if any(marker in low for marker in _UNCLEAR_MARKERS):
        return "unclear"
    if any(marker in low for marker in _BROKEN_MARKERS) or re.search(r"\b(fail|failed|error)\b", low):
        return "broken"
    if any(marker in low for marker in _CLEAR_MARKERS) or re.search(r"\b(works|ok)\b", low):
        return "clear"
    return "note"


def _read_trace_records(candidate_dir: Path) -> list[dict[str, Any]]:
    trace_path = candidate_dir / TRACE_NAME
    try:
        raw = read_bounded_bytes(trace_path, MAX_TRACE_BYTES, what="trace")
        text = raw.decode("utf-8", "replace")
    except OSError:
        return []
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def collect_findings(
    records: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Находки сессии из трассы: ошибки шагов + reason'ы модели (с категорией)."""
    findings: list[dict[str, Any]] = []
    for rec in records:
        step = rec.get("step")
        action = rec.get("action")
        target = scrub(str(rec.get("target") or ""))[:200]
        observation = rec.get("observation") if isinstance(rec.get("observation"), dict) else {}
        url = record_url(str(observation.get("url") or "")) if observation else ""
        if rec.get("result") != "ok":
            error = rec.get("error") if isinstance(rec.get("error"), dict) else {}
            message = scrub(str(error.get("message") or "шаг завершился ошибкой"))
            findings.append(
                {
                    "kind": "broken",
                    "text": message[:MAX_FINDING_CHARS],
                    "step": step,
                    "action": action,
                    "target": target,
                    "url": url,
                    "error_class": error.get("class"),
                    "source": error.get("source"),
                }
            )
            continue
        reason = scrub(str(rec.get("reason") or "")).strip()
        if not reason:
            continue
        # Бутстрап сессии (стартовый goto) — не наблюдение пользователя.
        if action == "goto" and step == 0 and reason == "session start":
            continue
        findings.append(
            {
                "kind": classify_reason(reason),
                "text": reason[:MAX_FINDING_CHARS],
                "step": step,
                "action": action,
                "target": target,
                "url": url,
            }
        )
    if isinstance(manifest, Mapping):
        error = manifest.get("error")
        if isinstance(error, Mapping) and not any(f.get("kind") == "broken" for f in findings):
            message = scrub(str(error.get("message") or "ошибка сессии"))
            findings.append(
                {
                    "kind": "broken",
                    "text": message[:MAX_FINDING_CHARS],
                    "step": None,
                    "action": None,
                    "target": "",
                    "url": "",
                    "error_class": error.get("class"),
                    "source": error.get("source"),
                }
            )
    return findings


# ---------------------------------------------------------------------------
# Phase 2: bounded trace read, спорные места, подтверждение находок C.
# ---------------------------------------------------------------------------


def read_trace_bounded(path: str | Path, *, what: str = "trace") -> list[dict[str, Any]]:
    """Bounded-чтение трассы (JSONL) для контекста C.

    Отсутствующий файл (кандидат пропущен/не запускался) → пустой список.
    Oversize/симлинк/не-регулярный/нечитаемый файл → Harness2Error (clean error).
    """
    p = Path(path)
    try:
        raw = read_bounded_bytes(p, MAX_TRACE_BYTES, what=what)
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise Harness2Error(
            "action", f"cannot read {what} {p.name}: {exc}", source="trace"
        ) from exc
    text = raw.decode("utf-8", "replace")
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def normalize_key_part(value: Any) -> str:
    """Детерминированная нормализация: lower + collapse whitespace."""
    return " ".join(str(value or "").lower().split())


def finding_key(finding: Mapping[str, Any]) -> tuple[str, str]:
    """Ключ соответствия находок: (normalized kind, normalized detail)."""
    return (
        normalize_key_part(finding.get("kind")),
        normalize_key_part(finding.get("text")),
    )


def compute_disputed_spots(
    a_findings: Sequence[Mapping[str, Any]],
    b_findings: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Спорные места A|B (детерминированно, без fuzzy).

    Находка спорная, если (а) её нормализованный kind == "broken" (все broken),
    или (б) её нормализованный ключ (kind, detail) отсутствует в находках
    другого кандидата (расхождение kind и/или detail). Порядок: сначала
    находки A, затем B; дубли по ключу схлопываются с объединением sources.
    """
    keys_by_source = {
        "A": {finding_key(f) for f in a_findings if finding_key(f)[1]},
        "B": {finding_key(f) for f in b_findings if finding_key(f)[1]},
    }
    spots: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    for source, findings in (("A", a_findings), ("B", b_findings)):
        other_keys = keys_by_source["B" if source == "A" else "A"]
        for finding in findings:
            key = finding_key(finding)
            kind, _detail = key
            if not key[1]:
                continue
            if not (kind == "broken" or key not in other_keys):
                continue
            if key not in spots:
                spots[key] = {
                    "kind": kind,
                    "detail": scrub(str(finding.get("text") or ""))[:MAX_FINDING_CHARS],
                    "sources": [],
                }
                order.append(key)
            if source not in spots[key]["sources"]:
                spots[key]["sources"].append(source)
    return [spots[key] for key in order]


def load_candidate_traces(
    out_dir: Path, candidates_report: Mapping[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """Bounded-чтение трасс A и B для контекста C (oversize → Harness2Error)."""
    traces: dict[str, list[dict[str, Any]]] = {}
    for name in CANDIDATE_NAMES:
        entry = candidates_report.get(name)
        trace_rel = entry.get("trace_path") if isinstance(entry, Mapping) else None
        if not trace_rel:
            traces[name] = []
            continue
        traces[name] = read_trace_bounded(
            Path(out_dir) / str(trace_rel), what=f"trace {name}"
        )
    return traces


def build_verifier_context(
    *,
    disputed_spots: Sequence[Mapping[str, Any]],
    traces: Mapping[str, Sequence[Mapping[str, Any]]],
    candidates_report: Mapping[str, Any],
) -> str:
    """Контекст C: спорные места + bounded-трассы и находки A|B (без fuzzy)."""
    lines: list[str] = []
    lines.append(
        "Спорные места находок кандидатов A и B "
        "(проверь каждое собственным действием и зафиксируй результат в reason):"
    )
    if disputed_spots:
        for spot in disputed_spots:
            sources = ",".join(str(s) for s in (spot.get("sources") or []))
            lines.append(
                f"- [{spot.get('kind')}] {spot.get('detail')} (кандидат: {sources})"
            )
    else:
        lines.append("- спорных мест нет")
    lines.append("")
    lines.append("Трассы кандидатов A и B (bounded read):")
    for name in CANDIDATE_NAMES:
        records = list(traces.get(name) or [])
        lines.append(f"Кандидат {name}: записей трассы {len(records)}")
        for rec in records:
            step = rec.get("step")
            action = scrub(str(rec.get("action") or ""))
            target = scrub(str(rec.get("target") or ""))[:200]
            reason = scrub(str(rec.get("reason") or ""))[:MAX_FINDING_CHARS]
            line = f"  шаг {step}: {action} {target} — {reason}"
            if rec.get("result") != "ok":
                line += f" (ошибка: {rec.get('result')})"
            lines.append(line)
    lines.append("")
    lines.append("Находки кандидатов A и B:")
    for name in CANDIDATE_NAMES:
        entry = candidates_report.get(name)
        findings = entry.get("findings") if isinstance(entry, Mapping) else None
        if not findings:
            lines.append(f"- {name}: находок нет")
            continue
        for finding in findings:
            lines.append(
                f"- {name} [{finding.get('kind')}]: {finding.get('text')}"
            )
    text = "\n".join(lines).strip()
    if len(text) > MAX_VERIFY_TASK_CHARS:
        return text[: MAX_VERIFY_TASK_CHARS - 1] + "…"
    return text


def build_verifier_task(
    original_task: str,
    *,
    disputed_spots: Sequence[Mapping[str, Any]],
    traces: Mapping[str, Sequence[Mapping[str, Any]]],
    candidates_report: Mapping[str, Any],
) -> str:
    """Задача сессии C: исходное задание + спорные места + трассы/находки A|B."""
    context = build_verifier_context(
        disputed_spots=disputed_spots,
        traces=traces,
        candidates_report=candidates_report,
    )
    text = ((original_task or "").strip() + "\n\n" + context).strip()
    if len(text) > MAX_VERIFY_TASK_CHARS:
        return text[: MAX_VERIFY_TASK_CHARS - 1] + "…"
    return text


def _call_model_factory(
    make_model: Callable[..., DecisionModel],
    spec: CandidateConfig,
    task: str | None,
    model: str,
    prefixes: Sequence[str],
    timeout: float,
    context: str,
) -> DecisionModel:
    """Вызвать фабрику модели; context передаётся, если фабрика его принимает."""
    import inspect

    try:
        params = inspect.signature(make_model).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_context = "context" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_context:
        return make_model(spec, task, model, prefixes, timeout, context=context)
    return make_model(spec, task, model, prefixes, timeout)


def aggregate_confirmation(
    candidates_report: Mapping[str, Any],
    candidate_c: Mapping[str, Any] | None,
    *,
    min_evidence_steps: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """CONFIRMED/UNCONFIRMED находки A и B по сессии C.

    Правило (детерминированное, без fuzzy):
    - находка A/B CONFIRMED, если в находках сессии C есть matching-находка
      (normalized kind == и normalized detail ==; normalize = lower + collapse
      whitespace) И у сессии C >= min_evidence_steps evidence-шагов;
    - иначе UNCONFIRMED. Без сессии C (None) агрегация не выполняется.
    """
    if candidate_c is None:
        return [], []
    c_findings = candidate_c.get("findings")
    c_keys = {
        finding_key(f)
        for f in (c_findings if isinstance(c_findings, list) else [])
        if isinstance(f, Mapping) and finding_key(f)[1]
    }
    metrics = candidate_c.get("metrics") if isinstance(candidate_c.get("metrics"), Mapping) else {}
    evidence_steps = int(metrics.get("evidence_steps") or 0)
    enough_evidence = evidence_steps >= min_evidence_steps
    verified: list[dict[str, Any]] = []
    unconfirmed: list[dict[str, Any]] = []
    for source in CANDIDATE_NAMES:
        entry = candidates_report.get(source)
        findings = entry.get("findings") if isinstance(entry, Mapping) else None
        for finding in findings if isinstance(findings, list) else []:
            if not isinstance(finding, Mapping):
                continue
            key = finding_key(finding)
            matched = bool(key[1]) and key in c_keys
            confirmed = bool(matched and enough_evidence)
            item = {
                "source": source,
                "kind": key[0],
                "detail": scrub(str(finding.get("text") or ""))[:MAX_FINDING_CHARS],
                "evidence_steps": evidence_steps,
                "confirmed_by_C": confirmed,
                "matched_by_C": matched,
                "step": finding.get("step"),
                "url": finding.get("url"),
            }
            (verified if confirmed else unconfirmed).append(item)
    return verified, unconfirmed


# ---------------------------------------------------------------------------
# Phase 3: публикация confirmed-находок (test-user-findings.json).
# ---------------------------------------------------------------------------


def finding_fingerprint_id(kind: Any, detail: Any, url: Any) -> str:
    """Стабильный id находки: sha256 от normalized kind + detail + url."""
    material = "\x00".join(
        (normalize_key_part(kind), normalize_key_part(detail), normalize_key_part(url))
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def build_findings_document(report: Mapping[str, Any]) -> dict[str, Any]:
    """Собрать документ test-user-findings/v1 из v2-отчёта (confirmed only)."""
    verified = report.get("verified_findings")
    unconfirmed = report.get("unconfirmed_findings")
    verified_items = verified if isinstance(verified, list) else []
    unconfirmed_items = unconfirmed if isinstance(unconfirmed, list) else []
    findings: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in verified_items:
        if not isinstance(item, Mapping) or not item.get("confirmed_by_C"):
            continue
        normalized_detail = normalize_key_part(item.get("detail"))
        if not normalized_detail:
            continue
        url = scrub(str(item.get("url") or ""))
        finding_id = finding_fingerprint_id(item.get("kind"), normalized_detail, url)
        if finding_id in seen_ids:
            continue
        seen_ids.add(finding_id)
        findings.append(
            {
                "id": finding_id,
                "source": str(item.get("source") or ""),
                "kind": normalize_key_part(item.get("kind")),
                "detail": scrub(str(item.get("detail") or ""))[:MAX_FINDING_CHARS],
                "evidence_steps": int(item.get("evidence_steps") or 0),
                "url": url,
                "confirmed_by_C": True,
                "first_seen_step": item.get("step"),
            }
        )
    return {
        "schema": FINDINGS_SCHEMA,
        "generated_at": _utc_now(),
        "base_url": report.get("base_url"),
        "task_source": report.get("task_source"),
        "findings": findings,
        "unconfirmed_count": len(unconfirmed_items),
    }


def _check_existing_findings(path: Path) -> None:
    """Bounded-read существующего findings-файла (oversize/symlink → ошибка)."""
    try:
        read_bounded_bytes(path, MAX_FINDINGS_BYTES, what="existing findings")
    except FileNotFoundError:
        return
    except OSError as exc:
        raise Harness2Error(
            "action",
            f"cannot read existing findings {path.name}: {exc}",
            source="findings",
        ) from exc


def write_findings_atomic(out_dir: Path, document: Mapping[str, Any]) -> Path:
    """Атомарная запись findings: уникальный O_EXCL|O_NOFOLLOW tmp + os.replace."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / FINDINGS_NAME
    _check_existing_findings(target)
    safe = redact_obj(dict(document))
    data = (json.dumps(safe, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    try:
        dir_fd = os.open(out_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise Harness2Error(
            "action", f"cannot open out-dir for findings: {exc}", source="findings"
        ) from exc
    tmp_name = f".{FINDINGS_NAME}.tmp-{os.getpid()}-{uuid.uuid4().hex[:12]}"
    try:
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644,
            dir_fd=dir_fd,
        )
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("short write")
                view = view[written:]
        finally:
            os.close(fd)
        os.replace(tmp_name, target.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except OSError as exc:
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise Harness2Error(
            "action", f"cannot write findings to {out_dir}: {exc}", source="findings"
        ) from exc
    finally:
        os.close(dir_fd)
    return target


# ---------------------------------------------------------------------------
# Параллельный запуск A|B (reuse test_user_browser.run_browser_session).
# ---------------------------------------------------------------------------


def _default_model_factory(
    spec: CandidateConfig,
    task: str | None,
    model: str,
    prefixes: Sequence[str],
    timeout: float,
    context: str = "",
) -> DecisionModel:
    return NvidiaDecisionModel(
        os.environ.get("NVIDIA_API_KEY", ""),
        model=model,
        timeout=timeout,
        stream=True,
        allowed_prefixes=list(prefixes),
        prompt_strategy=spec.strategy,
        task_text=task if spec.knows_task else None,
        context=context,
    )


def _error_dict(error_class: str, message: str, source: str) -> dict[str, str]:
    return {
        "class": error_class,
        "source": source,
        "message": scrub(str(message))[:MAX_ERROR_CHARS],
    }


def _candidate_entry(
    *,
    spec: CandidateConfig,
    task_text: str | None,
    result: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    candidate_dir = out_dir / spec.name
    trace_file = candidate_dir / TRACE_NAME
    trace_rel = f"{spec.name}/{TRACE_NAME}" if trace_file.exists() else None
    if result.get("skipped"):
        reason = scrub(str(result.get("skip_reason") or "browser unavailable"))
        return {
            "task": None,
            "strategy": spec.strategy,
            "knows_task": spec.knows_task,
            "status": "skipped",
            "trace_path": None,
            "findings": [],
            "metrics": {
                "ok": False,
                "skipped": True,
                "skip_reason": reason[:MAX_ERROR_CHARS],
                "stopped_reason": "skipped",
                "steps": 0,
                "evidence_steps": 0,
                "screenshots": 0,
                "actions_seen": {},
                "duration_seconds": round(float(result.get("duration_seconds") or 0.0), 3),
                "error": None,
            },
            "error": None,
        }
    manifest = result.get("manifest")
    records = _read_trace_records(candidate_dir)
    error = result.get("error")
    if error is None and isinstance(manifest, Mapping):
        error = manifest.get("error")
    if isinstance(error, Mapping):
        error = {
            "class": str(error.get("class") or "action"),
            "source": str(error.get("source") or "executor"),
            "message": scrub(str(error.get("message") or ""))[:MAX_ERROR_CHARS],
        }
    else:
        error = None
    findings = collect_findings(records, manifest if isinstance(manifest, Mapping) else None)
    if not records and error is not None and not any(f.get("kind") == "broken" for f in findings):
        findings.append(
            {
                "kind": "broken",
                "text": error["message"] or "ошибка сеанса",
                "step": None,
                "action": None,
                "target": "",
                "url": "",
                "error_class": error["class"],
                "source": error["source"],
            }
        )
    screenshots = sum(1 for rec in records if rec.get("screenshot"))
    manifest_map = manifest if isinstance(manifest, Mapping) else {}
    evidence = manifest_map.get("evidence") if isinstance(manifest_map.get("evidence"), list) else []
    ok = bool(manifest_map.get("ok")) if manifest_map else False
    status = "ok" if ok else "error"
    if manifest is None and error is None:
        error = _error_dict("action", "session produced no result", "executor")
    return {
        "task": (task_text if spec.knows_task else None),
        "strategy": spec.strategy,
        "knows_task": spec.knows_task,
        "status": status,
        "trace_path": trace_rel,
        "findings": findings,
        "metrics": {
            "ok": ok,
            "skipped": False,
            "stopped_reason": str(manifest_map.get("stopped_reason") or ("error" if error else "unknown")),
            "steps": int(manifest_map.get("steps") or 0),
            "evidence_steps": len(evidence),
            "screenshots": screenshots,
            "actions_seen": dict(manifest_map.get("actions_seen") or {})
            if isinstance(manifest_map.get("actions_seen"), Mapping)
            else {},
            "duration_seconds": round(float(result.get("duration_seconds") or 0.0), 3),
            "error": error,
        },
        "error": error,
    }


def run_harness2(
    *,
    config: Harness2Config,
    base_url: str,
    task_text: str,
    out_dir: Path,
    task_source: str | None = None,
    driver_factory: Callable[[], Any] | None = None,
    model_factory: Callable[..., DecisionModel] | None = None,
) -> dict[str, Any]:
    """Запустить A и B (параллельно при config.parallel), затем C и записать отчёт."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = normalize_prefix(base_url)
    prefixes = [base_url]
    all_specs = list(config.candidates)
    if config.candidate_c is not None:
        all_specs.append(config.candidate_c)
    resolved = {spec.name: resolve_model_route(spec.model_route) for spec in all_specs}
    make_driver = driver_factory or PlaywrightDriver
    make_model = model_factory or _default_model_factory
    task = (task_text or "").strip()
    if any(spec.knows_task for spec in all_specs) and not task:
        raise Harness2Error(
            "action", "candidate B knows_task=true requires initial task text", source="config"
        )

    def run_candidate(spec: CandidateConfig, *, context: str = "") -> dict[str, Any]:
        cand_dir = out_dir / spec.name
        cand_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        try:
            driver = make_driver()
        except BrowserUnavailable as exc:
            return {
                "skipped": True,
                "skip_reason": exc.message,
                "duration_seconds": time.monotonic() - started,
            }
        except BrowserUserError as exc:
            return {
                "skipped": False,
                "manifest": None,
                "error": exc.to_dict(),
                "duration_seconds": time.monotonic() - started,
            }
        try:
            model = _call_model_factory(
                make_model,
                spec,
                task if spec.knows_task else None,
                resolved[spec.name],
                prefixes,
                config.session_timeout_seconds,
                context,
            )
            manifest = run_browser_session(
                driver,
                model,
                cand_dir,
                live_url=base_url,
                allowed_prefixes=prefixes,
                max_steps=spec.max_steps,
                model_name=resolved[spec.name],
            )
            return {
                "skipped": False,
                "manifest": manifest,
                "error": None,
                "duration_seconds": time.monotonic() - started,
            }
        except BrowserUserError as exc:
            return {
                "skipped": False,
                "manifest": None,
                "error": exc.to_dict(),
                "duration_seconds": time.monotonic() - started,
            }
        except Exception as exc:  # noqa: BLE001 — неожиданное не маскируем traceback'ом
            return {
                "skipped": False,
                "manifest": None,
                "error": _error_dict(
                    "action",
                    f"unexpected executor error: {type(exc).__name__}: {exc}",
                    "executor",
                ),
                "duration_seconds": time.monotonic() - started,
            }
        finally:
            try:
                driver.close()
            except Exception:  # noqa: BLE001
                pass

    specs = list(config.candidates)
    started_at = _utc_now()
    raw_results: list[dict[str, Any]] | None = None
    error: dict[str, str] | None = None
    try:
        if config.parallel:
            raw_results = run_parallel_ordered(
                specs,
                run_candidate,
                max_workers=len(specs),
                timeout=config.session_timeout_seconds,
            )
        else:
            raw_results = [run_candidate(spec) for spec in specs]
    except AssemblerLayerError as exc:
        error = _error_dict("action", f"candidates failed: {exc}", "harness2")

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_at": _utc_now(),
        "started_at": started_at,
        "enabled": True,
        "disabled": False,
        "ok": False,
        "status": "error",
        "base_url": base_url,
        "task_source": task_source,
        "task_chars": len(task),
        "config_snapshot": config_snapshot(config, resolved),
        "candidates": {},
        "candidate_C": None,
        "disputed_spots": [],
        "verified_findings": [],
        "unconfirmed_findings": [],
        "error": error,
    }
    if error is None and raw_results is not None:
        for spec, result in zip(specs, raw_results, strict=True):
            report["candidates"][spec.name] = _candidate_entry(
                spec=spec,
                task_text=task,
                result=result,
                out_dir=out_dir,
            )
        # Phase 2: C запускается ПОСЛЕ A|B (последовательный шаг).
        if config.candidate_c is not None and config.confirmation is not None:
            traces = load_candidate_traces(out_dir, report["candidates"])
            disputed = compute_disputed_spots(
                report["candidates"].get("A", {}).get("findings") or [],
                report["candidates"].get("B", {}).get("findings") or [],
            )
            report["disputed_spots"] = disputed
            context = build_verifier_context(
                disputed_spots=disputed,
                traces=traces,
                candidates_report=report["candidates"],
            )
            c_spec = config.candidate_c
            c_result = run_candidate(c_spec, context=context)
            c_entry = _candidate_entry(
                spec=c_spec,
                task_text=task,
                result=c_result,
                out_dir=out_dir,
            )
            c_entry["disputed_spots_count"] = len(disputed)
            report["candidate_C"] = c_entry
            verified, unconfirmed = aggregate_confirmation(
                report["candidates"],
                c_entry,
                min_evidence_steps=config.confirmation.min_evidence_steps,
            )
            report["verified_findings"] = verified
            report["unconfirmed_findings"] = unconfirmed
        all_entries: dict[str, dict[str, Any]] = dict(report["candidates"])
        if isinstance(report.get("candidate_C"), dict):
            all_entries[VERIFIER_NAME] = report["candidate_C"]
        statuses = [entry["status"] for entry in all_entries.values()]
        if statuses and all(status == "skipped" for status in statuses):
            report["status"] = "skipped"
            report["ok"] = True
        elif statuses and all(status == "ok" for status in statuses):
            report["status"] = "completed"
            report["ok"] = True
        elif any(status == "ok" for status in statuses):
            report["status"] = "partial"
            report["ok"] = False
        else:
            report["status"] = "error"
            report["ok"] = False
        if not report["ok"] and report["error"] is None:
            failed = [
                f"{name}: {json.dumps(entry.get('error'), ensure_ascii=False)}"
                for name, entry in all_entries.items()
                if entry["status"] == "error"
            ]
            report["error"] = _error_dict(
                "action",
                "candidate session failed: " + "; ".join(failed),
                "harness2",
            )
    report["generated_at"] = _utc_now()
    findings_doc = build_findings_document(report) if config.publish.write_findings else None
    if findings_doc is not None:
        # Fail-closed до записи отчёта: битый существующий findings не затираем.
        _check_existing_findings(out_dir / FINDINGS_NAME)
    written = write_report(out_dir, report)
    if findings_doc is not None:
        write_findings_atomic(out_dir, findings_doc)
    return written


def build_disabled_report(
    config: Harness2Config | None, reason: str
) -> dict[str, Any]:
    return {
        "schema": REPORT_SCHEMA,
        "generated_at": _utc_now(),
        "enabled": False,
        "disabled": True,
        "ok": True,
        "status": "disabled",
        "reason": scrub(reason)[:MAX_ERROR_CHARS],
        "base_url": None,
        "task_source": None,
        "task_chars": 0,
        "config_snapshot": config_snapshot(config),
        "candidates": {},
        "candidate_C": None,
        "disputed_spots": [],
        "verified_findings": [],
        "unconfirmed_findings": [],
        "error": None,
    }


def render_digest(report: Mapping[str, Any]) -> str:
    lines = ["# test-user harness2 report (phase 2: A|B + verify C)", ""]
    lines.append(f"- generated_at: {report.get('generated_at')}")
    lines.append(f"- status: {report.get('status')}")
    lines.append(f"- enabled: {report.get('enabled')}")
    if report.get("base_url"):
        lines.append(f"- base_url: {report.get('base_url')}")
    if report.get("disabled"):
        lines.append(f"- reason: {report.get('reason')}")
    if report.get("error"):
        err = report["error"]
        lines.append(f"- error: {err.get('class')}/{err.get('source')}: {err.get('message')}")
    candidates = report.get("candidates") if isinstance(report.get("candidates"), Mapping) else {}
    for name in CANDIDATE_NAMES:
        entry = candidates.get(name)
        if not isinstance(entry, Mapping):
            continue
        metrics = entry.get("metrics") if isinstance(entry.get("metrics"), Mapping) else {}
        lines.extend(["", f"## Кандидат {name} ({entry.get('strategy')})", ""])
        lines.append(
            f"- status: {entry.get('status')}; шагов: {metrics.get('steps', 0)}; "
            f"скриншотов: {metrics.get('screenshots', 0)}; "
            f"время: {metrics.get('duration_seconds', 0)} с; "
            f"stopped: {metrics.get('stopped_reason')}"
        )
        if entry.get("trace_path"):
            lines.append(f"- trace: {entry.get('trace_path')}")
        if metrics.get("skip_reason"):
            lines.append(f"- skip: {metrics.get('skip_reason')}")
        findings = entry.get("findings") if isinstance(entry.get("findings"), list) else []
        if findings:
            lines.append("- находки:")
            for item in findings:
                step = item.get("step")
                where = f" (шаг {step})" if step is not None else ""
                lines.append(f"  - [{item.get('kind')}]{where}: {item.get('text')}")
        else:
            lines.append("- находок нет")
    c_entry = report.get("candidate_C")
    if isinstance(c_entry, Mapping):
        metrics = c_entry.get("metrics") if isinstance(c_entry.get("metrics"), Mapping) else {}
        lines.extend(["", f"## Кандидат C ({c_entry.get('strategy')}, верификатор)", ""])
        lines.append(
            f"- status: {c_entry.get('status')}; шагов: {metrics.get('steps', 0)}; "
            f"evidence_steps: {metrics.get('evidence_steps', 0)}; "
            f"спорных мест: {c_entry.get('disputed_spots_count', 0)}; "
            f"время: {metrics.get('duration_seconds', 0)} с; "
            f"stopped: {metrics.get('stopped_reason')}"
        )
        if c_entry.get("trace_path"):
            lines.append(f"- trace: {c_entry.get('trace_path')}")
        findings = c_entry.get("findings") if isinstance(c_entry.get("findings"), list) else []
        if findings:
            lines.append("- находки:")
            for item in findings:
                step = item.get("step")
                where = f" (шаг {step})" if step is not None else ""
                lines.append(f"  - [{item.get('kind')}]{where}: {item.get('text')}")
        else:
            lines.append("- находок нет")
    verified = report.get("verified_findings")
    unconfirmed = report.get("unconfirmed_findings")
    if isinstance(verified, list) or isinstance(unconfirmed, list):
        lines.extend(["", "## Подтверждённые находки (verified)", ""])
        if isinstance(verified, list) and verified:
            for item in verified:
                lines.append(
                    f"- [{item.get('source')}/{item.get('kind')}] {item.get('detail')} "
                    f"(evidence_steps={item.get('evidence_steps')})"
                )
        else:
            lines.append("- нет")
        lines.extend(["", "## Неподтверждённые находки (unconfirmed)", ""])
        if isinstance(unconfirmed, list) and unconfirmed:
            for item in unconfirmed:
                lines.append(
                    f"- [{item.get('source')}/{item.get('kind')}] {item.get('detail')} "
                    f"(evidence_steps={item.get('evidence_steps')})"
                )
        else:
            lines.append("- нет")
    lines.append("")
    return "\n".join(lines)


def write_report(out_dir: Path, report: Mapping[str, Any]) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = redact_obj(dict(report))
    report_path = out_dir / REPORT_NAME
    digest_path = out_dir / DIGEST_NAME
    try:
        report_path.write_text(
            json.dumps(safe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        digest_path.write_text(redact(render_digest(safe)), encoding="utf-8")
    except OSError as exc:
        raise Harness2Error(
            "action", f"cannot write report to {out_dir}: {exc}", source="report"
        ) from exc
    return safe


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_error(exc: Harness2Error) -> None:
    print(f"[test-user-harness2] error: {scrub(str(exc))}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--issue", type=int, default=None, help="Номер issue (задание для B)")
    parser.add_argument("--task-file", default=None, help="Файл с исходным заданием для B")
    parser.add_argument("--out-dir", required=True, help="Каталог артефактов")
    parser.add_argument(
        "--base-url", default=None, help="Базовый URL UI (иначе base_url из конфига)"
    )
    parser.add_argument("--config", default=None, help="Путь к fah.config.yml")
    args = parser.parse_args(argv)
    if args.issue is not None and args.task_file:
        print(
            "[test-user-harness2] error: use either --issue or --task-file, not both",
            file=sys.stderr,
        )
        return 2
    out_dir = Path(args.out_dir)
    try:
        config = load_config(args.config)
        if config is None or not config.enabled:
            reason = (
                "test_user.harness2_abc section is missing in config"
                if config is None
                else "test_user.harness2_abc.enabled is not true"
            )
            report = build_disabled_report(config, reason)
            report = write_report(out_dir, report)
            print(
                json.dumps(
                    {
                        "ok": report["ok"],
                        "status": report["status"],
                        "enabled": report["enabled"],
                        "disabled": report["disabled"],
                        "report": str(out_dir / REPORT_NAME),
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        if args.issue is None and not args.task_file:
            print(
                "[test-user-harness2] error: enabled config requires --issue or --task-file",
                file=sys.stderr,
            )
            return 2
        base_url = (
            normalize_base_url(args.base_url, "--base-url", source="arg")
            if args.base_url is not None
            else config.base_url
        )
        if args.task_file is not None:
            task_text = read_task_file(args.task_file)
            task_source = "task_file"
        else:
            task_text = issue_task_text(args.issue)
            task_source = "issue"
        report = run_harness2(
            config=config,
            base_url=base_url,
            task_text=task_text,
            out_dir=out_dir,
            task_source=task_source,
        )
        print(
            json.dumps(
                {
                    "ok": report["ok"],
                    "status": report["status"],
                    "enabled": report["enabled"],
                    "candidates": {
                        name: {
                            "status": entry.get("status"),
                            "steps": (entry.get("metrics") or {}).get("steps", 0),
                            "screenshots": (entry.get("metrics") or {}).get("screenshots", 0),
                            "findings": len(entry.get("findings") or []),
                        }
                        for name, entry in {
                            **report["candidates"],
                            **(
                                {"C": report["candidate_C"]}
                                if isinstance(report.get("candidate_C"), dict)
                                else {}
                            ),
                        }.items()
                    },
                    "verified_findings": len(report.get("verified_findings") or []),
                    "unconfirmed_findings": len(report.get("unconfirmed_findings") or []),
                    "findings": (
                        str(out_dir / FINDINGS_NAME) if config.publish.write_findings else None
                    ),
                    "report": str(out_dir / REPORT_NAME),
                },
                ensure_ascii=False,
            )
        )
        return 0 if report["ok"] else 2
    except Harness2Error as exc:
        _print_error(exc)
        return 2
    except Exception as exc:  # noqa: BLE001 — никакого traceback-мусора в CLI
        print(
            f"[test-user-harness2] error: {scrub(f'{type(exc).__name__}: {exc}')}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
