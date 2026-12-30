#!/usr/bin/env python3
"""Test-user Harness² phase 1: parallel A|B browser sessions + report.

Кандидат A («голый») — сессия БЕЗ знания задания: свободное исследование UI.
Кандидат B («знает задание») — та же браузерная сессия, но с начальным
заданием (целью из issue/файла). Обе сессии идут параллельно (threads через
assembler_layer.run_parallel_ordered) и переиспользуют драйвер/цикл
scripts/test_user_browser.py (run_browser_session, PlaywrightDriver,
NvidiaDecisionModel, BrowserDriver/DecisionModel) без копипасты.

Артефакты (--out-dir):
- ``testuser-harness2-report.json`` — отчёт phase 1 (схема
  ``testuser-harness2-report/v1``): candidates {A: {task, trace_path,
  findings[], metrics}, B: {...}}, config_snapshot, generated_at;
- ``testuser-harness2-digest.md`` — краткий markdown-дайджест;
- ``A/`` и ``B/`` — полные артефакты сессий (trace, manifest, скриншоты).

Конфигурация — соседняя секция ``test_user.harness2_abc`` в fah.config.yml
(рядом с существующей ``test_user.harness2``, которую строго парсит
test_user_scheme.py; добавление ключей внутрь неё сломало бы схему A/B/C).
Все параметры (число сессий/кандидатов, модели, шаги, таймауты, base_url)
берутся из секции; в коде только именованные дефолты-капы для bounded read.
Без ``enabled: true`` скрипт пишет noop-отчёт со status=disabled и выходит 0.

Fail-closed: task-file и config читаются bounded-read (limit+1, O_NOFOLLOW,
fstat S_ISREG) — oversize/symlink/не-регулярный файл дают чистую ошибку
(exit 2, без traceback). Секреты в артефакты не попадают (redact_obj).
"""
from __future__ import annotations

import argparse
import errno
import json
import math
import os
import re
import stat
import sys
import time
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

REPORT_SCHEMA = "testuser-harness2-report/v1"
REPORT_NAME = "testuser-harness2-report.json"
DIGEST_NAME = "testuser-harness2-digest.md"
SECTION_PATH = ("test_user", "harness2_abc")
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "fah.config.yml"
ENV_CONFIG_PATH = "TEST_USER_HARNESS2_CONFIG"
ENV_ISSUE_REPO = "TEST_USER_HARNESS2_ISSUE_REPO"

CANDIDATE_NAMES = ("A", "B")
CANDIDATE_STRATEGIES = ("explore", "goal")

# Bounded reads (волна bounded reads, паттерн gitleaks_scan._read_regular_bytes):
# лимит+1, O_NOFOLLOW на открытии, S_ISREG по fstat, EFBIG при превышении.
# 1 MiB — как max_bytes по умолчанию в gitleaks_scan._read_regular_bytes
# (MAX_META_BYTES) и как MAX_CONFIG_BYTES/MAX_JSON_BYTES волны.
MAX_CONFIG_BYTES = 1024 * 1024
MAX_TRACE_BYTES = 1024 * 1024
MAX_TASK_BYTES = 65536  # как review_fix_run.MAX_TASK_BYTES (task input)

# Пределы текста в отчёте (защита от раздувания артефакта, не параметры схемы).
MAX_FINDING_CHARS = 400
MAX_ERROR_CHARS = 400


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
class Harness2Config:
    enabled: bool
    parallel: bool
    session_timeout_seconds: float
    base_url: str
    candidates: tuple[CandidateConfig, ...]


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


def _check_keys(mapping: Mapping[str, Any], *, required: set[str], where: str) -> None:
    missing = sorted(required - set(mapping))
    if missing:
        raise Harness2Error(
            "action", f"{where}: missing keys: {', '.join(missing)}", source="config"
        )
    unknown = sorted(set(mapping) - required)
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


def parse_section(section: Any) -> Harness2Config:
    """Строгий разбор секции test_user.harness2_abc (fail-closed)."""
    where = "test_user.harness2_abc"
    obj = _req_obj(section, where)
    _check_keys(
        obj,
        required={"enabled", "parallel", "session_timeout_seconds", "base_url", "candidates"},
        where=where,
    )
    return Harness2Config(
        enabled=_req_bool(obj["enabled"], f"{where}.enabled"),
        parallel=_req_bool(obj["parallel"], f"{where}.parallel"),
        session_timeout_seconds=_req_positive_number(
            obj["session_timeout_seconds"], f"{where}.session_timeout_seconds"
        ),
        base_url=normalize_base_url(obj["base_url"], f"{where}.base_url"),
        candidates=_parse_candidates(obj["candidates"]),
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
    return {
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
# Параллельный запуск A|B (reuse test_user_browser.run_browser_session).
# ---------------------------------------------------------------------------


def _default_model_factory(
    spec: CandidateConfig,
    task: str | None,
    model: str,
    prefixes: Sequence[str],
    timeout: float,
) -> DecisionModel:
    return NvidiaDecisionModel(
        os.environ.get("NVIDIA_API_KEY", ""),
        model=model,
        timeout=timeout,
        stream=True,
        allowed_prefixes=list(prefixes),
        prompt_strategy=spec.strategy,
        task_text=task if spec.knows_task else None,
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
    model_factory: Callable[
        [CandidateConfig, str | None, str, Sequence[str], float], DecisionModel
    ]
    | None = None,
) -> dict[str, Any]:
    """Запустить A и B (параллельно при config.parallel) и записать отчёт."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_url = normalize_prefix(base_url)
    prefixes = [base_url]
    resolved = {spec.name: resolve_model_route(spec.model_route) for spec in config.candidates}
    make_driver = driver_factory or PlaywrightDriver
    make_model = model_factory or _default_model_factory
    task = (task_text or "").strip()
    if any(spec.knows_task for spec in config.candidates) and not task:
        raise Harness2Error(
            "action", "candidate B knows_task=true requires initial task text", source="config"
        )

    def run_candidate(spec: CandidateConfig) -> dict[str, Any]:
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
            model = make_model(
                spec,
                task if spec.knows_task else None,
                resolved[spec.name],
                prefixes,
                config.session_timeout_seconds,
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
        statuses = [entry["status"] for entry in report["candidates"].values()]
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
                for name, entry in report["candidates"].items()
                if entry["status"] == "error"
            ]
            report["error"] = _error_dict(
                "action",
                "candidate session failed: " + "; ".join(failed),
                "harness2",
            )
    report["generated_at"] = _utc_now()
    return write_report(out_dir, report)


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
        "error": None,
    }


def render_digest(report: Mapping[str, Any]) -> str:
    lines = ["# test-user harness2 report (phase 1: A|B)", ""]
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
                        for name, entry in report["candidates"].items()
                    },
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
