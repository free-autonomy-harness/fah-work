#!/usr/bin/env python3
"""Issue-less review-fix entrypoint: task JSON -> plan -> implement -> patch.

Вход -- review-fix-task JSON, который строит ``scripts/review_fix_spec.py``
(``build_task_context``): точный head/base, masked review и фазы plan/implement.
Модуль НЕ читает issue и НЕ делает commit/push: он прогоняет модель по ветке
PR и отдаёт ``out/patch.diff`` + ``out/review-fix-result.json``.

Переиспользуются функции ``run_chain.py`` без правок: ``validate_chain``,
``seed_pin``, ``run_route`` (вызов модели/контейнера), ``build_handoff`` +
``prompt_with_handoff`` (следующий маршрут после ошибки), ``make_patch``
(извлечение патча), ``redact``, ``sha256``, ``ChainError``.

CLI::

  review_fix_run.py --task review-fix-task.json --base PR-HEAD-checkout \\
      --workspace ws --out out [--chain chain.json] [--image IMAGE] \\
      [--timeout SECONDS] [--expected-head SHA] [--expected-base-sha SHA] \\
      [--expected-repo owner/name] [--expected-owner owner] \\
      [--disabled-routes a,b]

``--base`` -- checkout ветки PR ровно на ревьюируемом ``head_sha``: exact-head
проверяется по task и по ``git rev-parse HEAD`` (и по ``--expected-head``, если
workflow передал head живого PR). Патч считается относительно этого checkout.

``--expected-base-sha`` сверяется с ``base_sha`` из task: при отсутствии
``base_sha`` в task -- fail-closed, значение не записывается в результат.

Провайдерный сбой не сжигает head навсегда: этап (plan/implement) проходится
повторно, но не больше ``MAX_PHASE_PASSES`` раз и только если ВСЕ попытки
прохода упали retryable-ошибкой провайдера (5xx/timeout/сеть). Контентные
провалы (пустой answer/patch), 401/403, 429 и прочие 4xx не повторяются.
Между проходами -- экспоненциальный backoff с потолком (без tight-loop).
Если passes исчерпаны на провайдерных сбоях, ``review-fix-result.json``
получает ``error_class: "infra"`` (infra/unconfirmed): причина не считается
проблемой PR, а патч не выпускается.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Скрипт запускается по абсолютному пути, поэтому sys.path[0] -- scripts/.
# run_chain импортируется как scripts.run_chain: свой ROOT он добавляет сам.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_chain  # noqa: E402
from scripts.json_bounds import loads_bounded  # noqa: E402

RESULT_VERSION = 1
RESULT_KIND = "review-fix-result"
TASK_VERSION = 1
TASK_KIND = "review-fix-task"

# Пределы входа: task приходит из dispatch/artifact и не должен быть
# неограниченной простынёй. Это защита ресурсов, а не cap сигналов merger'а.
MAX_TASK_BYTES = 65536
MAX_TEXT_CHARS = 8000
MAX_INSTRUCTION_CHARS = 4000
MAX_TOTAL_TEXT_CHARS = 32000
# План передаётся во вторую фазу промптом: ограничиваем, чтобы implement
# не упирался в контекст из-за разросшегося ответа plan-фазы.
MAX_PLAN_CHARS = 12000

# Retry-пасс этапа: полный обход цепочки повторяется только когда ВСЕ попытки
# прохода упали retryable-провайдерной ошибкой (5xx/timeout/сеть). Контентные
# провалы (пустой answer/patch), 401/403 и прочие 4xx не повторяются. Между
# проходами -- экспоненциальный backoff с потолком, без tight-loop.
MAX_PHASE_PASSES = 2
RETRY_BACKOFF_BASE_SECONDS = 30.0
RETRY_BACKOFF_MAX_SECONDS = 300.0

# Без "$": он матчит позицию перед завершающим \n, поэтому "a"*40 + "\n"
# прошёл бы fullmatch. Все шаблоны используются только с fullmatch.
SHA_RE = re.compile(r"[0-9a-f]{40}")
OWNER_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,100}")
REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

# Независимая проверка masked-текстов: review_fix_spec уже маскирует, но task
# мог прийти из другого источника. Возвращаются ТОЛЬКО метки форм, никогда
# сами значения -- иначе валидатор сам стал бы утечкой.
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("github-pat", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("github-token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("openai-style-key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("nvidia-key", re.compile(r"\bnvapi-[A-Za-z0-9_-]{16,}")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("url-credentials", re.compile(r"https?://[^/\s:@]+:[^/\s@]+@")),
    ("bearer-token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}")),
    (
        "jwt",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
        ),
    ),
    ("private-key", re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
)
# Присваивание секрет-подобного имени с непустым значением: TOKEN=abc...
SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|PRIVATE_KEY|CREDENTIAL)[A-Z0-9_]*)"
    r"\s*[:=]\s*(\S{8,})"
)


class ReviewFixRunError(RuntimeError):
    """Task не прошёл валидацию или прогон нарушил контракт."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReviewFixRunError(message)


def _describe(value: object) -> str:
    """Безопасное описание: тип и длина, но никогда сам текст."""
    if value is None:
        return "missing"
    if isinstance(value, str):
        return f"str of length {len(value)}"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, list):
        return f"list of {len(value)}"
    if isinstance(value, dict):
        return f"object with {len(value)} keys"
    return type(value).__name__


def _is_mask_value(value: str) -> bool:
    """Похоже ли значение на уже применённую маску/плейсхолдер."""
    text = value.strip().strip("`'\"")
    if not text:
        return False
    if set(text) <= {"*", "•", "."}:
        return True
    if text.upper() in {"[REDACTED]", "REDACTED", "<REDACTED>", "REDACTED]"}:
        return True
    return text.startswith("$") or text.startswith("{{")


def find_forbidden_forms(text: str) -> list[str]:
    """Метки запрещённых форм в тексте; сами значения не возвращаются."""
    found: list[str] = []
    for label, pattern in FORBIDDEN_PATTERNS:
        if pattern.search(text):
            found.append(label)
    for match in SECRET_ASSIGN_RE.finditer(text):
        if not _is_mask_value(match.group(2)):
            found.append(f"secret-assignment:{match.group(1).upper()}")
    return found


def normalize_sha(value: object, field: str = "head_sha") -> str:
    """Exact 40-hex lowercase SHA; сокращённые/верхние формы отвергаются."""
    _require(
        isinstance(value, str),
        f"{field} must be an exact 40-hex lowercase commit SHA "
        f"(got {_describe(value)})",
    )
    assert isinstance(value, str)
    _require(
        bool(SHA_RE.fullmatch(value)),
        f"{field} must be an exact 40-hex lowercase commit SHA "
        f"(got {_describe(value)})",
    )
    _require(
        set(value) != {"0"},
        f"{field} is the null SHA (all zeroes), not a commit",
    )
    return value


def _validate_text(value: object, field: str, *, limit: int = MAX_TEXT_CHARS) -> str:
    """Masked-текст: ограниченная длина, без control-символов и секрет-форм."""
    _require(
        isinstance(value, str),
        f"{field} must be a string (got {_describe(value)})",
    )
    text = value
    _require(
        len(text) <= limit,
        f"{field} is too long ({len(text)} chars > {limit})",
    )
    _require(
        not CONTROL_RE.search(text),
        f"{field} contains control characters",
    )
    forbidden = find_forbidden_forms(text)
    _require(
        not forbidden,
        f"{field} contains a forbidden secret form: {', '.join(forbidden)} "
        "(value not echoed)",
    )
    return text


def validate_repo(
    value: object,
    *,
    expected_repo: str | None = None,
    expected_owner: str | None = None,
    field: str = "repo",
) -> str:
    """``owner/name`` с проверкой формата, ожидаемого owner и repo."""
    _require(
        isinstance(value, str),
        f"{field} must be 'owner/name' (got {_describe(value)})",
    )
    repo = value.strip()
    parts = repo.split("/")
    _require(
        len(parts) == 2
        and bool(OWNER_RE.fullmatch(parts[0]))
        and bool(NAME_RE.fullmatch(parts[1]))
        and parts[1] not in (".", ".."),
        f"{field} is not a valid 'owner/name' GitHub repository",
    )
    if expected_owner:
        _require(
            parts[0].casefold() == str(expected_owner).strip().casefold(),
            f"{field} belongs to a different owner than expected",
        )
    if expected_repo:
        expected = validate_repo(expected_repo, field="expected_repo")
        _require(
            repo.casefold() == expected.casefold(),
            f"{field} does not match expected repository",
        )
    return repo


def validate_ref(value: object, field: str = "head_ref") -> str:
    """Git-ветка PR: один ref, без пробелов и запрещённых последовательностей."""
    _require(
        isinstance(value, str),
        f"{field} must be a git branch name (got {_describe(value)})",
    )
    ref = value.strip()
    _require(
        bool(ref) and bool(REF_RE.fullmatch(ref)),
        f"{field} is not a valid git branch name",
    )
    for bad in ("..", "@{", "//", "\\", " ", "~", "^", ":", "?", "*", "["):
        _require(bad not in ref, f"{field} is not a valid git branch name")
    _require(
        not ref.endswith(("/", ".", ".lock")),
        f"{field} is not a valid git branch name",
    )
    components = ref.split("/")
    _require(
        all(component and not component.startswith(".") for component in components)
        and all(not component.endswith(".lock") for component in components),
        f"{field} is not a valid git branch name",
    )
    return ref


def validate_task(
    task: object,
    *,
    expected_repo: str | None = None,
    expected_owner: str | None = None,
) -> dict[str, Any]:
    """Проверить review-fix-task и вернуть канонический детерминированный dict.

    Task строит review_fix_spec.build_task_context. Cap/ordinal/идемпотентность
    считает merger: если task всё-таки помечен capped, он не запускается.
    """
    _require(
        isinstance(task, dict),
        f"task must be a JSON object (got {_describe(task)})",
    )
    assert isinstance(task, dict)

    _require(
        task.get("kind") == TASK_KIND,
        "task kind must be 'review-fix-task' "
        "(run review_fix_spec.py validate first)",
    )
    version = task.get("version")
    _require(
        isinstance(version, int)
        and not isinstance(version, bool)
        and version == TASK_VERSION,
        f"unsupported review-fix-task version (got {_describe(version)}, "
        f"expected {TASK_VERSION})",
    )
    # Штатный task из capped спеки не строится, но защищаемся и здесь.
    _require(
        task.get("capped") is not True and task.get("action") != "cap-reached",
        "review-fix cap is reached: owner triage is required, refusing to run",
    )
    same_sha_forbidden = task.get("same_sha_forbidden", True)
    _require(
        same_sha_forbidden is True,
        "same_sha_forbidden must be true: the reviewed head SHA cannot be reused",
    )

    repo = validate_repo(
        task.get("repo"),
        expected_repo=expected_repo,
        expected_owner=expected_owner,
    )
    pr = task.get("pr")
    _require(
        isinstance(pr, int) and not isinstance(pr, bool) and pr > 0,
        f"pr must be a positive integer (got {_describe(pr)})",
    )
    head_sha = normalize_sha(task.get("head_sha"), "head_sha")
    head_ref = validate_ref(task.get("head_ref"), "head_ref")
    base_sha = task.get("base_sha")
    if base_sha is not None:
        base_sha = normalize_sha(base_sha, "base_sha")
        _require(
            base_sha != head_sha,
            "base_sha equals head_sha: there is nothing to review-fix",
        )

    review = task.get("review")
    _require(
        isinstance(review, dict),
        f"review must be an object (got {_describe(review)})",
    )
    assert isinstance(review, dict)
    title = _validate_text(review.get("title", ""), "review.title")
    summary = _validate_text(review.get("summary", ""), "review.summary")
    _require(
        bool(title.strip()) or bool(summary.strip()),
        "task review has neither title nor summary: nothing to fix",
    )
    raw_points = review.get("points", [])
    _require(
        isinstance(raw_points, list),
        f"review.points must be a list (got {_describe(raw_points)})",
    )
    points: list[str] = []
    for index, item in enumerate(raw_points):
        point = _validate_text(item, f"review.points[{index}]").strip()
        if point:
            points.append(point)

    instruction = _validate_text(
        task.get("instruction", ""), "instruction", limit=MAX_INSTRUCTION_CHARS
    ).strip()

    phases = task.get("phases")
    _require(
        isinstance(phases, list),
        f"phases must be a list (got {_describe(phases)})",
    )
    goals: dict[str, str] = {}
    for name in ("plan", "implement"):
        matches = [
            phase
            for phase in phases
            if isinstance(phase, dict) and phase.get("name") == name
        ]
        _require(bool(matches), f"task phases must include '{name}'")
        goal = _validate_text(
            matches[0].get("goal", ""), f"phases.{name}.goal"
        ).strip()
        _require(bool(goal), f"phases.{name}.goal is empty")
        goals[name] = goal

    total_text = (
        len(title)
        + len(summary)
        + len(instruction)
        + sum(len(point) for point in points)
        + sum(len(goal) for goal in goals.values())
    )
    _require(
        total_text <= MAX_TOTAL_TEXT_CHARS,
        f"task text is too large ({total_text} chars > {MAX_TOTAL_TEXT_CHARS})",
    )

    normalized: dict[str, Any] = {
        "version": TASK_VERSION,
        "kind": TASK_KIND,
        "repo": repo,
        "pr": pr,
        "head_ref": head_ref,
        "head_sha": head_sha,
        "same_sha_forbidden": True,
        "review": {
            "title": title.strip(),
            "summary": summary.strip(),
            "points": points,
        },
        "instruction": instruction,
        "phases": goals,
    }
    if base_sha is not None:
        normalized["base_sha"] = base_sha
    return normalized


def load_task(
    path: str | Path,
    *,
    expected_repo: str | None = None,
    expected_owner: str | None = None,
) -> dict[str, Any]:
    """Прочитать task JSON с лимитом размера (без эха содержимого).

    Размер проверяется ДО чтения (stat), а чтение ограничено MAX_TASK_BYTES+1:
    огромный файл не попадает в память ни целиком, ни гонкой «вырос между
    stat и read».
    """
    task_path = Path(path)
    try:
        size = task_path.stat().st_size
    except OSError as exc:
        raise ReviewFixRunError(f"cannot read task file: {exc}") from None
    _require(
        size <= MAX_TASK_BYTES,
        f"task file is too large ({size} bytes > {MAX_TASK_BYTES})",
    )
    with task_path.open("rb") as handle:
        raw = handle.read(MAX_TASK_BYTES + 1)
    _require(
        len(raw) <= MAX_TASK_BYTES,
        f"task file is too large ({len(raw)} bytes > {MAX_TASK_BYTES})",
    )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        # Байты могут быть не UTF-8; содержимое не эхуем.
        raise ReviewFixRunError(
            f"task is not valid UTF-8 JSON ({type(exc).__name__})"
        ) from None
    try:
        payload = loads_bounded(text, max_chars=MAX_TASK_BYTES)
    except json.JSONDecodeError as exc:
        raise ReviewFixRunError(
            f"task is not valid JSON: {exc.msg} at line {exc.lineno} "
            f"column {exc.colno}"
        ) from None
    except (ValueError, RecursionError) as exc:
        # Содержимое не эхуем.
        raise ReviewFixRunError(
            f"task is not valid UTF-8 JSON ({type(exc).__name__})"
        ) from None
    return validate_task(
        payload, expected_repo=expected_repo, expected_owner=expected_owner
    )


def git_head(checkout: Path) -> str:
    """HEAD checkout'а -- точный SHA, на котором подготовлена ветка PR."""
    _require(checkout.is_dir(), f"base checkout does not exist: {checkout}")
    try:
        proc = run_chain.run_host(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            what="git rev-parse HEAD",
        )
    except run_chain.ChainError as exc:
        raise ReviewFixRunError(f"cannot read checkout HEAD: {exc}") from None
    _require(
        proc.returncode == 0,
        "base checkout is not a git repository with a commit",
    )
    return proc.stdout.strip()


def check_exact_head(
    task: dict[str, Any],
    checkout_head: str,
    *,
    expected_head: str | None = None,
) -> None:
    """Три exact-head сверки: task, живой PR head (если передан), checkout.

    Проверка формата SHA уже сделана validate_task; сравнение строк точное --
    ни сокращений, ни case-fold.
    """
    head = task["head_sha"]
    if expected_head is not None:
        expected = normalize_sha(expected_head, "expected head")
        _require(
            expected == head,
            f"live PR head {expected} does not match the reviewed head {head}: "
            "refusing to run",
        )
    _require(
        checkout_head == head,
        f"checkout HEAD {checkout_head} is not the reviewed head {head}: "
        "refusing to run",
    )


def load_chain(path: str | Path, disabled_routes: str = "") -> list[dict[str, Any]]:
    """Цепочка маршрутов через run_chain.validate_chain (без изменений)."""
    try:
        chain = loads_bounded(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ReviewFixRunError(f"cannot read chain: {exc}") from None
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, json.JSONDecodeError):
            raise ReviewFixRunError(
                f"chain is not valid JSON: {exc.msg} at line {exc.lineno}"
            ) from None
        raise ReviewFixRunError(f"chain is not valid JSON ({type(exc).__name__})") from None
    _require(
        isinstance(chain, list) and all(isinstance(route, dict) for route in chain),
        "chain must be a JSON list of routes",
    )
    run_chain.validate_chain(chain)
    disabled = {
        name.strip()
        for name in disabled_routes.split(",")
        if name.strip() and name.strip() != "none"
    }
    routes = [route for route in chain if route["name"] not in disabled]
    _require(bool(routes), "all routes are disabled")
    return routes


def _task_header(task: dict[str, Any]) -> list[str]:
    lines = [
        f"# Review-fix (issue-less): {task['repo']} PR #{task['pr']} ({task['head_ref']})",
        "",
        f"Reviewed head (exact): `{task['head_sha']}`",
    ]
    if task.get("base_sha"):
        lines.append(f"PR base: `{task['base_sha']}`")
    review = task["review"]
    lines += [
        "",
        "## Masked meta-review",
        "",
        f"**{review['title'] or 'reject'}**",
        "",
    ]
    if review["summary"]:
        lines += [review["summary"], ""]
    if review["points"]:
        lines.append("Points:")
        for point in review["points"]:
            lines.append(
                point
                if re.match(r"^(?:[-*•]|\d+[.)])\s+", point)
                else f"- {point}"
            )
        lines.append("")
    return lines


def _rules(task: dict[str, Any]) -> list[str]:
    lines = ["## Rules", ""]
    if task["instruction"]:
        lines.append(f"- {task['instruction']}")
    lines += [
        "- This run is issue-less: do not create, read or mutate GitHub issues.",
        "- Work only in /workspace on the PR branch; do not touch other branches.",
        "- Do not commit or push: the workflow extracts the patch from the workspace.",
        "- Never print secrets, tokens or keys; mask them when debugging.",
        "",
    ]
    return lines


def render_plan_prompt(task: dict[str, Any]) -> str:
    """Фаза plan: только чтение и план, без правок."""
    lines = _task_header(task)
    lines += [
        "## Phase 1/2: plan",
        "",
        "Inspect /workspace (the PR branch checkout at the reviewed head) and",
        "the masked meta-review above. Produce a concrete plan covering every",
        "review point: files to change, the exact edits, and tests/checks to run.",
        "",
        "Do not modify files in this phase. Return the plan as your final answer",
        "in Markdown; it is passed to the implement phase.",
        "",
    ]
    lines += _rules(task)
    return "\n".join(lines)


def render_implement_prompt(
    task: dict[str, Any],
    plan: str,
    *,
    plan_truncated: bool = False,
) -> str:
    """Фаза implement: выполнить план в workspace и отчитаться."""
    lines = _task_header(task)
    lines += ["## Plan from phase 1", "", plan, ""]
    if plan_truncated:
        lines += ["(plan truncated to the configured limit)", ""]
    lines += [
        "## Phase 2/2: implement",
        "",
        "Apply the plan in /workspace: edit the files, add or adjust tests and",
        "run the local checks you can. Keep the change scoped to the review",
        "points. Do not commit or push; the patch is extracted from the workspace.",
        "",
        "Return a short summary: changed files, checks run and their results.",
        "",
    ]
    lines += _rules(task)
    return "\n".join(lines)


def _attempt_summary(attempt: dict[str, Any]) -> dict[str, Any]:
    """Компактная запись попытки для result JSON (без transcript и логов)."""
    error = run_chain.redact(str(attempt.get("error") or ""))[:500]
    return {
        "kind": attempt.get("kind", "route"),
        "route": attempt.get("route"),
        "model": attempt.get("model"),
        "exit": attempt.get("exit"),
        "duration_s": attempt.get("duration_s"),
        "error": error or None,
        "class": classify_attempt(attempt),
        "retryable": is_retryable_attempt(attempt),
    }


# Классификация попытки для retry-пасса. Маркеры ищутся в тексте ошибки,
# который уже прошёл redact, поэтому секреты сюда не попадают.
# Статус провайдера: "HTTP 503", "503 Service Unavailable", "status=503",
# "code: 429". "=" без status-префикса не принимается, а число не считается
# статусом, если это миллисекунды (duration_ms=401).
_HTTP_STATUS_RE = re.compile(
    r"(?:^|(?:(?:http(?:[_ ]status)?|status|code)\s*[=:]\s*|[^\w._=]))"
    r"([45]\d{2})\b(?!\s*(?:ms|milliseconds))",
    re.IGNORECASE | re.MULTILINE,
)
_HTTP_RATE_LIMIT_RE = re.compile(r"\b429\b|too many requests|rate limit", re.IGNORECASE)
_TIMEOUT_TEXT_RE = re.compile(
    r"timeout|timed out|deadline|no progress|idle limit", re.IGNORECASE
)
_NETWORK_TEXT_RE = re.compile(
    r"connection (?:reset|refused|aborted|closed)|connect error|network error|"
    r"socket|dns|unreachable|broken pipe|temporary failure|"
    r"service unavailable|bad gateway|gateway timeout|overloaded",
    re.IGNORECASE,
)


def classify_attempt(attempt: dict[str, Any]) -> str:
    """Класс попытки: ``success`` | ``infra`` | ``content``.

    ``infra`` -- сбой провайдера/транспорта/окружения (5xx, 4xx, timeout,
    сеть, docker, зависание): причина НЕ приписывается PR.
    ``content`` -- модель отработала (exit=0), но приёмка отвергла результат
    (пустой answer/patch): это результат работы, а не инфраструктура.
    """
    exit_code = attempt.get("exit")
    error = str(attempt.get("error") or "")
    if exit_code == 0 and not error:
        return "success"
    if exit_code == 0:
        # exit=0 без пригодного результата -- контентный провал check'а.
        return "content"
    # Любой HTTP-ответ провайдера (включая 4xx) и любой ненулевой выход
    # агента/контейнера -- инфраструктура, а не содержимое PR.
    return "infra"


def _http_statuses(text: str) -> list[int]:
    """HTTP-статусы из текста ошибки (4xx/5xx), без ложных чисел из duration_ms."""
    return [int(match.group(1)) for match in _HTTP_STATUS_RE.finditer(text)]


def is_retryable_attempt(attempt: dict[str, Any]) -> bool:
    """Retryable-класс: только провайдерные 5xx/timeout/сеть.

    401/403/429 и прочие 4xx, контентные провалы и неотличимые сбои
    (неизвестный exit!=0 без маркеров) не повторяются: retry-пасс не должен
    превращаться в tight-loop или пережигать head на нетранзиентной причине.
    """
    if classify_attempt(attempt) != "infra":
        return False
    error = str(attempt.get("error") or "")
    statuses = _http_statuses(error)
    has_5xx = any(500 <= status <= 599 for status in statuses)
    has_4xx = any(400 <= status <= 499 for status in statuses)
    if has_4xx and not has_5xx:
        return False
    if _HTTP_RATE_LIMIT_RE.search(error) and not has_5xx:
        return False
    if attempt.get("idle_killed"):
        return True
    return bool(
        has_5xx
        or _TIMEOUT_TEXT_RE.search(error)
        or _NETWORK_TEXT_RE.search(error)
    )


def _retry_delay(pass_index: int, base: float, cap: float) -> float:
    """Экспоненциальный backoff перед следующим проходом, с потолком."""
    # exponent ограничен: 2**большое не должно переполнять float.
    delay = float(base) * (2 ** min(max(0, pass_index), 16))
    return max(0.0, min(delay, float(cap)))


def _log_attempt(name: str, attempt: dict[str, Any]) -> None:
    """Честная строка попытки: класс считается по её финальному итогу.

    Вызывается ПОСЛЕ check: иначе exit=0 с пустым patch логировался бы как
    success, а следом шло бы «produced nothing usable».
    """
    duration = attempt.get("duration_s")
    error_text = run_chain.redact(str(attempt.get("error") or ""))[:200]
    run_chain.log(
        f"{name}: {attempt.get('route')} ({attempt.get('model')}) "
        f"class={classify_attempt(attempt)} "
        f"retryable={is_retryable_attempt(attempt)} "
        f"duration={duration if duration is not None else 'n/a'}s"
        + (f" error={error_text}" if error_text else "")
    )


def _pass_record(
    pass_index: int, pass_attempts: list[dict[str, Any]], *, status: str
) -> dict[str, Any]:
    """Запись прохода: маршруты, класс, длительность, retryable-флаг."""
    classes = [classify_attempt(attempt) for attempt in pass_attempts]
    if status == "success":
        error_class = None
    elif classes and all(klass == "infra" for klass in classes):
        # Смешанный проход с контентным провалом не маскируется под infra.
        error_class = "infra"
    else:
        error_class = "content"
    return {
        "pass": pass_index + 1,
        "status": status,
        "routes": [str(attempt.get("route")) for attempt in pass_attempts],
        "attempts": len(pass_attempts),
        "duration_s": round(
            sum(float(a.get("duration_s") or 0.0) for a in pass_attempts), 2
        ),
        "retryable": bool(pass_attempts)
        and all(is_retryable_attempt(a) for a in pass_attempts),
        "error_class": error_class,
    }


def _phase_stats(
    passes: list[dict[str, Any]], attempts: list[dict[str, Any]]
) -> dict[str, Any]:
    """Накопленная статистика этапа для явного abort'а и result JSON."""
    classes = [classify_attempt(attempt) for attempt in attempts]
    return {
        "passes": len(passes),
        "attempts": len(attempts),
        "succeeded": classes.count("success"),
        "infra": classes.count("infra"),
        "content": classes.count("content"),
        "retryable": sum(1 for a in attempts if is_retryable_attempt(a)),
        "duration_s": round(
            sum(float(a.get("duration_s") or 0.0) for a in attempts), 2
        ),
        "backoff_s": round(
            sum(float(p.get("backoff_s") or 0.0) for p in passes), 2
        ),
    }


def run_phase(
    name: str,
    prompt: str,
    routes: list[dict[str, Any]],
    *,
    base: Path,
    workspace: Path,
    out_dir: Path,
    timeout: int,
    image: str,
    seed: int | None,
    check: Callable[[dict[str, Any]], Any] | None = None,
    max_passes: int = MAX_PHASE_PASSES,
    backoff_base: float = RETRY_BACKOFF_BASE_SECONDS,
    backoff_max: float = RETRY_BACKOFF_MAX_SECONDS,
) -> dict[str, Any]:
    """Один этап (plan/implement) с fallback по маршрутам и bounded retry.

    Проход (pass) -- полный обход ``routes``. Первый маршрут прохода стартует
    с чистого checkout'а (reset=True), следующие продолжают накопленные правки
    прохода и получают handoff. Это та же семантика, что у run_chain._main, но
    без issue: модель вызывается через run_route.

    Если ВСЕ попытки прохода упали retryable-провайдерной ошибкой
    (5xx/timeout/сеть), после экспоненциального backoff делается ещё один
    проход -- не больше ``max_passes``. Контентные провалы (пустой answer или
    patch), 401/403, 429 и прочие 4xx не повторяются.

    ``check`` -- приёмка результата маршрута (как verify/make_patch у _main):
    exit=0 сам по себе успехом не считается. Если check бросил
    ReviewFixRunError/ChainError (пустой answer, пустой patch), попытка
    помечается ошибкой и цепочка идёт к следующему маршруту. Возвращённое
    check значение кладётся в ``artifact`` результата фазы.

    Фаза возвращает ``error_class`` (None/infra/content), запись каждого
    прохода в ``passes`` и накопленную статистику в ``stats``: при abort'е
    из-за исчерпания passes причина видна без разбора логов.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    passes_limit = max(1, int(max_passes))
    attempts: list[dict[str, Any]] = []
    passes: list[dict[str, Any]] = []
    for pass_index in range(passes_limit):
        pass_attempts: list[dict[str, Any]] = []
        run_chain.log(
            f"{name}: pass {pass_index + 1}/{passes_limit} ({len(routes)} route(s))"
        )
        for index, route in enumerate(routes):
            route_id = f"{name}-{uuid.uuid4().hex[:8]}"
            phase_prompt = prompt
            if index > 0 and any(
                a.get("kind") == "route" for a in pass_attempts
            ):
                try:
                    handoff = run_chain.build_handoff(
                        base, workspace, out_dir, pass_attempts
                    )
                    phase_prompt = run_chain.prompt_with_handoff(prompt, handoff)
                except run_chain.ChainError as exc:
                    run_chain.log(
                        f"{name}: handoff failed ({exc}); continuing without it"
                    )
            # Артефакты именуются по маршруту: answer/usage прошлого прохода
            # не должны выдать неудачную попытку за успешную или подменить её
            # ошибку (от неё зависит retry-решение).
            for stale in (
                f"route-{route['name']}-answer.md",
                f"usage-{route['name']}.json",
            ):
                (out_dir / stale).unlink(missing_ok=True)
            run_chain.log(
                f"{name}: try {route['name']} ({route['provider']}/{route['model']})"
            )
            try:
                attempt = run_chain.run_route(
                    route,
                    prompt=phase_prompt,
                    base=base,
                    workspace=workspace,
                    out_dir=out_dir,
                    timeout=timeout,
                    image=image,
                    reset=(index == 0),
                    route_id=route_id,
                    seed=seed,
                )
            except run_chain.ChainError as exc:
                attempt = {
                    "route": route["name"],
                    "model": route["model"],
                    "exit": None,
                    "error": str(exc),
                }
            attempt.setdefault("route", route["name"])
            attempt.setdefault("model", route["model"])
            attempt["kind"] = "route"
            attempts.append(attempt)
            pass_attempts.append(attempt)
            if attempt.get("exit") == 0:
                artifact = None
                check_error: str | None = None
                if check is not None:
                    try:
                        artifact = check(route)
                    except (ReviewFixRunError, run_chain.ChainError) as exc:
                        # exit=0 без пригодного результата -- не успех: следующий
                        # маршрут продолжит с накопленного workspace.
                        attempt["error"] = str(exc)
                        check_error = run_chain.redact(str(exc))
                # Лог только по финальному итогу: при ошибке check'а класс уже
                # content, а не success.
                _log_attempt(name, attempt)
                if check_error is not None:
                    run_chain.log(
                        f"{name}: route {route['name']} produced nothing "
                        f"usable: {check_error}"
                    )
                    continue
                passes.append(
                    _pass_record(pass_index, pass_attempts, status="success")
                )
                return {
                    "name": name,
                    "status": "success",
                    "route": route["name"],
                    "model": route["model"],
                    "attempts": [_attempt_summary(a) for a in attempts],
                    "artifact": artifact,
                    "error": None,
                    "error_class": None,
                    "retryable": False,
                    "passes": passes,
                    "stats": _phase_stats(passes, attempts),
                }
            # Сюда доходит только неуспешный маршрут: лог честный, без
            # преждевременного success.
            _log_attempt(name, attempt)
        record = _pass_record(pass_index, pass_attempts, status="failed")
        passes.append(record)
        if record["retryable"] and pass_index + 1 < passes_limit:
            delay = _retry_delay(pass_index, backoff_base, backoff_max)
            record["backoff_s"] = delay
            run_chain.log(
                f"{name}: all {len(routes)} route(s) failed with retryable "
                f"provider errors; retrying the full chain in {delay:g}s "
                f"(pass {pass_index + 2}/{passes_limit})"
            )
            time.sleep(delay)
            continue
        break
    final = passes[-1]
    return {
        "name": name,
        "status": "failed",
        "route": None,
        "model": None,
        "attempts": [_attempt_summary(a) for a in attempts],
        # Явный abort с накопленной статистикой: причина и класс видны сразу.
        "error": (
            f"all routes failed: {final['error_class'] or 'unknown'}/unconfirmed "
            f"after {len(passes)} pass(es), {len(attempts)} attempt(s)"
        ),
        "error_class": final["error_class"],
        "retryable": final["retryable"],
        "passes": passes,
        "stats": _phase_stats(passes, attempts),
    }


def _phase_error(phase: dict[str, Any]) -> str:
    """Причина провала фазы: последняя ошибка попытки, иначе общий статус."""
    for attempt in reversed(phase.get("attempts") or []):
        if attempt.get("error"):
            return str(attempt["error"])
    return str(phase.get("error") or "all routes failed")


def _phase_class_label(phase: dict[str, Any]) -> str:
    """Метка класса провала для текста ошибки: infra честно зовётся unconfirmed."""
    klass = phase.get("error_class")
    if klass == "infra":
        return "infra/unconfirmed"
    return str(klass or "unknown")


def read_phase_answer(out_dir: Path, route_name: str) -> str:
    """Финальный ответ маршрута (его пишет run_chain.write_route_outputs).

    out_dir смонтирован в недоверенный контейнер: симлинк
    route-<name>-answer.md -> /host/file читать нельзя. run_chain._read_no_follow
    открывает каждый компонент пути O_NOFOLLOW и только S_ISREG; симлинк/каталог
    дают OSError -> пустой ответ -> контрактный ReviewFixRunError.
    """
    path = out_dir / f"route-{route_name}-answer.md"
    try:
        raw = run_chain._read_no_follow(
            path, max_bytes=4 * 1024 * 1024, truncate=True
        )
    except OSError:
        text = ""
    else:
        text = raw.decode("utf-8", errors="replace")
    text = text.strip()
    _require(
        bool(text),
        f"phase produced no final answer ({path.name})",
    )
    return text


def _initial_result() -> dict[str, Any]:
    return {
        "version": RESULT_VERSION,
        "kind": RESULT_KIND,
        "status": "failed",
        "repo": None,
        "pr": None,
        "head_ref": None,
        "head_sha": None,
        "base_sha": None,
        "same_sha_forbidden": True,
        # Шаблон не публикует результат: commit/push делает wiring-слой.
        "committed": False,
        "pushed": False,
        "patch": None,
        "patch_sha256": None,
        "files": [],
        "plan": None,
        "phases": [],
        "error": None,
        # Класс финального провала: "infra" -- провайдер/транспорт (не вина PR);
        # "content" -- пустой answer/patch; None -- успех или провал валидации.
        "error_class": None,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _write_json(path: Path, payload: object) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _default_timeout() -> int:
    """HERMES_TIMEOUT_SECONDS с безопасным дефолтом вместо падения argparse."""
    raw = os.environ.get("HERMES_TIMEOUT_SECONDS", "").strip()
    try:
        return int(raw) if raw else 2700
    except ValueError:
        return 2700


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        required=True,
        help="review-fix-task JSON (output of review_fix_spec.py validate)",
    )
    parser.add_argument(
        "--base",
        required=True,
        help="PR branch checkout exactly at the reviewed head_sha (with .git)",
    )
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--chain", default=str(ROOT / "scripts" / "model_chain.json")
    )
    parser.add_argument(
        "--image", default=os.environ.get("HERMES_IMAGE", run_chain.DEFAULT_IMAGE)
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=_default_timeout(),
    )
    parser.add_argument(
        "--expected-head",
        default="",
        help="live PR head from the workflow; must equal the reviewed head",
    )
    parser.add_argument(
        "--expected-base-sha",
        default="",
        help=(
            "live PR base from the workflow; requires base_sha in the task "
            "and must match it exactly (fail-closed, never recorded unverified)"
        ),
    )
    parser.add_argument("--expected-repo", default="")
    parser.add_argument("--expected-owner", default="")
    parser.add_argument(
        "--disabled-routes", default="", help="comma-separated route names to skip"
    )
    return parser.parse_args(argv)


def _main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    result = _initial_result()
    result_path = out / "review-fix-result.json"
    try:
        task = load_task(
            args.task,
            expected_repo=args.expected_repo or None,
            expected_owner=args.expected_owner or None,
        )
        result.update(
            {
                "repo": task["repo"],
                "pr": task["pr"],
                "head_ref": task["head_ref"],
                "head_sha": task["head_sha"],
                "base_sha": task.get("base_sha"),
            }
        )
        expected_base = args.expected_base_sha.strip()
        if expected_base:
            expected_base = normalize_sha(expected_base, "expected base_sha")
            # Семантика fail-closed: без base_sha в task сверять не с чем,
            # поэтому значение не записывается в результат «как есть».
            _require(
                task.get("base_sha") is not None,
                "task has no base_sha: refusing --expected-base-sha "
                "instead of recording it unverified",
            )
            _require(
                expected_base == task["base_sha"],
                "expected base_sha does not match the task base_sha",
            )

        base = Path(args.base).resolve()
        checkout_head = git_head(base)
        check_exact_head(
            task,
            checkout_head,
            expected_head=args.expected_head.strip() or None,
        )

        routes = load_chain(args.chain, args.disabled_routes)
        seed = run_chain.seed_pin()
        workspace = Path(args.workspace).resolve()

        plan_dir = out / "plan"
        plan = run_phase(
            "plan",
            render_plan_prompt(task),
            routes,
            base=base,
            workspace=workspace,
            out_dir=plan_dir,
            timeout=args.timeout,
            image=args.image,
            seed=seed,
            check=lambda route: read_phase_answer(plan_dir, route["name"]),
        )
        plan_answer = plan.pop("artifact", None)
        result["phases"].append(plan)
        if plan["status"] != "success":
            result["error_class"] = plan.get("error_class")
            raise ReviewFixRunError(
                f"plan phase failed ({_phase_class_label(plan)}): "
                f"{_phase_error(plan)}"
            )

        plan_text = str(plan_answer or "")
        (out / "plan.md").write_text(
            run_chain.redact(plan_text) + "\n", encoding="utf-8"
        )
        result["plan"] = "plan.md"

        implement_dir = out / "implement"

        def check_implement(route: dict[str, Any]) -> dict[str, Any]:
            """Exit=0 недостаточно: должен получиться непустой применимый patch."""
            candidate = implement_dir / "patch.diff"
            candidate.unlink(missing_ok=True)
            patch, files = run_chain.make_patch(base, workspace, candidate)
            return {"patch": str(patch), "files": list(files)}

        implement = run_phase(
            "implement",
            render_implement_prompt(
                task,
                plan_text[:MAX_PLAN_CHARS],
                plan_truncated=len(plan_text) > MAX_PLAN_CHARS,
            ),
            routes,
            base=base,
            workspace=workspace,
            out_dir=implement_dir,
            timeout=args.timeout,
            image=args.image,
            seed=seed,
            check=check_implement,
        )
        implement_artifact = implement.pop("artifact", None)
        result["phases"].append(implement)
        if implement["status"] != "success":
            result["error_class"] = implement.get("error_class")
            raise ReviewFixRunError(
                f"implement phase failed ({_phase_class_label(implement)}): "
                f"{_phase_error(implement)}"
            )
        if not isinstance(implement_artifact, dict):
            raise ReviewFixRunError("implement phase returned no patch artifact")

        patch_path = out / "patch.diff"
        patch_path.unlink(missing_ok=True)
        shutil.copyfile(Path(implement_artifact["patch"]), patch_path)
        result.update(
            {
                "status": "success",
                "patch": patch_path.name,
                "patch_sha256": run_chain.sha256(patch_path),
                "files": list(implement_artifact["files"]),
                "error": None,
            }
        )
        return 0
    except (ReviewFixRunError, run_chain.ChainError, OSError, ValueError) as exc:
        result["status"] = "failed"
        result["error"] = run_chain.redact(
            f"{type(exc).__name__}: {exc}"
        )[:2000]
        return 1
    except Exception as exc:  # noqa: BLE001
        # Всегда оставляем result-артефакт: wiring не должен разбирать traceback.
        result["status"] = "failed"
        result["error"] = run_chain.redact(
            f"{type(exc).__name__}: {exc}"
        )[:2000]
        return 1
    finally:
        _write_json(result_path, result)


def main(argv: list[str] | None = None) -> int:
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
