#!/usr/bin/env python3
"""Единый JSON task-spec агентского прогона: нормализация и валидация.

Один формат для issue-, PR-fix- и meta-review-контура: ``fah-core dispatch``
кладёт в него любое событие, а reusable workflow ``task-runner.yml`` получает
ровно этот JSON. Модуль ничего не запускает и не ходит в GitHub API -- его
зона только вход:

  * принять каноническую спеку или совместимый review-fix payload
    (fah-manage-settings#138 / fah-work#80) и привести к одной схеме;
  * проверить exact 40-hex SHA, ``owner/name``, положительные issue/pr по
    kind, masked-тексты без запрещённых секрет-форм и token_scope не шире
    минимально необходимого;
  * собрать детерминированный task-контекст (prompt) для цепочки моделей;
  * запретить считать прогон успешным, если новый head совпал с исходным.

Каноническая схема::

    {"kind": "issue"|"pr-fix"|"meta-review",   // "failed-pr" = alias pr-fix
     "repo": "owner/name",
     "issue": int|null, "pr": int|null,
     "base_sha": "<40hex>", "head_sha": "<40hex>"|null,
     "head_ref": "<branch>"|null,
     "spec": {"title": str, "summary": str, "points": [str],
              "instruction": str, "capped": bool,
              "review_run_id": int|null,
              "details_url": str|null}|null,
     "constraints": {"no_repeat_sha": bool, "max_attempts": int},
     "token_scope": {"contents": "read"|"write",
                     "pull_requests": "read"|"write",
                     "actions": "read"}}

Правила по kind:
  * issue -- обязателен issue; pr/head_sha/head_ref обязаны быть null;
  * pr-fix -- обязательны pr, head_sha, head_ref и spec; issue обязан быть null;
  * meta-review -- обязательны pr, head_sha и spec; issue обязан быть null,
    head_ref опционален. Spec несёт весь контракт producer'а (fah-verify
    meta_review_task.py: title/summary/points/instruction/capped/
    review_run_id/details_url) и хотя бы один finding; token_scope -- не
    шире pull_requests:write (+ actions: read), contents только read.

``failed-pr`` -- alias ``pr-fix`` (так стадию называет план T128): принимается
на входе и канонизируется в ``pr-fix``, чтобы у контракта было одно имя.

Совместимость: плоская спека merger'а (``kind=review-fix-spec``), обёртка
``review_fix_spec`` и core-событие ``{repo, pr, head_sha, head_ref, base_sha,
spec}`` принимаются как ``kind=pr-fix``. В compat-режиме лишние поля
envelope игнорируются (их несут старые producer'ы), а отсутствующий base_sha
допускается -- прогон, которому он нужен, падает позже явно. ``emitted``
(если задан) обязан быть true; ``capped=true`` или ``action=cap-reached`` --
отказ.

Ошибки никогда не повторяют значения: только имя поля и метку запрещённой
формы (например ``github-token``). Иначе валидатор сам стал бы утечкой.

CLI::

  task_spec.py validate --spec spec.json --out-dir out \\
      [--expected-owner free-autonomy-harness]
  task_spec.py from-review-fix --spec review-fix-spec.json --out-dir out \\
      [--base-sha SHA] [--expected-owner OWNER] \\
      [--contents read|write] [--pull-requests read|write]
  task_spec.py context --spec out/task-spec.json --out-dir out
  task_spec.py new-head --old SHA --new SHA
  task_spec.py push-ref --head-ref BR --checkout-ref BR \\
      --pr-json pr.json --repo-json repo.json [--expected-head SHA]
  task_spec.py artifact-locator --locator '{"run_id": 1, "name": "x"}'
"""
from __future__ import annotations

import argparse
import errno
import json
import re
import stat
import sys
from pathlib import Path
from typing import Any

try:  # imported as ``scripts.task_spec`` from the repo root
    from scripts.json_bounds import loads_bounded, read_regular_bytes
except ImportError:  # pragma: no cover - direct scripts dir import
    from json_bounds import loads_bounded, read_regular_bytes

MAX_SPEC_BYTES = 65536
# Как у merger'а (#138): title и summary режутся одним лимитом 2000.
MAX_TITLE_CHARS = 2000
MAX_SUMMARY_CHARS = 2000
MAX_POINT_CHARS = 2000
MAX_POINTS = 20
MAX_INSTRUCTION_CHARS = 4000
MAX_TOTAL_TEXT_CHARS = 32000
MAX_ATTEMPTS = 10

KINDS = ("issue", "pr-fix", "meta-review")
# План T128 называет failed-PR стадию "failed-pr": принимаем это имя как
# alias того же kind. Каноническая форма на выходе -- всегда pr-fix.
KIND_ALIASES = {"failed-pr": "pr-fix"}
ACCEPTED_KINDS = KINDS + tuple(KIND_ALIASES)
SPEC_KIND = "review-fix-spec"
COMPAT_KINDS = (SPEC_KIND, "review-fix")

# Ветки, в которые push запрещён всегда, даже если спека просит иное.
PROTECTED_BRANCHES = frozenset({"main", "master"})

TOP_LEVEL_FIELDS = frozenset(
    {
        "kind",
        "repo",
        "issue",
        "pr",
        "base_sha",
        "head_sha",
        "head_ref",
        "spec",
        "constraints",
        "token_scope",
    }
)
SPEC_FIELDS = frozenset(
    {
        "title",
        "summary",
        "points",
        "instruction",
        "capped",
        "review_run_id",
        "details_url",
    }
)
CONSTRAINT_FIELDS = frozenset({"no_repeat_sha", "max_attempts"})
TOKEN_SCOPE_FIELDS = frozenset({"contents", "pull_requests", "actions"})

# Без "$": он матчит позицию перед завершающим \n, поэтому "a"*40 + "\n"
# прошёл бы fullmatch. Все шаблоны ниже используются только с fullmatch.
SHA_RE = re.compile(r"[0-9a-f]{40}")
OWNER_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,100}")
REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
URL_RE = re.compile(r"https?://[^\s]+")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
ARTIFACT_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}")

# Формы, которые не должны встречаться в текстах задачи. Masked-текст уже
# прошёл redaction у producer'а, но это независимая проверка: незнакомая
# форма могла не замаскироваться, и тогда её отвергает runner.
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
# Присваивание секрет-подобного имени с непустым значением: ``TOKEN=abc...``.
SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b([A-Z0-9_]*(?:API_?KEY|TOKEN|SECRET|PASSWORD|PASSWD|PRIVATE_KEY|CREDENTIAL)[A-Z0-9_]*)"
    r"\s*[:=]\s*(\S{8,})"
)

# Потолок token_scope по kind: write разрешён только там, где прогону он
# действительно нужен (push нового head на ветку PR, комментарий к PR).
WRITE_ALLOWED = {
    "issue": frozenset(),
    "pr-fix": frozenset({("contents", "write"), ("pull_requests", "write")}),
    "meta-review": frozenset({("pull_requests", "write")}),
}

# Review-fix прогон правит ветку PR (push нового head) и читает PR/actions:
# минимальный scope для контура. CLI (--contents/--pull-requests) может его
# сузить; потолок по kind по-прежнему проверяет _normalize_token_scope.
DEFAULT_REVIEW_FIX_TOKEN_SCOPE = {
    "contents": "write",
    "pull_requests": "read",
    "actions": "read",
}

NO_REPEAT_RULE = (
    "Не повторять SHA: новый head обязан отличаться от исходного head_sha; "
    "прогон, оставивший тот же SHA, считается неуспешным."
)


class TaskSpecError(ValueError):
    """Task-spec не прошёл нормализацию/валидацию."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TaskSpecError(message)


def _describe(value: object) -> str:
    """Безопасное описание значения: тип, но никогда сам текст.

    Значение может оказаться незамаскированным секретом, поэтому в ошибку
    оно не попадает даже частично.
    """
    if value is None:
        return "missing"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "str"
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


def _safe_name(name: object) -> str:
    """Имя поля для сообщения об ошибке: без риска утечки.

    Ключ JSON -- тоже значение: он может быть токеном или длинной строкой.
    Печатаем только короткие identifier-имена, которые сами не похожи на
    секрет.
    """
    text = str(name)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,39}", text):
        return "<non-identifier key>"
    if find_forbidden_forms(text):
        return "<redacted key>"
    return text


def _safe_ref(value: object) -> str:
    """Ref для сообщения об ошибке: имя ветки может оказаться секрет-строкой."""
    text = str(value or "")
    if not text:
        return "<empty>"
    if find_forbidden_forms(text):
        return "<redacted ref>"
    return text[:200]


def _check_unknown(mapping: dict[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = [key for key in mapping if key not in allowed]
    if not unknown:
        return
    shown = ", ".join(_safe_name(key) for key in unknown[:5])
    more = "" if len(unknown) <= 5 else f" (+{len(unknown) - 5} more)"
    raise TaskSpecError(f"unknown field(s) in {where}: {shown}{more}")


def _text(value: object, field: str, *, max_chars: int) -> str:
    _require(
        isinstance(value, str),
        f"{field} must be a string (got {_describe(value)})",
    )
    assert isinstance(value, str)
    _require(CONTROL_RE.search(value) is None, f"{field} contains control characters")
    _require(len(value) <= max_chars, f"{field} exceeds {max_chars} characters")
    forms = find_forbidden_forms(value)
    _require(
        not forms,
        f"{field} contains a forbidden form: {', '.join(forms)}",
    )
    return value


def _sha(value: object, field: str) -> str:
    """Exact 40-hex lowercase SHA; сокращённые/верхние формы отвергаются."""
    _require(
        isinstance(value, str),
        f"{field} must be an exact 40-hex lowercase commit SHA "
        f"(got {_describe(value)})",
    )
    assert isinstance(value, str)
    _require(
        SHA_RE.fullmatch(value) is not None,
        f"{field} must be an exact 40-hex lowercase commit SHA",
    )
    _require(set(value) != {"0"}, f"{field} is the null SHA (all zeroes), not a commit")
    return value


def _optional_sha(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _sha(value, field)


def _positive_int(value: object, field: str) -> int:
    _require(
        type(value) is int,
        f"{field} must be a positive integer (got {_describe(value)})",
    )
    assert isinstance(value, int)
    _require(value > 0, f"{field} must be a positive integer")
    return value


def _optional_positive_int(value: object, field: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, field)


def _repo(value: object, expected_owner: str | None) -> str:
    _require(isinstance(value, str), "repo must be 'owner/name'")
    assert isinstance(value, str)
    owner, sep, name = value.partition("/")
    _require(
        bool(sep) and "/" not in name
        and OWNER_RE.fullmatch(owner) is not None
        and NAME_RE.fullmatch(name) is not None,
        "repo must be 'owner/name'",
    )
    # "." и ".." -- зарезервированные path-компоненты, не имена репозиториев.
    _require(name not in (".", ".."), "repo must be 'owner/name'")
    if expected_owner:
        _require(
            owner.casefold() == expected_owner.casefold(),
            "repo owner does not match the expected owner",
        )
    return value


def _ref(value: object, field: str) -> str:
    _require(
        isinstance(value, str),
        f"{field} must be a git branch name (got {_describe(value)})",
    )
    assert isinstance(value, str)
    ref = value.strip()
    _require(
        bool(ref) and REF_RE.fullmatch(ref) is not None,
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
        and all(not component.endswith((".", ".lock")) for component in components),
        f"{field} is not a valid git branch name",
    )
    return ref


def _optional_ref(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _ref(value, field)


def _optional_url(value: object, field: str) -> str | None:
    if value is None or value == "":
        return None
    _require(
        isinstance(value, str),
        f"{field} must be an http(s) URL or null (got {_describe(value)})",
    )
    assert isinstance(value, str)
    _require(len(value) <= 2000, f"{field} exceeds 2000 characters")
    forms = find_forbidden_forms(value)
    _require(not forms, f"{field} contains a forbidden form: {', '.join(forms)}")
    _require(URL_RE.fullmatch(value) is not None, f"{field} must be an http(s) URL")
    return value


def _normalize_spec(value: object, kind: str) -> dict[str, Any] | None:
    if value is None:
        return None
    _require(
        isinstance(value, dict),
        f"spec must be a JSON object or null (got {_describe(value)})",
    )
    assert isinstance(value, dict)
    _check_unknown(value, SPEC_FIELDS, "spec")

    title = _text(value.get("title", ""), "spec.title", max_chars=MAX_TITLE_CHARS)
    summary = _text(
        value.get("summary", ""), "spec.summary", max_chars=MAX_SUMMARY_CHARS
    )
    points_raw = value.get("points", [])
    _require(
        isinstance(points_raw, list),
        f"spec.points must be a list of strings (got {_describe(points_raw)})",
    )
    assert isinstance(points_raw, list)
    _require(
        len(points_raw) <= MAX_POINTS,
        f"spec.points has more than {MAX_POINTS} items",
    )
    points = []
    for index, item in enumerate(points_raw):
        point = _text(item, f"spec.points[{index}]", max_chars=MAX_POINT_CHARS)
        # Пустой пункт -- не пункт: он попал бы в prompt строкой "- ".
        _require(point.strip() != "", f"spec.points[{index}] must not be empty")
        points.append(point)
    instruction = _text(
        value.get("instruction", ""),
        "spec.instruction",
        max_chars=MAX_INSTRUCTION_CHARS,
    )
    capped = value.get("capped", False)
    _require(
        type(capped) is bool,
        f"spec.capped must be a boolean (got {_describe(capped)})",
    )
    _require(
        not capped,
        "spec.capped is set (review-fix cap reached): refusing to run a capped task",
    )
    review_run_id = _optional_positive_int(
        value.get("review_run_id"), "spec.review_run_id"
    )
    details_url = _optional_url(value.get("details_url"), "spec.details_url")

    total = len(title) + len(summary) + len(instruction) + sum(len(p) for p in points)
    _require(
        total <= MAX_TOTAL_TEXT_CHARS,
        f"spec text exceeds {MAX_TOTAL_TEXT_CHARS} characters in total",
    )
    return {
        "title": title,
        "summary": summary,
        "points": points,
        "instruction": instruction,
        "capped": capped,
        "review_run_id": review_run_id,
        "details_url": details_url,
    }


def _normalize_constraints(value: object, *, has_head: bool) -> dict[str, Any]:
    if value is None:
        return {"no_repeat_sha": has_head, "max_attempts": 1}
    _require(
        isinstance(value, dict),
        f"constraints must be a JSON object or null (got {_describe(value)})",
    )
    assert isinstance(value, dict)
    _check_unknown(value, CONSTRAINT_FIELDS, "constraints")

    no_repeat = value.get("no_repeat_sha")
    if no_repeat is None:
        no_repeat = has_head
    else:
        _require(
            type(no_repeat) is bool,
            f"constraints.no_repeat_sha must be a boolean (got {_describe(no_repeat)})",
        )
        if has_head:
            _require(
                no_repeat,
                "constraints.no_repeat_sha must be true when head_sha is present",
            )
    max_attempts = value.get("max_attempts")
    if max_attempts is None:
        max_attempts = 1
    else:
        _require(
            type(max_attempts) is int,
            "constraints.max_attempts must be an integer",
        )
        _require(
            1 <= max_attempts <= MAX_ATTEMPTS,
            f"constraints.max_attempts must be between 1 and {MAX_ATTEMPTS}",
        )
    return {"no_repeat_sha": bool(no_repeat), "max_attempts": int(max_attempts)}


def _normalize_token_scope(value: object, kind: str) -> dict[str, str]:
    scope = {"contents": "read", "pull_requests": "read", "actions": "read"}
    if value is not None:
        _require(
            isinstance(value, dict),
            f"token_scope must be a JSON object or null (got {_describe(value)})",
        )
        assert isinstance(value, dict)
        _check_unknown(value, TOKEN_SCOPE_FIELDS, "token_scope")
        for field in ("contents", "pull_requests"):
            if field in value:
                raw = value[field]
                _require(
                    raw == "read" or raw == "write",
                    f"token_scope.{field} must be 'read' or 'write'",
                )
                scope[field] = raw
        if "actions" in value:
            raw = value["actions"]
            _require(
                raw == "read",
                "token_scope.actions must be 'read' (actions write is never granted)",
            )
    for field, level in sorted(scope.items()):
        if level != "write":
            continue
        _require(
            (field, level) in WRITE_ALLOWED[kind],
            f"token_scope.{field}=write is not allowed for kind={kind}",
        )
    return scope


def _compat_spec(data: dict[str, Any]) -> dict[str, Any]:
    """Плоская/вложенная review-fix спека -> вид канонического spec."""
    emitted = data.get("emitted")
    if emitted is not None:
        # 0/"false" и прочие truthy-строки -- не сигнал: принимаем только true.
        _require(
            emitted is True,
            "review-fix signal was not emitted (emitted is not true)",
        )
    inner = data.get("spec")
    inner = inner if isinstance(inner, dict) else {}
    capped = inner.get("capped", data.get("capped", False))
    # Контракт merger'а (#80): отказ и при capped=true, и при
    # action=cap-reached (cap исчерпан, даже если capped не выставлен).
    action = inner.get("action", data.get("action"))
    if action == "cap-reached":
        capped = True
    return {
        "title": inner.get("title", data.get("title", "")),
        "summary": inner.get("summary", data.get("summary", "")),
        "points": inner.get("points", data.get("points", [])),
        "instruction": inner.get("instruction", data.get("instruction", "")),
        "capped": capped,
        # Producer пишет 0, когда run id неизвестен: это null, а не id.
        "review_run_id": (
            inner.get("review_run_id", data.get("review_run_id")) or None
        ),
        "details_url": inner.get(
            "details_url",
            data.get("review_details_url", data.get("details_url")),
        ),
    }


def _candidate(payload: object) -> tuple[dict[str, Any], bool]:
    """Payload -> (данные, compat).

    Compat -- старые review-fix producer'ы: их envelope несёт лишние поля, а
    спека может быть плоской. Каноническая форма (kind из ACCEPTED_KINDS:
    KINDS + alias failed-pr) строгая.
    """
    _require(
        isinstance(payload, dict),
        f"task-spec must be a JSON object (got {_describe(payload)})",
    )
    assert isinstance(payload, dict)
    inner = payload.get("review_fix_spec")
    if isinstance(inner, dict):
        merged = dict(inner)
        for key in ("repo", "pr", "issue", "head_sha", "head_ref", "base_sha"):
            if merged.get(key) is None and payload.get(key) is not None:
                merged[key] = payload[key]
        return merged, True
    kind = payload.get("kind")
    if kind in COMPAT_KINDS:
        return payload, True
    if kind in ACCEPTED_KINDS:
        return payload, False
    if kind is None and payload.get("pr") is not None and (
        "spec" in payload or "head_sha" in payload or "title" in payload
    ):
        return payload, True
    raise TaskSpecError(
        "task-spec must have kind=issue|pr-fix|failed-pr|meta-review or be a "
        "review-fix payload (kind=review-fix-spec / review_fix_spec / "
        "{repo, pr, head_sha, head_ref, base_sha, spec})"
    )


def extract_spec(payload: object) -> dict[str, Any]:
    """Достать спеку из payload без полной валидации (для поиска в artifact).

    Возвращает исходный объект (или развёрнутую обёртку ``review_fix_spec``),
    если это вообще может быть task-spec. Полную проверку делает
    :func:`normalize_task_spec`.
    """
    data, _compat = _candidate(payload)
    return data


def normalize_task_spec(
    payload: object, *, expected_owner: str | None = None
) -> dict[str, Any]:
    """Проверить payload и вернуть каноническую спеку (детерминированный dict)."""
    data, compat = _candidate(payload)
    if not compat:
        _check_unknown(data, TOP_LEVEL_FIELDS, "task-spec")

    kind = "pr-fix" if compat else KIND_ALIASES.get(data["kind"], data["kind"])

    repo = _repo(data.get("repo"), expected_owner)
    issue = _optional_positive_int(data.get("issue"), "issue")
    pr = _optional_positive_int(data.get("pr"), "pr")
    if kind == "issue":
        _require(issue is not None, "issue is required for kind=issue")
        _require(pr is None, "pr must be null for kind=issue")
    else:
        _require(pr is not None, f"pr is required for kind={kind}")
        # Контракт {issue/pr}: у PR-видов issue-режимных полей нет. Оба
        # сразу -- неоднозначный payload, а не «PR относится к issue».
        _require(issue is None, f"issue must be null for kind={kind}")

    base_sha = data.get("base_sha")
    if base_sha is None and compat:
        normalized_base: str | None = None
    else:
        normalized_base = _sha(base_sha, "base_sha")

    head_sha = _optional_sha(data.get("head_sha"), "head_sha")
    head_ref = _optional_ref(data.get("head_ref"), "head_ref")
    if kind == "issue":
        _require(
            head_sha is None and head_ref is None,
            "head_sha/head_ref must be null for kind=issue",
        )
    elif kind == "pr-fix":
        _require(head_sha is not None, "head_sha is required for kind=pr-fix")
        _require(head_ref is not None, "head_ref is required for kind=pr-fix")
    else:  # meta-review
        _require(head_sha is not None, "head_sha is required for kind=meta-review")

    raw_spec = _compat_spec(data) if compat else data.get("spec")
    if kind == "meta-review":
        # Meta-review -- review-задача: спека обязана нести весь контракт
        # producer'а, иначе прогон пойдёт без findings. Отсутствие ключа --
        # отказ, а не пустое значение по умолчанию.
        _require(
            isinstance(raw_spec, dict),
            f"spec is required for kind={kind}",
        )
        assert isinstance(raw_spec, dict)
        missing = sorted(SPEC_FIELDS - set(raw_spec))
        _require(
            not missing,
            f"spec is missing required field(s) for kind={kind}: "
            + ", ".join(missing),
        )
    spec = _normalize_spec(raw_spec, kind)
    if kind in ("pr-fix", "meta-review"):
        _require(spec is not None, f"spec is required for kind={kind}")
    if kind == "meta-review":
        assert spec is not None
        _require(
            bool(spec["title"].strip())
            or bool(spec["summary"].strip())
            or bool(spec["points"]),
            "spec has no findings for kind=meta-review: "
            "title, summary and points are all empty",
        )

    constraints = _normalize_constraints(
        data.get("constraints"), has_head=head_sha is not None
    )
    token_scope = _normalize_token_scope(data.get("token_scope"), kind)

    return {
        "kind": kind,
        "repo": repo,
        "issue": issue,
        "pr": pr,
        "base_sha": normalized_base,
        "head_sha": head_sha,
        "head_ref": head_ref,
        "spec": spec,
        "constraints": constraints,
        "token_scope": token_scope,
    }


def from_review_fix(
    payload: object,
    *,
    base_sha: str | None = None,
    token_scope: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Нормализовать review-fix payload/спеку в канонический pr-fix task-spec.

    Merger/core шлют masked review-fix спеку без ``base_sha`` (merger) или с
    ним (core). ``base_sha`` аргумента и спеки обязаны совпадать, если заданы
    оба; молча выбирать одну из двух величин нельзя. Одна попытка на
    dispatch (``max_attempts: 1``): cap и ретраи считает core/merger, work не
    ретраит.
    """
    spec = normalize_task_spec(payload)
    _require(
        spec["kind"] == "pr-fix",
        f"review-fix envelope must be kind=pr-fix (got {spec['kind']})",
    )
    argument_base = _sha(base_sha, "base_sha") if base_sha is not None else None
    spec_base = spec["base_sha"]
    if argument_base is not None and spec_base is not None:
        _require(
            argument_base == spec_base,
            "base_sha from the argument does not match the spec base_sha",
        )
    resolved_base = argument_base if argument_base is not None else spec_base
    _require(
        resolved_base is not None,
        "base_sha is required for the run: pass --base-sha or include it in the spec",
    )

    scope = dict(DEFAULT_REVIEW_FIX_TOKEN_SCOPE)
    if token_scope is not None:
        _require(
            isinstance(token_scope, dict),
            f"token_scope must be a JSON object (got {_describe(token_scope)})",
        )
        scope.update(token_scope)

    result = {
        "kind": "pr-fix",
        "repo": spec["repo"],
        "issue": spec["issue"],
        "pr": spec["pr"],
        "base_sha": resolved_base,
        "head_sha": spec["head_sha"],
        "head_ref": spec["head_ref"],
        "spec": spec["spec"],
        "constraints": {"no_repeat_sha": True, "max_attempts": 1},
        "token_scope": _normalize_token_scope(scope, "pr-fix"),
    }
    # Self-check: результат обязан пройти ту же нормализацию, что и вход.
    return normalize_task_spec(result)


def task_outputs(spec: dict[str, Any]) -> dict[str, Any]:
    """key=value outputs для validate/from-review-fix -- одна форма для обоих."""
    if spec["kind"] == "issue":
        checkout_ref = spec["base_sha"]
    else:
        checkout_ref = spec["head_ref"] or f"refs/pull/{spec['pr']}/head"
    return {
        "kind": spec["kind"],
        "repo": spec["repo"],
        "repo_name": spec["repo"].split("/", 1)[1],
        "issue": spec["issue"] if spec["issue"] is not None else "",
        "pr": spec["pr"] if spec["pr"] is not None else "",
        "base_sha": spec["base_sha"] or "",
        "head_sha": spec["head_sha"] or "",
        "head_ref": spec["head_ref"] or "",
        "has_spec": "true" if spec["spec"] is not None else "false",
        "contents": spec["token_scope"]["contents"],
        "pull_requests": spec["token_scope"]["pull_requests"],
        "actions": spec["token_scope"]["actions"],
        "checkout_ref": checkout_ref,
        "checkout_sha": spec["head_sha"] or spec["base_sha"] or "",
    }


def _write_task_spec(out_dir: Path, spec: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "task-spec.json").write_text(
        json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _print_task_outputs(spec: dict[str, Any]) -> None:
    for key, value in task_outputs(spec).items():
        print(f"{key}={value}")


def assert_new_head(old: object, new: object) -> str:
    """Новый head обязан отличаться от исходного; возвращает новый SHA."""
    old_sha = _sha(old, "old head")
    new_sha = _sha(new, "new head")
    _require(
        old_sha != new_sha,
        "new head equals the reviewed head: the run must produce a different commit",
    )
    return new_sha


def assert_push_ref(
    head_ref: object,
    *,
    pr_head_ref: object,
    checkout_ref: object,
    default_branch: object,
    pr_state: object = None,
    pr_head_sha: object = None,
    expected_head: object = None,
) -> str:
    """Push разрешён только в живую head-ветку PR, не в protected/default.

    ``head_ref`` -- ветка из task-spec, ``pr_head_ref`` -- ``head.ref`` из
    ``GET /pulls/<pr>``, ``checkout_ref`` -- ветка текущего checkout'а target,
    ``default_branch`` -- ``default_branch`` репозитория. Любое расхождение
    или защищённое имя -- отказ: спека не может переопределить allowlist.

    ``pr_state`` -- ``state`` живого PR: push в closed/merged PR запрещён.
    ``pr_head_sha``/``expected_head`` -- ``head.sha`` PR и исходный head из
    task-spec: если ветка уехала после checkout'а, push запрещён. Значения
    SHA в ошибку не попадают.
    """
    head = _ref(head_ref, "head_ref")
    pr_head = _ref(pr_head_ref, "PR head ref")
    default = _ref(default_branch, "repository default branch")
    checkout = str(checkout_ref or "").strip()
    _require(
        pr_state == "open",
        "PR is not open: refusing to push to a closed or merged PR",
    )
    if expected_head is not None:
        _require(
            pr_head_sha == expected_head,
            "PR head moved since the task spec: refusing to push",
        )
    # refs/heads/<name> -- та же ветка; protected-сравнение по короткому имени.
    short = head[len("refs/heads/"):] if head.startswith("refs/heads/") else head
    _require(
        short.casefold() not in PROTECTED_BRANCHES,
        f"head_ref {_safe_ref(short)} is a protected branch (main/master): "
        "push is not allowed",
    )
    _require(
        head != default,
        f"head_ref {_safe_ref(head)} is the repository default branch "
        f"({_safe_ref(default)}): push is not allowed",
    )
    _require(
        head == pr_head,
        f"head_ref {_safe_ref(head)} does not match the live PR head ref "
        f"{_safe_ref(pr_head)}: refusing to push to a foreign branch",
    )
    _require(
        checkout == head,
        f"head_ref {_safe_ref(head)} does not match the checked-out ref "
        f"{_safe_ref(checkout)}: refusing to push a branch that was not checked out",
    )
    return head


def build_context(spec: dict[str, Any]) -> dict[str, Any]:
    """Детерминированный task-контекст: короткая task-карточка + prompt."""
    kind = spec["kind"]
    repo = spec["repo"]
    spec_data = spec.get("spec") or {}
    title = spec_data.get("title") or f"{kind} {repo}"
    lines = [f"# Задача: {title}", ""]
    lines.append(f"- kind: {kind}")
    lines.append(f"- repo: {repo}")
    if spec.get("issue"):
        lines.append(f"- issue: #{spec['issue']}")
    if spec.get("pr"):
        lines.append(f"- PR: #{spec['pr']}")
    if spec.get("base_sha"):
        lines.append(f"- base: {spec['base_sha']}")
    if spec.get("head_sha"):
        head = spec["head_sha"]
        if spec.get("head_ref"):
            head += f" ({spec['head_ref']})"
        lines.append(f"- head: {head}")
    scope = spec["token_scope"]
    lines.append(
        "- token scope: "
        f"contents={scope['contents']}, "
        f"pull_requests={scope['pull_requests']}, "
        f"actions={scope['actions']}"
    )
    summary = spec_data.get("summary") or ""
    if summary:
        lines += ["", "## Summary", "", summary]
    points = spec_data.get("points") or []
    if points:
        lines += ["", "## Points", ""]
        lines += [f"{index}. {point}" for index, point in enumerate(points, 1)]
    instruction = spec_data.get("instruction") or ""
    if instruction:
        lines += ["", "## Instruction", "", instruction]
    lines += ["", "## Constraints", ""]
    if spec.get("head_sha"):
        lines.append(f"- {NO_REPEAT_RULE}")
    lines.append(
        f"- Попыток не больше: {spec['constraints']['max_attempts']}."
    )
    lines += [
        "",
        "## Output",
        "",
        "Работай в workspace, который передал runner: правь файлы и не коммить",
        "сам -- patch собирает цепочка.",
    ]
    if kind == "meta-review":
        # Meta-review идёт с contents:read: шаблон не пушит ветку PR,
        # поэтому не обещаем новый head -- только patch по пунктам ревьюера.
        lines.append(
            "Это meta-review по PR: закрой пункты ревьюера; ветку PR не "
            "пушить (token_scope.contents=read)."
        )
    else:
        lines.append(
            "Если задача про PR, новый head должен отличаться от исходного "
            "SHA и учитывать все пункты выше."
        )
    prompt = "\n".join(lines).rstrip() + "\n"
    task = {
        "kind": kind,
        "repo": repo,
        "issue": spec.get("issue"),
        "pr": spec.get("pr"),
        "base_sha": spec.get("base_sha"),
        "head_sha": spec.get("head_sha"),
        "head_ref": spec.get("head_ref"),
        "no_repeat_sha": spec["constraints"]["no_repeat_sha"],
        "max_attempts": spec["constraints"]["max_attempts"],
    }
    return {"task": task, "prompt": prompt}


def parse_artifact_locator(raw: object) -> tuple[int, str]:
    """``spec_artifact``: JSON ``{"run_id": int, "name": str}`` -> (id, name)."""
    _require(
        isinstance(raw, str) and bool(raw.strip()),
        'spec_artifact must be a JSON object: {"run_id": <int>, "name": "<artifact>"}',
    )
    assert isinstance(raw, str)
    try:
        payload = loads_bounded(raw)
    except (ValueError, RecursionError):
        raise TaskSpecError("spec_artifact is not valid JSON") from None
    _require(
        isinstance(payload, dict),
        "spec_artifact must be a JSON object with run_id and name",
    )
    assert isinstance(payload, dict)
    _check_unknown(payload, frozenset({"run_id", "name"}), "spec_artifact")
    run_id = payload.get("run_id")
    if isinstance(run_id, str) and run_id.isdigit():
        run_id = int(run_id)
    _require(
        type(run_id) is int and run_id > 0,
        "spec_artifact.run_id must be a positive integer",
    )
    name = payload.get("name")
    _require(
        isinstance(name, str) and ARTIFACT_NAME_RE.fullmatch(name) is not None,
        "spec_artifact.name must be a valid artifact name ([A-Za-z0-9._-], max 255)",
    )
    assert isinstance(name, str)
    forms = find_forbidden_forms(name)
    _require(
        not forms,
        f"spec_artifact.name contains a forbidden form: {', '.join(forms)}",
    )
    return int(run_id), name


def load_spec_file(path: str | Path) -> Any:
    """Прочитать JSON-файл спеки с лимитом размера (без эха содержимого).

    Размер проверяется ДО чтения (stat), а чтение ограничено
    MAX_SPEC_BYTES+1: огромный файл не попадает в память ни целиком, ни
    при гонке «файл вырос между stat и read».
    """
    spec_path = Path(path)
    try:
        st = spec_path.lstat()
    except OSError as exc:
        raise TaskSpecError(f"cannot read spec file: {type(exc).__name__}") from None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise TaskSpecError("cannot read spec file: not a regular file")
    _require(
        st.st_size <= MAX_SPEC_BYTES,
        f"spec file is too large ({st.st_size} bytes > {MAX_SPEC_BYTES})",
    )
    try:
        with spec_path.open("rb") as handle:
            raw = handle.read(MAX_SPEC_BYTES + 1)
    except OSError as exc:
        raise TaskSpecError(f"cannot read spec file: {type(exc).__name__}") from None
    _require(
        len(raw) <= MAX_SPEC_BYTES,
        f"spec file is too large ({len(raw)} bytes > {MAX_SPEC_BYTES})",
    )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TaskSpecError(
            f"spec is not valid UTF-8 JSON ({type(exc).__name__})"
        ) from None
    try:
        return loads_bounded(text, max_chars=MAX_SPEC_BYTES)
    except json.JSONDecodeError as exc:
        raise TaskSpecError(
            f"spec is not valid JSON: {exc.msg} at line {exc.lineno} "
            f"column {exc.colno}"
        ) from None
    except (ValueError, RecursionError) as exc:
        raise TaskSpecError(
            f"spec is not valid UTF-8 JSON ({type(exc).__name__})"
        ) from None


def _cmd_validate(args: argparse.Namespace) -> int:
    spec = normalize_task_spec(
        load_spec_file(args.spec), expected_owner=args.expected_owner or None
    )
    _write_task_spec(args.out_dir, spec)
    _print_task_outputs(spec)
    return 0


def _cmd_from_review_fix(args: argparse.Namespace) -> int:
    payload = load_spec_file(args.spec)
    owner = args.expected_owner or None
    if owner:
        # Owner проверяется на входной форме: from_review_fix не меняет
        # подпись ради опционального CLI-фильтра.
        normalize_task_spec(payload, expected_owner=owner)
    scope: dict[str, str] = {}
    if args.contents is not None:
        scope["contents"] = args.contents
    if args.pull_requests is not None:
        scope["pull_requests"] = args.pull_requests
    spec = from_review_fix(
        payload,
        base_sha=args.base_sha or None,
        token_scope=scope or None,
    )
    _write_task_spec(args.out_dir, spec)
    _print_task_outputs(spec)
    return 0


def _cmd_context(args: argparse.Namespace) -> int:
    spec = normalize_task_spec(load_spec_file(args.spec))
    context = build_context(spec)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = out_dir / "prompt.txt"
    prompt_path.write_text(context["prompt"], encoding="utf-8")
    (out_dir / "task-context.json").write_text(
        json.dumps(context["task"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"prompt={prompt_path}")
    return 0


def _cmd_new_head(args: argparse.Namespace) -> int:
    print(assert_new_head(args.old, args.new))
    return 0


def _load_json_object(path: Path, what: str) -> dict[str, Any]:
    """Прочитать JSON-объект без эха содержимого (API-payload)."""
    try:
        raw = read_regular_bytes(path, MAX_SPEC_BYTES)
    except OSError as exc:
        if exc.errno == errno.EFBIG:
            raise TaskSpecError(
                f"{what} is too large (> {MAX_SPEC_BYTES} bytes)"
            ) from None
        raise TaskSpecError(f"cannot read {what}: {type(exc).__name__}") from None
    try:
        payload = loads_bounded(raw.decode("utf-8"), max_chars=MAX_SPEC_BYTES)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise TaskSpecError(f"{what} is not valid JSON ({type(exc).__name__})") from None
    _require(isinstance(payload, dict), f"{what} must be a JSON object")
    return payload


def _cmd_push_ref(args: argparse.Namespace) -> int:
    pr = _load_json_object(args.pr_json, "PR payload")
    repo = _load_json_object(args.repo_json, "repository payload")
    head = pr.get("head")
    pr_head_ref = head.get("ref") if isinstance(head, dict) else None
    pr_head_sha = head.get("sha") if isinstance(head, dict) else None
    ref = assert_push_ref(
        args.head_ref,
        pr_head_ref=pr_head_ref,
        checkout_ref=args.checkout_ref,
        default_branch=repo.get("default_branch"),
        pr_state=pr.get("state"),
        pr_head_sha=pr_head_sha,
        expected_head=args.expected_head or None,
    )
    print(f"push ref verified: {_safe_ref(ref)}")
    return 0


def _cmd_artifact_locator(args: argparse.Namespace) -> int:
    run_id, name = parse_artifact_locator(args.locator)
    print(f"artifact_run_id={run_id}")
    print(f"artifact_name={name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="проверить task-spec и записать out/")
    validate.add_argument("--spec", required=True, type=Path)
    validate.add_argument("--out-dir", required=True, type=Path)
    validate.add_argument("--expected-owner", default="")
    validate.set_defaults(func=_cmd_validate)

    from_review = sub.add_parser(
        "from-review-fix",
        help="review-fix payload -> канонический pr-fix task-spec для task-runner",
    )
    from_review.add_argument("--spec", required=True, type=Path)
    from_review.add_argument("--out-dir", required=True, type=Path)
    from_review.add_argument("--base-sha", default="")
    from_review.add_argument("--expected-owner", default="")
    from_review.add_argument("--contents", default=None)
    from_review.add_argument("--pull-requests", default=None)
    from_review.set_defaults(func=_cmd_from_review_fix)

    context = sub.add_parser("context", help="собрать prompt из task-spec")
    context.add_argument("--spec", required=True, type=Path)
    context.add_argument("--out-dir", required=True, type=Path)
    context.set_defaults(func=_cmd_context)

    new_head = sub.add_parser("new-head", help="новый head обязан отличаться")
    new_head.add_argument("--old", required=True)
    new_head.add_argument("--new", required=True)
    new_head.set_defaults(func=_cmd_new_head)

    push_ref = sub.add_parser(
        "push-ref", help="push только в живую head-ветку PR, не в protected/default"
    )
    push_ref.add_argument("--head-ref", required=True)
    push_ref.add_argument("--checkout-ref", required=True)
    push_ref.add_argument("--pr-json", required=True, type=Path)
    push_ref.add_argument("--repo-json", required=True, type=Path)
    push_ref.add_argument("--expected-head", default="")
    push_ref.set_defaults(func=_cmd_push_ref)

    artifact = sub.add_parser("artifact-locator", help="разобрать spec_artifact")
    artifact.add_argument("--locator", required=True)
    artifact.set_defaults(func=_cmd_artifact_locator)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except TaskSpecError as exc:
        print(f"task_spec: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
