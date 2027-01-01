#!/usr/bin/env python3
"""review-fix-спека: валидация на стороне work и task-контекст plan -> head.

Merger (fah-manage-settings) на meta-review reject формирует masked спеку
``review-fix-spec``: exact head, repo/pr/head_ref, masked title/summary/points
и instruction. Cap, ordinal и идемпотентность считает merger -- этот модуль
их не пересчитывает. Его зона -- сторона work:

  * принять спеку как есть (kind=review-fix-spec), из merger-результата
    (``review_fix_spec``) или из core-события repository_dispatch
    ``review-fix``: ``{repo, pr, head_sha, head_ref, base_sha, spec:{title,
    summary, points, instruction, capped, review_run_id, details_url}}``;
  * валидировать и нормализовать её до любого запуска: exact 40-hex
    head/base, ``owner/name`` repo, положительный pr, git-ref и masked-тексты
    без запрещённых секрет-форм;
  * построить task-контекст ``plan -> implement -> новый head``;
  * запретить считать прогон успешным, если новый head совпал с
    ревьюируемым SHA (``assert_new_head``).

Значения запрещённых форм никогда не попадают в текст ошибки: только метка
формы и имя поля, иначе валидатор сам стал бы утечкой.

CLI::

  review_fix_spec.py validate --spec spec.json --out-dir out \\
      [--expected-repo owner/name] [--expected-owner owner] [--base-sha SHA]
  review_fix_spec.py check-new-head --old SHA --new SHA
"""
from __future__ import annotations

import argparse
import errno
import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any

try:  # imported as ``scripts.review_fix_spec`` from the repo root
    from scripts.json_bounds import loads_bounded
except ImportError:  # pragma: no cover - direct scripts dir import
    from json_bounds import loads_bounded

SPEC_VERSION = 1
SPEC_KIND = "review-fix-spec"
TASK_VERSION = 1
TASK_KIND = "review-fix-task"

# Пределы входа: спека приходит из dispatch/artifact и не должна быть
# неограниченной простынёй. Это защита ресурсов, а не merger-side cap сигналов.
MAX_SPEC_BYTES = 65536
MAX_TEXT_CHARS = 8000
MAX_TOTAL_TEXT_CHARS = 32000
MAX_INSTRUCTION_CHARS = 4000
MAX_DETAILS_URL_CHARS = 2048

# Ровно две допустимые формы details URL в flat-спеке: канон merger'а
# (fah-manage-settings#138 пишет ``details_url``) и legacy dispatch-поле
# ``review_details_url``. Других алиасов нет.
DETAILS_URL_FIELDS = ("details_url", "review_details_url")

# Без "$": он матчит позицию перед завершающим \n, поэтому "a"*40 + "\n"
# прошёл бы fullmatch. Все шаблоны ниже используются только с fullmatch.
SHA_RE = re.compile(r"[0-9a-f]{40}")
OWNER_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,100}")
REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}")
URL_RE = re.compile(r"https?://[^\s]+")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

SAME_HEAD_RULE = (
    "Тот же SHA не повторять: новый head обязан отличаться от ревьюируемого "
    "head_sha; прогон, оставивший тот же SHA, считается неуспешным."
)

# Формы, которые не должны встречаться в masked-текстах. Паттерны совпадают
# по смыслу с merger-side маскированием, но здесь они -- independent check:
# merger мог не замаскировать незнакомую форму, и work её отвергает.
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


class ReviewFixSpecError(ValueError):
    """Спека не прошла валидацию или нарушен контракт нового head."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReviewFixSpecError(message)


def _describe(value: object) -> str:
    """Безопасное описание значения: тип и длина, но никогда сам текст.

    Значение может оказаться незамаскированным секретом, поэтому в ошибку
    оно не попадает даже частично.
    """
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
    """Exact 40-hex lowercase SHA; сокращённые/верхние формы отвергаются.

    Без strip: «exact» означает exact -- пробелы и переводы строки вокруг SHA
    тоже невалидны.
    """
    _require(
        isinstance(value, str),
        f"{field} must be an exact 40-hex lowercase commit SHA "
        f"(got {_describe(value)})",
    )
    assert isinstance(value, str)
    text = value
    _require(
        bool(SHA_RE.fullmatch(text)),
        f"{field} must be an exact 40-hex lowercase commit SHA "
        f"(got {_describe(value)})",
    )
    _require(
        set(text) != {"0"},
        f"{field} is the null SHA (all zeroes), not a commit",
    )
    return text


def _validate_ref(value: object, field: str = "head_ref") -> str:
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
    owner = parts[0]
    if expected_owner:
        _require(
            owner.casefold() == str(expected_owner).strip().casefold(),
            f"{field} belongs to a different owner than expected",
        )
    if expected_repo:
        expected = validate_repo(expected_repo, field="expected_repo")
        _require(
            repo.casefold() == expected.casefold(),
            f"{field} does not match expected repository",
        )
    return repo


def _validate_text(
    value: object, field: str, *, limit: int = MAX_TEXT_CHARS
) -> str:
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


def _validate_details_url(value: object, field: str) -> str:
    """http(s) URL прогона ревью: строка, лимит, без control-символов и секретов."""
    _require(
        isinstance(value, str),
        f"{field} must be a string (got {_describe(value)})",
    )
    assert isinstance(value, str)
    url = value.strip()
    _require(bool(url), f"{field} must be a non-empty http(s) URL")
    _require(
        len(url) <= MAX_DETAILS_URL_CHARS,
        f"{field} is too long ({len(url)} chars > {MAX_DETAILS_URL_CHARS})",
    )
    _require(
        not CONTROL_RE.search(url),
        f"{field} contains control characters",
    )
    _require(
        bool(URL_RE.fullmatch(url)),
        f"{field} must be an http(s) URL",
    )
    forbidden = find_forbidden_forms(url)
    _require(
        not forbidden,
        f"{field} contains a forbidden secret form: {', '.join(forbidden)} "
        "(value not echoed)",
    )
    return url


def _resolve_details_url(spec: dict[str, Any]) -> str | None:
    """Единственное details URL из двух допустимых flat-форм.

    ``details_url`` -- канон merger'а, ``review_details_url`` -- обратная
    совместимость dispatch-пути. Обе формы сразу (с непустыми значениями) --
    конфликт: fail-closed, никакого молчаливого выбора. ``None``/пустая
    строка означают отсутствие: merger всегда пишет ключ, даже пустой.
    """
    present: list[tuple[str, object]] = []
    for field in DETAILS_URL_FIELDS:
        value = spec.get(field)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        present.append((field, value))
    _require(
        len(present) <= 1,
        "details_url and review_details_url are both set: "
        "exactly one form is allowed",
    )
    if not present:
        return None
    field, value = present[0]
    return _validate_details_url(value, field)


def extract_spec(payload: object) -> dict[str, Any]:
    """Spec из самого объекта, merger-результата или core-dispatch payload."""
    if isinstance(payload, dict):
        if payload.get("kind") == SPEC_KIND:
            return payload
        inner = payload.get("review_fix_spec")
        if isinstance(inner, dict):
            return inner
        if isinstance(payload.get("spec"), dict) and "repo" in payload:
            return from_dispatch_payload(payload)
    raise ReviewFixSpecError(
        "payload does not contain a review-fix-spec: expected an object with "
        "kind=review-fix-spec, a top-level 'review_fix_spec' object or the "
        "core repository_dispatch 'review-fix' payload "
        "({repo, pr, head_sha, head_ref, base_sha, spec})"
    )


def from_dispatch_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """core repository_dispatch ``review-fix`` -> каноническая spec-форма.

    Контракт core (строгий): ``{"repo","pr","head_sha","head_ref","base_sha",
    "spec":{"title","summary","points","instruction","capped",
    "review_run_id","details_url"}}``. Envelope-поля поднимаются наверх,
    ``details_url`` переименовывается в ``review_details_url``, ``null``
    опциональных полей просто отсутствует. Значения не переписываются:
    их проверяет ``validate_spec``.
    """
    _require(
        isinstance(payload, dict),
        f"dispatch payload must be an object (got {_describe(payload)})",
    )
    inner = payload.get("spec")
    _require(
        isinstance(inner, dict),
        f"dispatch payload 'spec' must be an object (got {_describe(inner)})",
    )
    assert isinstance(inner, dict)

    envelope: dict[str, Any] = {
        "version": SPEC_VERSION,
        "kind": SPEC_KIND,
        "emitted": True,
        "repo": payload.get("repo"),
        "pr": payload.get("pr"),
        "head_sha": payload.get("head_sha"),
        "head_ref": payload.get("head_ref"),
        "title": inner.get("title", ""),
        "summary": inner.get("summary", ""),
        "points": inner.get("points", []),
        "instruction": inner.get("instruction", SAME_HEAD_RULE),
        "capped": inner.get("capped", False),
    }
    if payload.get("base_sha") is not None:
        envelope["base_sha"] = payload.get("base_sha")
    if inner.get("review_run_id") is not None:
        envelope["review_run_id"] = inner.get("review_run_id")
    if inner.get("details_url") is not None:
        envelope["review_details_url"] = inner.get("details_url")
    return envelope


def load_spec(path: str | Path) -> dict[str, Any]:
    """Прочитать JSON-файл спеки с лимитом размера (без эха содержимого).

    Размер проверяется ДО чтения (stat), а чтение ограничено
    MAX_SPEC_BYTES+1: огромный файл не попадает в память ни целиком, ни
    при гонке «файл вырос между stat и read» (как load_task в
    review_fix_run.py).
    """
    spec_path = Path(path)
    st = spec_path.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise OSError(errno.EINVAL, f"{spec_path.name} is not a regular file")
    _require(
        st.st_size <= MAX_SPEC_BYTES,
        f"spec file is too large ({st.st_size} bytes > {MAX_SPEC_BYTES})",
    )
    with spec_path.open("rb") as handle:
        raw = handle.read(MAX_SPEC_BYTES + 1)
    _require(
        len(raw) <= MAX_SPEC_BYTES,
        f"spec file is too large ({len(raw)} bytes > {MAX_SPEC_BYTES})",
    )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        # Байты могут быть не UTF-8; содержимое не эхуем.
        raise ReviewFixSpecError(
            f"spec is not valid UTF-8 JSON ({type(exc).__name__})"
        ) from None
    try:
        payload = loads_bounded(text, max_chars=MAX_SPEC_BYTES)
    except json.JSONDecodeError as exc:
        raise ReviewFixSpecError(
            f"spec is not valid JSON: {exc.msg} at line {exc.lineno} "
            f"column {exc.colno}"
        ) from None
    except (ValueError, RecursionError) as exc:
        # Содержимое не эхуем.
        raise ReviewFixSpecError(
            f"spec is not valid UTF-8 JSON ({type(exc).__name__})"
        ) from None
    return extract_spec(payload)


def validate_spec(
    spec: object,
    *,
    expected_repo: str | None = None,
    expected_owner: str | None = None,
) -> dict[str, Any]:
    """Проверить спеку и вернуть канонический (детерминированный) dict.

    Не пересчитывает cap/ordinal/идемпотентность merger'а: если спека уже
    помечена ``capped``/``cap-reached``, она просто не запускается.
    """
    _require(
        isinstance(spec, dict),
        f"spec must be a JSON object (got {_describe(spec)})",
    )
    assert isinstance(spec, dict)

    _require(
        spec.get("kind") == SPEC_KIND,
        "spec kind must be 'review-fix-spec'",
    )
    version = spec.get("version")
    _require(
        isinstance(version, int)
        and not isinstance(version, bool)
        and version == SPEC_VERSION,
        f"unsupported review-fix-spec version (got {_describe(version)}, "
        f"expected {SPEC_VERSION})",
    )
    _require(
        spec.get("emitted") is True,
        "merger did not emit a spec (emitted is not true)",
    )
    capped = spec.get("capped")
    if capped is not None:
        _require(
            isinstance(capped, bool),
            f"capped must be a boolean (got {_describe(capped)})",
        )
    action = spec.get("action")
    if action is not None:
        _require(
            isinstance(action, str) and bool(action.strip()),
            f"action must be a non-empty string (got {_describe(action)})",
        )
    _require(
        capped is not True and action != "cap-reached",
        "review-fix cap is reached: owner triage is required, refusing to run",
    )

    repo = validate_repo(
        spec.get("repo"),
        expected_repo=expected_repo,
        expected_owner=expected_owner,
    )
    pr = spec.get("pr")
    _require(
        isinstance(pr, int) and not isinstance(pr, bool) and pr > 0,
        f"pr must be a positive integer (got {_describe(pr)})",
    )
    head_sha = normalize_sha(spec.get("head_sha"), "head_sha")
    head_ref = _validate_ref(spec.get("head_ref"), "head_ref")
    base_sha = spec.get("base_sha")
    if base_sha is not None:
        base_sha = normalize_sha(base_sha, "base_sha")

    title = _validate_text(spec.get("title", ""), "title")
    summary = _validate_text(spec.get("summary", ""), "summary")
    _require(
        bool(title.strip()) or bool(summary.strip()),
        "spec has neither title nor summary: nothing to fix",
    )

    raw_points = spec.get("points", [])
    _require(
        isinstance(raw_points, list),
        f"points must be a list (got {_describe(raw_points)})",
    )
    points: list[str] = []
    for index, item in enumerate(raw_points):
        point = _validate_text(item, f"points[{index}]").strip()
        if point:
            points.append(point)

    instruction_raw = spec.get("instruction", SAME_HEAD_RULE)
    instruction = _validate_text(
        instruction_raw, "instruction", limit=MAX_INSTRUCTION_CHARS
    ).strip() or SAME_HEAD_RULE

    total_text = len(title) + len(summary) + len(instruction) + sum(
        len(point) for point in points
    )
    _require(
        total_text <= MAX_TOTAL_TEXT_CHARS,
        f"spec text is too large ({total_text} chars > {MAX_TOTAL_TEXT_CHARS})",
    )

    normalized: dict[str, Any] = {
        "version": SPEC_VERSION,
        "kind": SPEC_KIND,
        # Нормализованная спека сама проходит validate_spec: build_task_context
        # валидирует вход и не должен спотыкаться о собственный output.
        "emitted": True,
        "repo": repo,
        "pr": pr,
        "head_sha": head_sha,
        "head_ref": head_ref,
        "title": title.strip(),
        "summary": summary.strip(),
        "points": points,
        "instruction": instruction,
    }
    if base_sha is not None:
        normalized["base_sha"] = base_sha

    review_run_id = spec.get("review_run_id")
    if review_run_id is not None:
        _require(
            isinstance(review_run_id, int)
            and not isinstance(review_run_id, bool)
            and review_run_id > 0,
            f"review_run_id must be a positive integer "
            f"(got {_describe(review_run_id)})",
        )
        normalized["review_run_id"] = review_run_id

    details_url = _resolve_details_url(spec)
    if details_url is not None:
        normalized["details_url"] = details_url

    signal_ordinal = spec.get("signal_ordinal")
    if signal_ordinal is not None:
        _require(
            isinstance(signal_ordinal, int)
            and not isinstance(signal_ordinal, bool)
            and signal_ordinal >= 1,
            f"signal_ordinal must be an integer >= 1 "
            f"(got {_describe(signal_ordinal)})",
        )
        normalized["signal_ordinal"] = signal_ordinal

    cap = spec.get("cap")
    if cap is not None:
        _require(
            isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1,
            f"cap must be an integer >= 1 (got {_describe(cap)})",
        )
        normalized["cap"] = cap

    return normalized


def build_task_context(
    spec: object, *, base_sha: str | None = None
) -> dict[str, Any]:
    """Task-контекст для issue-less прогона на ветке PR: plan -> implement -> head.

    ``base_sha`` -- коммит базы PR (отдельный от head): аргумент workflow и
    поле спеки должны совпадать, если заданы оба. Exact-head проверка самого
    head_sha делается по живому PR в workflow; запрет «того же SHA» на
    результате проверяет ``assert_new_head``.
    """
    normalized = validate_spec(spec)
    head_sha = normalized["head_sha"]
    spec_base = normalized.get("base_sha")
    base: str | None = None
    if base_sha:
        base = normalize_sha(base_sha, "base_sha")
        _require(
            spec_base is None or base == spec_base,
            f"base_sha {base} does not match spec base_sha {spec_base}",
        )
    elif spec_base:
        base = spec_base

    instruction = normalized["instruction"]
    if SAME_HEAD_RULE not in instruction:
        instruction = f"{instruction} {SAME_HEAD_RULE}".strip()

    return {
        "version": TASK_VERSION,
        "kind": TASK_KIND,
        "repo": normalized["repo"],
        "pr": normalized["pr"],
        "head_ref": normalized["head_ref"],
        "head_sha": head_sha,
        **({"base_sha": base} if base is not None else {}),
        **(
            {"details_url": normalized["details_url"]}
            if "details_url" in normalized
            else {}
        ),
        "same_sha_forbidden": True,
        "phases": [
            {
                "name": "plan",
                "order": 1,
                "goal": (
                    "Прочитать masked meta-review и текущую ветку PR; "
                    "составить план правок по каждому пункту."
                ),
                "inputs": ["review-fix-spec", "pr-branch-checkout"],
                "output": "plan",
            },
            {
                "name": "implement",
                "order": 2,
                "goal": "Выполнить план: правки, тесты, локальные проверки.",
                "input": "plan",
                "output": "patch",
            },
            {
                "name": "new-head",
                "order": 3,
                "goal": (
                    "Закоммитить и опубликовать результат в ветку PR так, "
                    "чтобы head изменился."
                ),
                "input": "patch",
                "output": "new-head",
                "requires_new_head": True,
                "forbid_head_sha": head_sha,
            },
        ],
        "review": {
            "title": normalized["title"],
            "summary": normalized["summary"],
            "points": list(normalized["points"]),
        },
        "instruction": instruction,
    }


def assert_new_head(old_sha: str, new_sha: str) -> str:
    """Новый head обязан отличаться от ревьюируемого; вернуть новый SHA."""
    old = normalize_sha(old_sha, "reviewed head")
    new = normalize_sha(new_sha, "new head")
    _require(
        old != new,
        f"new head equals reviewed head {old}: the same SHA is forbidden",
    )
    return new


def render_prompt(task: dict[str, Any]) -> str:
    """Markdown-промпт агента из task-контекста (без issue)."""
    review = task.get("review") or {}
    lines = [
        f"# Review-fix: {task['repo']}#{task['pr']} ({task['head_ref']})",
        "",
        f"Ревьюируемый head: `{task['head_sha']}`",
        "",
        "## Замечания meta-review (masked)",
        "",
        f"**{review.get('title') or 'reject'}**",
        "",
    ]
    summary = str(review.get("summary") or "").strip()
    if summary:
        lines.extend([summary, ""])
    points = list(review.get("points") or [])
    if points:
        lines.append("Пункты:")
        for point in points:
            if re.match(r"^(?:[-*•]|\d+[.)])\s+", point):
                lines.append(point)
            else:
                lines.append(f"- {point}")
        lines.append("")
    lines.extend(
        [
            "## План работы",
            "",
            "1. plan: " + str(task["phases"][0]["goal"]),
            "2. implement: " + str(task["phases"][1]["goal"]),
            "3. new-head: " + str(task["phases"][2]["goal"]),
            "",
            "## Правила",
            "",
            f"- {task['instruction']}",
            "- Работать только на ветке PR; не создавать issue и не менять "
            "чужие ветки.",
            "- Не печатать секреты, токены и ключи; при отладке маскировать.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _cmd_validate(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    normalized = validate_spec(
        spec,
        expected_repo=args.expected_repo or None,
        expected_owner=args.expected_owner or None,
    )
    task = build_task_context(normalized, base_sha=args.base_sha or None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "review-fix-spec.json", normalized)
    _write_json(out_dir / "review-fix-task.json", task)
    (out_dir / "review-fix-prompt.md").write_text(
        render_prompt(task), encoding="utf-8"
    )

    outputs = {
        "repo": normalized["repo"],
        "repo_name": normalized["repo"].split("/", 1)[1],
        "pr": str(normalized["pr"]),
        "head_sha": normalized["head_sha"],
        "head_ref": normalized["head_ref"],
    }
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as handle:
            for key, value in outputs.items():
                handle.write(f"{key}={value}\n")
    print(
        "review-fix spec ok: "
        f"{normalized['repo']}#{normalized['pr']} head {normalized['head_sha']} "
        f"({normalized['head_ref']}), points {len(normalized['points'])}"
    )
    return 0


def _cmd_check_new_head(args: argparse.Namespace) -> int:
    new_sha = assert_new_head(args.old, args.new)
    print(f"review-fix new head ok: {new_sha} differs from the reviewed head")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser(
        "validate", help="validate/normalize a spec and build the task context"
    )
    validate.add_argument("--spec", required=True, help="JSON file with the spec")
    validate.add_argument("--out-dir", required=True)
    validate.add_argument("--expected-repo", default="")
    validate.add_argument("--expected-owner", default="")
    validate.add_argument("--base-sha", default="")

    check = sub.add_parser(
        "check-new-head", help="fail when the run kept the reviewed head SHA"
    )
    check.add_argument("--old", required=True)
    check.add_argument("--new", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            return _cmd_validate(args)
        return _cmd_check_new_head(args)
    except ReviewFixSpecError as exc:
        print(f"::error::review-fix-spec: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"::error::review-fix-spec: cannot read spec: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
