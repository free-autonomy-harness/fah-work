#!/usr/bin/env python3
"""Request ledger and semantic dedup for the test-user.

The ledger half is a rebuilt materialized view: GitHub is the source of
truth, every run lists GitHub issues, keeps only unresolved requests, and may
use a completed request as a duplicate witness.  No request state is
committed to this repository.

The semantic half (``Fingerprint``, ``Witness``, ``score``, ``decide``) is
pure: it normalizes RU/EN request text, extracts areas/files/deps/versions,
classifies how existing issues were closed, and decides whether a proposed
request is a duplicate.  It never performs I/O and never mutates its input.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


REQUEST_MARKER = "<!-- harness-test-user-request v1"
LEDGER_VERSION = 1
LEDGER_FILENAME = "test-user-ledger.json"
DEDUP_FILENAME = "test-user-dedup.json"

_CREATE_TERMS = {
    "add", "create", "creation", "implement", "добавить", "добавим",
    "реализовать", "создать", "создай", "создание", "создания",
}
_REPOSITORY_TERMS = {
    "repo", "repos", "repository", "репо", "репозиторий", "репозитории",
    "репозиториев", "репозиторию", "репозитория",
}
_KEY_TERMS = {
    "key", "keys", "ключ", "ключа", "ключами", "ключей", "ключи",
}
_KEY_ACTION_TERMS = {
    "add", "change", "manage", "mask", "rotate", "set", "update",
    "добавить", "изменить", "маска", "маскировать", "настроить",
    "поменять", "ротация", "ротировать", "управлять", "управление",
}

_PARENT_RE = re.compile(r"(?m)^Родитель:\s*([^\s#]+)#(\d+)[ \t]*\r?$")
_MARKER_RE = re.compile(
    re.escape(REQUEST_MARKER) + r"\s*(\{.*?\})\s*-->", re.DOTALL
)
_DETAILS_RE = re.compile(
    r"(?ms)^##\s+Что сделать[ \t]*\r?\n(.*?)(?=^##\s+(?:Done when|Мета)\b|\Z)"
)


def _ledger_normalize_text(value: str) -> str:
    """Lower-case, punctuation-insensitive text used for stable fingerprints."""
    text = unicodedata.normalize("NFKC", str(value or "")).lower().replace("ё", "е")
    text = re.sub(r"[^0-9a-zа-я]+", " ", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def normalize_title(value: str, *, alias: str = "") -> str:
    """Normalize a request title and remove project/phase prefixes."""
    text = str(value or "")
    scope = _ledger_normalize_text(alias).replace(" ", "_")
    if scope:
        text = re.sub(rf"^\s*\[\s*{re.escape(scope)}\s*\]\s*", "", text, flags=re.I)
    text = re.sub(r"(?i)\bp\s*\d+(?:\.\d+)?\b", " ", text)
    return _ledger_normalize_text(text)


def _ledger_fingerprint(value: str) -> str:
    """Stable compact SHA-256 fingerprint of normalized text."""
    normalized = _ledger_normalize_text(value)
    return "sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


EMPTY_DETAILS_FINGERPRINT = _ledger_fingerprint("")
MAX_CANONICAL_KEY_LENGTH = 64


def _tokens(value: str) -> set[str]:
    return set(_ledger_normalize_text(value).split())


def infer_legacy_concept(value: str) -> str:
    """Infer a small deterministic concept used to match legacy titles.

    The important distinction is action + object: repository creation and key
    management are different requests even when both belong to the console.
    """
    tokens = _tokens(value)
    has_create = bool(tokens & _CREATE_TERMS)
    has_repository = bool(tokens & _REPOSITORY_TERMS)
    has_key = bool(tokens & _KEY_TERMS)
    if has_create and has_repository:
        return "create_repository"
    if has_create and has_key:
        return "create_key"
    if has_key and (tokens & _KEY_ACTION_TERMS or len(tokens & _KEY_TERMS) == 1):
        return "manage_keys"
    return ""


def _canonical_key_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower().replace("ё", "е")
    text = re.sub(r"[^0-9a-zа-я._]+", "_", text, flags=re.IGNORECASE)
    aliases = {
        "repos": "repository",
        "repo": "repository",
        "creating": "create",
        "creation": "create",
        "keys": "key",
    }
    parts = []
    for part in text.split("."):
        words = [aliases.get(word, word) for word in part.split("_") if word]
        parts.append("_".join(words))
    return ".".join(part for part in parts if part)


def canonical_key(raw_key: str, *, alias: str, title: str = "") -> str:
    """Build a short stable key such as ``console.create_repository``.

    An explicit model-provided key is authoritative.  Semantic inference is
    only a fallback for legacy requests (and for model output without a key),
    so an explicit ``console.repository_settings`` is never silently rewritten
    into a broader concept.
    """
    scope = _ledger_normalize_text(alias).replace(" ", "_")
    key = _canonical_key_text(raw_key)
    if key:
        if scope and not (key == scope or key.startswith(scope + ".")):
            key = f"{scope}.{key}"
        if len(key) > MAX_CANONICAL_KEY_LENGTH:
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
            key = f"{scope}.request_{digest}" if scope else f"request_{digest}"
        return key
    concept = infer_legacy_concept(title)
    if concept:
        return f"{scope}.{concept}" if scope else concept
    suffix = hashlib.sha256(normalize_title(title, alias=alias).encode("utf-8")).hexdigest()[:12]
    return f"{scope}.request_{suffix}" if scope else f"request_{suffix}"


@dataclass(frozen=True)
class RequestIdentity:
    key: str
    title: str
    title_sha256: str
    details_sha256: str

    def as_dict(self) -> dict[str, str]:
        return {
            "key": self.key,
            "title": self.title,
            "title_sha256": self.title_sha256,
            "details_sha256": self.details_sha256,
        }


@dataclass(frozen=True)
class DuplicateResult:
    """Compact explanation of a request that was not created."""

    key: str
    reason: str
    duplicate_of: str

    def as_dict(self) -> dict[str, str]:
        return {
            "key": self.key,
            "reason": self.reason,
            "duplicate_of": self.duplicate_of,
        }


def request_identity(
    task: dict[str, Any],
    *,
    alias: str = "",
    title: str | None = None,
    details: str | None = None,
) -> RequestIdentity:
    """Identity of a proposed test-user request."""
    final_title = str(task.get("title") if title is None else title).strip()
    final_details = str(task.get("details") if details is None else details).strip()
    normalized_title = normalize_title(final_title, alias=alias)
    return RequestIdentity(
        key=canonical_key(str(task.get("key") or ""), alias=alias, title=final_title),
        title=normalized_title,
        title_sha256=_ledger_fingerprint(normalized_title),
        details_sha256=_ledger_fingerprint(final_details),
    )


def render_request_marker(identity: RequestIdentity) -> str:
    """Render the compact machine marker stored in a GitHub issue body."""
    payload = json.dumps(identity.as_dict(), ensure_ascii=False, sort_keys=True)
    return f"{REQUEST_MARKER} {payload} -->"


def parse_request_marker(body: str) -> RequestIdentity | None:
    """Parse a request marker; malformed markers are ignored."""
    match = _MARKER_RE.search(str(body or ""))
    if not match:
        return None
    try:
        data = json.loads(match.group(1))
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    key = str(data.get("key") or "").strip()
    title = str(data.get("title") or "").strip()
    title_sha256 = str(data.get("title_sha256") or "").strip()
    details_sha256 = str(data.get("details_sha256") or "").strip()
    if not key or not title_sha256 or not details_sha256:
        return None
    return RequestIdentity(
        key=key,
        title=title,
        title_sha256=title_sha256,
        details_sha256=details_sha256,
    )


def issue_labels(issue: dict[str, Any]) -> set[str]:
    labels: set[str] = set()
    for item in issue.get("labels") or []:
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip()
        else:
            name = str(item or "").strip()
        if name:
            labels.add(name)
    return labels


def issue_parent(body: str) -> tuple[str, int] | None:
    match = _PARENT_RE.search(str(body or ""))
    if not match:
        return None
    return match.group(1), int(match.group(2))


def extract_legacy_details(body: str) -> str:
    """Extract the known details section of a legacy issue body.

    Without that section the details fingerprint stays empty.  Hashing the
    whole legacy body would make unrelated issues with the same boilerplate
    look like duplicates.
    """
    match = _DETAILS_RE.search(str(body or ""))
    return match.group(1).strip() if match else ""


def legacy_in_scope(
    issue: dict[str, Any],
    *,
    alias: str,
    parent_issue: int,
    parent_repo: str,
) -> bool:
    """Legacy issue scope: target label plus an optional parent constraint.

    With a project alias, ``target:<alias>`` is required.  A parent marker is
    optional for old console tasks such as #64, but when present it must name
    the current parent exactly.  Without an alias there is no target label to
    scope by, so only an exact parent match is safe.
    """
    labels = {label.lower() for label in issue_labels(issue)}
    parent = issue_parent(str(issue.get("body") or ""))
    parent_matches = parent == (parent_repo, int(parent_issue))
    if alias:
        if f"target:{alias}".lower() not in labels:
            return False
        return parent is None or parent_matches
    return parent_matches


def identity_from_issue(
    issue: dict[str, Any],
    *,
    alias: str = "",
) -> tuple[RequestIdentity, bool]:
    """Return compact identity and whether the issue is a legacy issue."""
    body = str(issue.get("body") or "")
    marked = parse_request_marker(body)
    if marked is not None:
        return marked, False
    title = str(issue.get("title") or "")
    normalized = normalize_title(title, alias=alias)
    details = extract_legacy_details(body)
    return RequestIdentity(
        key=canonical_key("", alias=alias, title=title),
        title=normalized,
        title_sha256=_ledger_fingerprint(normalized),
        details_sha256=_ledger_fingerprint(details),
    ), True


@dataclass(frozen=True)
class RequestRecord:
    repo: str
    issue: int
    parent: int
    identity: RequestIdentity
    state: str
    completed: bool
    legacy: bool
    source: dict[str, Any]

    def ledger_entry(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "issue": self.issue,
            "parent": self.parent,
            **self.identity.as_dict(),
        }


@dataclass
class LedgerView:
    """Rebuilt view: unresolved requests plus duplicate witnesses."""

    repo: str
    unresolved: list[RequestRecord]
    comparable: list[RequestRecord]

    def ledger_payload(self) -> dict[str, Any]:
        return {
            "version": LEDGER_VERSION,
            "source": "github",
            "repo": self.repo,
            "reconciled": True,
            "requests": [
                record.ledger_entry()
                for record in sorted(self.unresolved, key=lambda item: item.issue)
            ],
        }


def reconcile_request_ledger(
    issues: Iterable[dict[str, Any]],
    *,
    repo: str,
    alias: str = "",
    parent_issue: int = 0,
    parent_repo: str = "",
) -> LedgerView:
    """Rebuild the ledger from GitHub issues fetched with ``state=all``.

    Open requests are unresolved.  Closed requests with ``harness:done`` are
    completed duplicate witnesses but never grow the unresolved ledger.
    """
    unresolved: list[RequestRecord] = []
    comparable: list[RequestRecord] = []
    for issue in issues or []:
        if not isinstance(issue, dict) or issue.get("pull_request"):
            continue
        number = int(issue.get("number") or 0)
        if not number:
            continue
        body = str(issue.get("body") or "")
        identity, legacy = identity_from_issue(issue, alias=alias)
        if legacy:
            if not legacy_in_scope(
                issue,
                alias=alias,
                parent_issue=parent_issue,
                parent_repo=parent_repo,
            ):
                continue
        else:
            record_scope = _ledger_normalize_text(identity.key.split(".", 1)[0]).replace(" ", "_")
            current_scope = _ledger_normalize_text(alias).replace(" ", "_")
            if current_scope and record_scope and record_scope != current_scope:
                continue
        parent = issue_parent(body)
        parent_number = parent[1] if parent and parent[0] == parent_repo else 0
        state = str(issue.get("state") or "").strip().lower()
        completed = state == "closed" and "harness:done" in issue_labels(issue)
        record = RequestRecord(
            repo=repo,
            issue=number,
            parent=parent_number,
            identity=identity,
            state=state,
            completed=completed,
            legacy=legacy,
            source=issue,
        )
        if state == "open":
            unresolved.append(record)
            comparable.append(record)
        elif completed:
            # Completed requests are usable as duplicate witnesses, but do not
            # grow the unresolved materialized view.
            comparable.append(record)
    return LedgerView(repo=repo, unresolved=unresolved, comparable=comparable)


def find_duplicate_request(
    candidate: RequestIdentity,
    records: Iterable[RequestRecord],
) -> tuple[RequestRecord, str] | None:
    """Find a duplicate by canonical key, normalized title, or details hash."""
    details_match = bool(
        candidate.details_sha256
        and candidate.details_sha256 != EMPTY_DETAILS_FINGERPRINT
    )
    for record in records:
        if candidate.title and candidate.title == record.identity.title:
            return record, "title"
        if candidate.key and candidate.key == record.identity.key:
            return record, "legacy_key" if record.legacy else "key"
        if (
            details_match
            and candidate.details_sha256 == record.identity.details_sha256
        ):
            return record, "details"
    return None


def append_created_request(
    view: LedgerView,
    created: dict[str, Any],
    identity: RequestIdentity,
    *,
    parent_issue: int = 0,
) -> RequestRecord | None:
    """Append a GitHub-created request after the POST succeeded."""
    number = int(created.get("number") or 0)
    if not number:
        return None
    source = dict(created)
    source.setdefault("title", identity.title)
    source.setdefault("state", "open")
    record = RequestRecord(
        repo=view.repo,
        issue=number,
        parent=int(parent_issue),
        identity=identity,
        state="open",
        completed=False,
        legacy=False,
        source=source,
    )
    view.unresolved.append(record)
    view.comparable.append(record)
    return record


def write_request_ledger(path: Path, view: LedgerView) -> None:
    """Write the compact rebuilt ledger atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(view.ledger_payload(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_duplicate_results(
    path: Path,
    results: Iterable[DuplicateResult],
    *,
    repo: str,
    dry_run: bool,
    reconciled: bool,
    error: str = "",
) -> None:
    """Write the compact run-level explanation of suppressed duplicates."""
    payload: dict[str, Any] = {
        "version": LEDGER_VERSION,
        "repo": repo,
        "dry_run": bool(dry_run),
        "reconciled": bool(reconciled),
        "duplicates": [result.as_dict() for result in results],
    }
    if error:
        payload["error"] = error
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


# ---------------------------------------------------------------------------
# Semantic request dedup (phase 0)
# ---------------------------------------------------------------------------
# Everything below is pure: no network, no filesystem, no mutable global
# state, and no input is mutated.  Text is bounded by MAX_TEXT_CHARS and every
# extracted collection is capped, so one hostile issue body cannot exhaust
# memory.  The legacy ledger API above is kept unchanged because
# ``test_user.py`` imports it.
#
# Scoring signals and weights (the design leaves the assignment open, so it is
# fixed and documented here):
#
#   with areas:    areas .40, title .25, details .15, files .10,
#                  deps .05, versions .05
#   without areas: title .45, details .25, files .15, deps .10, versions .05
#
# A signal that is absent on both sides is dropped and the remaining weights
# are renormalized.  Versions additionally veto a match when the candidate
# asks for a newer version than the witness.

MAX_TEXT_CHARS = 100_000
MAX_TOKENS = 4_000
MAX_FILES = 200
MAX_DEPS = 500
MAX_VERSIONS = 100
MAX_WITNESSES = 1_000

CLOSURE_COMPLETED = "completed"
CLOSURE_NOT_PLANNED = "not_planned"
CLOSURE_WEAK_COMPLETED = "weak_completed"
CLOSURE_UNKNOWN = "unknown"
CLOSURE_CLASSES = (
    CLOSURE_COMPLETED,
    CLOSURE_NOT_PLANNED,
    CLOSURE_WEAK_COMPLETED,
    CLOSURE_UNKNOWN,
)
# Classes that can suppress a request.  not_planned never does: a request
# refused earlier may legitimately be asked again.
CLOSED_CLOSURES = frozenset(
    {CLOSURE_COMPLETED, CLOSURE_WEAK_COMPLETED, CLOSURE_UNKNOWN}
)

DEDUP_MODES = ("off", "shadow", "enforce")
DEFAULT_DEDUP_MODE = "shadow"
DEFAULT_DEDUP_THRESHOLD = 0.78
DEFAULT_DEDUP_LOOKBACK_DAYS = 90
DEDUP_MARGIN = 0.08

THRESHOLD_DELTAS = {
    "open": -0.06,
    CLOSURE_COMPLETED: 0.02,
    CLOSURE_WEAK_COMPLETED: 0.08,
    CLOSURE_UNKNOWN: 0.12,
}

ENV_DEDUP_MODE = "HARNESS_TEST_USER_DEDUP_MODE"
ENV_DEDUP_THRESHOLD = "HARNESS_TEST_USER_DEDUP_THRESHOLD"
ENV_DEDUP_LOOKBACK_DAYS = "HARNESS_TEST_USER_DEDUP_LOOKBACK_DAYS"

AREA_ORDER = (
    "oauth-login",
    "deps-lockfile",
    "settings-ui",
    "build-deploy",
    "api-backend",
    "ui-layout",
    "tests-ci",
    "docs",
)

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_ISSUE_LINK_RE = re.compile(r"\b[\w.-]+/[\w.-]+#\d+\b")
_REF_RE = re.compile(r"(?<![\w/])#\d+\b")
_CHECKBOX_RE = re.compile(r"\[[ xX]\]")
_NON_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)
_CYRILLIC_RE = re.compile(r"[а-я]")
_PARENT_NUMBER_RE = re.compile(r"#(\d+)\s*$")
_SCOPE_RE = re.compile(r"[^0-9a-zа-я._/-]+")
_PARENT_INPUT_RE = re.compile(r"^\s*([^#]*?)\s*#?\s*(\d+)\s*$")

_STOP_WORDS = frozenset(
    """
a an and are as at be been being but by can could did do does doing done for
from had has have having he her here hers him his how i if in into is it its
just like may might more most must my of off on once only or other our out
over own same she should so some such than that the their them then there
these they this those through to too under until up very was we were what
when where which while who whom why will with would you your
в во что он на я с со как а то все она так его но да ты к у же вы за бы по
только ее мне было вот от меня еще о из ему теперь когда даже ну вдруг ли
если уже или быть был него до вас нибудь опять уж вам ведь там потом себя
ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб
будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой
совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем
всех никогда можно при наконец два об другой хоть после над больше тот через
эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой
перед иногда лучше чуть том нельзя такой им более всегда конечно всю между через
""".split()
)

_SYNONYMS = {
    # English
    "add": "create",
    "added": "create",
    "adding": "create",
    "create": "create",
    "created": "create",
    "creating": "create",
    "implement": "create",
    "implementation": "create",
    "remove": "delete",
    "removed": "delete",
    "delete": "delete",
    "deleted": "delete",
    "repo": "repo",
    "repos": "repo",
    "repository": "repo",
    "repositories": "repo",
    "key": "key",
    "keys": "key",
    "test": "test",
    "tests": "test",
    "testing": "test",
    "doc": "docs",
    "docs": "docs",
    "documentation": "docs",
    "bug": "error",
    "error": "error",
    "errors": "error",
    "login": "login",
    "signin": "login",
    "auth": "auth",
    "authorization": "auth",
    "config": "config",
    "configuration": "config",
    "setting": "settings",
    "settings": "settings",
    "ui": "ui",
    "interface": "ui",
    "deploy": "deploy",
    "deployment": "deploy",
    "release": "deploy",
    "build": "build",
    "building": "build",
    "version": "version",
    "button": "button",
    "buttons": "button",
    "page": "page",
    "pages": "page",
    "modal": "modal",
    "cache": "cache",
    "limit": "limit",
    "file": "file",
    "files": "file",
    "user": "user",
    "users": "user",
    "project": "project",
    "projects": "project",
    # Russian (common forms; the light stemmer covers the rest)
    "добавить": "create",
    "добавим": "create",
    "добавление": "create",
    "добавлять": "create",
    "создать": "create",
    "создай": "create",
    "создание": "create",
    "создания": "create",
    "реализовать": "create",
    "реализация": "create",
    "удалить": "delete",
    "удаление": "delete",
    "репозиторий": "repo",
    "репозитории": "repo",
    "репозитория": "repo",
    "репозиториев": "repo",
    "репо": "repo",
    "ключ": "key",
    "ключи": "key",
    "ключей": "key",
    "ключа": "key",
    "тест": "test",
    "тесты": "test",
    "тестов": "test",
    "документация": "docs",
    "доки": "docs",
    "ошибка": "error",
    "баг": "error",
    "вход": "login",
    "войти": "login",
    "логин": "login",
    "авторизация": "auth",
    "авторизацию": "auth",
    "настройки": "settings",
    "настройка": "settings",
    "конфиг": "config",
    "интерфейс": "ui",
    "деплой": "deploy",
    "релиз": "deploy",
    "сборка": "build",
    "собрать": "build",
    "версия": "version",
    "версии": "version",
    "кнопка": "button",
    "кнопку": "button",
    "кнопки": "button",
    "страница": "page",
    "страницу": "page",
    "страницы": "page",
    "страниц": "page",
    "странице": "page",
    "страницах": "page",
    "настроек": "settings",
    "настройке": "settings",
    "настройку": "settings",
    "настройками": "settings",
    "настройках": "settings",
    "кнопок": "button",
    "кнопками": "button",
    "файл": "file",
    "файлы": "file",
    "файлов": "file",
    "пользователь": "user",
    "пользователя": "user",
    "пользователи": "user",
    "проект": "project",
    "проекта": "project",
    "проекты": "project",
}

_EN_SUFFIXES = tuple(
    sorted(
        (
            "ization", "izations", "ation", "ations", "ingly", "edly",
            "ments", "ment", "ness", "ities", "ity", "ies", "ied", "ing",
            "ers", "er", "ed", "es", "s", "ly",
        ),
        key=len,
        reverse=True,
    )
)
_RU_SUFFIXES = tuple(
    sorted(
        (
            "иями", "ями", "ами", "ией", "иях", "ях", "ах", "ов", "ев", "ий",
            "ый", "ая", "ое", "ые", "ыми", "ими", "ему", "ого", "ому", "ешь",
            "ете", "ишь", "ите", "ить", "ать", "ять", "ует", "уют", "ила",
            "или", "ило", "ены", "ена", "ено", "ться", "тся", "ся", "сь",
            "ть", "на", "но", "ны", "ия", "ие", "ию", "ей", "ем", "ом", "ям",
            "ми", "ой", "ую", "юю", "ее", "ше", "же", "ли", "ло", "ла", "ы",
            "и", "а", "я", "е", "у", "ю", "о",
        ),
        key=len,
        reverse=True,
    )
)

_AREA_PATTERNS = {
    "oauth-login": re.compile(
        r"\b(?:oauth|login|log in|sign in|signin|auth(?:oriz\w*)?|jwt"
        r"|токен\w*|вход\w*|логин\w*|авториз\w*)\b"
    ),
    "deps-lockfile": re.compile(
        r"\b(?:lockfile|lock file|dependabot|dependenc\w*|dependency"
        r"|requirements|package lock|poetry lock|yarn lock|pip install"
        r"|npm install|зависимост\w*)\b"
    ),
    "settings-ui": re.compile(
        r"\b(?:settings?|config\w*|configuration|admin|toggle|checkbox"
        r"|настро\w*|конфиг\w*|админк\w*)\b"
    ),
    "build-deploy": re.compile(
        r"\b(?:build|deploy\w*|docker|release|publish|pipeline"
        r"|сборк\w*|деплой\w*|релиз\w*|пайплайн\w*)\b"
    ),
    "api-backend": re.compile(
        r"\b(?:api|endpoint|backend|back end|server|handler|route|router"
        r"|rest|graphql|grpc|бэкенд\w*|сервер\w*|эндпоинт\w*|маршрут\w*)\b"
    ),
    "ui-layout": re.compile(
        r"\b(?:ui|layout|css|html|buttons?|modal|pages?|frontend|front end"
        r"|components?|кнопк\w*|верстк\w*|страниц\w*|интерфейс\w*"
        r"|модалк\w*|фронтенд\w*|компонент\w*)\b"
    ),
    "tests-ci": re.compile(
        r"\b(?:tests?|pytest|unittest|ci|github actions|workflow|coverage"
        r"|тест\w*|проверк\w*|пайплайн\w*)\b"
    ),
    "docs": re.compile(
        r"\b(?:docs?|documentation|readme|guide|changelog|документац\w*"
        r"|инструкц\w*|гайд\w*)\b"
    ),
}

_FILE_PATH_RE = re.compile(r"(?:\.{0,2}/)?(?:[\w@+-]+/)+[\w@+.-]+\.[A-Za-z0-9]{1,8}\b")
_FILE_NAME_RE = re.compile(
    r"\b[\w@+-]+\.(?:py|md|ya?ml|json|toml|txt|sh|bash|zsh|tsx?|jsx?|css"
    r"|html?|lock|cfg|ini|conf|sql|go|rs|java|rb|php|c|h|cpp|hpp|xml|svg)\b"
)
_KNOWN_FILES = frozenset(
    {
        "dockerfile", "makefile", "gemfile", "procfile", "go.mod", "go.sum",
        "cargo.lock", "cargo.toml", "gemfile.lock", "pnpm-lock.yaml",
        "package.json", "package-lock.json", "requirements.txt",
        "pyproject.toml", "poetry.lock", "yarn.lock", "uv.lock", "pdm.lock",
        "setup.py", "setup.cfg", "tox.ini", "pytest.ini", "mypy.ini",
        "ruff.toml",
    }
)

_DEP_PATTERNS = (
    re.compile(r"(?m)^\s*[-*]?\s*([A-Za-z0-9][\w.-]{0,63})\s*(?:==|>=|<=|~=|!=)\s*v?\d"),
    re.compile(r"""["']([@A-Za-z0-9][\w./-]{0,63})["']\s*:\s*["']?[\^~>=<]*\d"""),
    re.compile(r"""(?m)^\s*([A-Za-z0-9][\w.-]{0,63})\s*=\s*["'][\^~>=<]*\d"""),
    re.compile(r"\b([A-Za-z0-9][\w.-]{0,63})\s*@\s*v?\d"),
)

_VERSION_RE = re.compile(r"(?<![\w.#])v?(\d+\.\d+(?:\.\d+){0,2})(?![\w.])")
_DUPLICATE_RE = re.compile(
    r"(?i)\b(?:duplicat\w*|dup|дубликат\w*)\b(?:\s+(?:of|на|от))?"
    r"\s*(?:issue\s+)?#?(\d+)"
)
_COMPLETED_RE = re.compile(
    r"(?i)harness\s*:\s*(?:done|готово)"
    r"|\bmerged\s+(?:pr|pull request|in)\b"
    r"|\bpr\s*#?\d+\s+(?:was\s+)?merged\b"
    r"|\bmerge\s+ok\b"
    r"|\bсмержен\w*|\bсмёржен\w*|\bмерж\s+ок\b"
)
_NOT_PLANNED_RE = re.compile(
    r"(?i)\bnot\s+planned\b|\bwon'?t\s*fix\b|\bwontfix\b"
    r"|\bне\s+планир\w*|\bне\s+будем\s+делать\b"
)
_REGRESSION_RE = re.compile(
    r"(?i)\bregression\b|\bрегресс\w*|\bbroken\b|\bсломал\w*|\bcrash\w*"
    r"|\bупал\w*|\bfail\w*|\berror\b|\bошибк\w*|\bне работ\w*"
    r"|\bnot work\w*|\bdoes(?: not|n t) work\b"
)

_WEIGHTS_WITH_AREAS = {
    "areas": 0.40,
    "title": 0.25,
    "details": 0.15,
    "files": 0.10,
    "deps": 0.05,
    "versions": 0.05,
}
_WEIGHTS_NO_AREAS = {
    "title": 0.45,
    "details": 0.25,
    "files": 0.15,
    "deps": 0.10,
    "versions": 0.05,
}


def _strip_noise(value: str) -> str:
    """Bound and clean text while keeping punctuation (paths, versions)."""
    text = str(value or "")[:MAX_TEXT_CHARS]
    text = _HTML_COMMENT_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _ISSUE_LINK_RE.sub(" ", text)
    return unicodedata.normalize("NFKC", text).lower().replace("ё", "е")


def _clean_text(value: str) -> str:
    """Noise-free lower-case text with punctuation collapsed to spaces."""
    text = _strip_noise(value)
    text = _CHECKBOX_RE.sub(" ", text)
    text = _REF_RE.sub(" ", text)
    text = _NON_WORD_RE.sub(" ", text)
    return " ".join(text.split())


def _stem(token: str) -> str:
    """Very light suffix stemmer for Russian and English tokens."""
    if len(token) < 4 or not token.isalpha():
        return token
    suffixes = _RU_SUFFIXES if _CYRILLIC_RE.search(token) else _EN_SUFFIXES
    for suffix in suffixes:
        if not token.endswith(suffix):
            continue
        minimum = 4 if len(suffix) == 1 else 3
        if len(token) - len(suffix) >= minimum:
            return token[: len(token) - len(suffix)]
    return token


def _normalize_token(token: str) -> str:
    synonym = _SYNONYMS.get(token)
    if synonym:
        return synonym
    stemmed = _stem(token)
    return _SYNONYMS.get(stemmed, stemmed)


def normalize_text(value: str) -> str:
    """Semantic normalization used by the dedup matcher.

    NFKC, lower case, ё→е, HTML comments/URLs/issue refs removed, punctuation
    collapsed, stop words dropped, then a light stemmer and RU/EN synonyms.
    """
    tokens: list[str] = []
    for token in _clean_text(value).split():
        if token in _STOP_WORDS:
            continue
        normalized = _normalize_token(token)
        if not normalized or normalized in _STOP_WORDS:
            continue
        tokens.append(normalized)
        if len(tokens) >= MAX_TOKENS:
            break
    return " ".join(tokens)


def content_tokens(value: str) -> frozenset[str]:
    """Set of semantic content tokens (bounded, immutable)."""
    return frozenset(normalize_text(value).split())


def extract_areas(value: str) -> tuple[str, ...]:
    """Detect work areas by markers, in a fixed deterministic order."""
    text = _clean_text(value)
    return tuple(area for area in AREA_ORDER if _AREA_PATTERNS[area].search(text))


def extract_files(value: str) -> tuple[str, ...]:
    """Extract repository file paths and well-known file names."""
    text = _strip_noise(value)
    found: list[str] = []
    for pattern in (_FILE_PATH_RE, _FILE_NAME_RE):
        found.extend(match.group(0) for match in pattern.finditer(text))
    for token in re.findall(r"[\w@+.-]+", text):
        if token in _KNOWN_FILES:
            found.append(token)
    cleaned = {
        item.strip("./").strip(".,:;`'\"()[]{}<>").lower()
        for item in found
    }
    cleaned.discard("")
    return tuple(sorted(cleaned)[:MAX_FILES])


def _normalize_dep(name: str) -> str:
    name = name.lower().replace("_", "-")
    return re.sub(r"-{2,}", "-", name).strip("-.")


def extract_deps(value: str) -> tuple[str, ...]:
    """Extract dependency names from lockfile-like and prose lines."""
    text = _strip_noise(value)
    found: list[str] = []
    for pattern in _DEP_PATTERNS:
        for match in pattern.finditer(text):
            name = _normalize_dep(match.group(1))
            if name:
                found.append(name)
    return tuple(sorted(set(found))[:MAX_DEPS])


def _canonical_version(raw: str) -> str:
    parts = [int(part) for part in raw.split(".") if part.isdigit()]
    while len(parts) > 2 and parts[-1] == 0:
        parts.pop()
    return ".".join(str(part) for part in parts)


def extract_versions(value: str) -> tuple[str, ...]:
    """Extract dotted version numbers (``v1.2.3`` → ``1.2.3``)."""
    text = _strip_noise(value)
    found = {_canonical_version(match.group(1)) for match in _VERSION_RE.finditer(text)}
    return tuple(sorted(found)[:MAX_VERSIONS])


def _normalize_scope(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower().replace("ё", "е")
    return _SCOPE_RE.sub("", text).strip("/._-")


def _normalize_parent(
    parent: str | int | tuple[str, int] | None,
) -> str:
    if parent is None or parent == "":
        return ""
    if isinstance(parent, (tuple, list)) and len(parent) == 2:
        repo = _normalize_scope(str(parent[0]))
        number = int(parent[1])
        return f"{repo}#{number}" if repo else f"#{number}"
    if isinstance(parent, int):
        return f"#{parent}"
    match = _PARENT_INPUT_RE.match(str(parent))
    if match:
        repo = _normalize_scope(match.group(1))
        number = int(match.group(2))
        return f"{repo}#{number}" if repo else f"#{number}"
    return _normalize_scope(str(parent))


@dataclass(frozen=True)
class Fingerprint:
    """Immutable semantic fingerprint of one request."""

    title: str
    details: str
    body: str
    alias: str
    parent: str
    title_tokens: frozenset[str]
    details_tokens: frozenset[str]
    body_tokens: frozenset[str]
    tokens: frozenset[str]
    areas: tuple[str, ...]
    files: tuple[str, ...]
    deps: tuple[str, ...]
    versions: tuple[str, ...]

    @property
    def parent_issue(self) -> int:
        match = _PARENT_NUMBER_RE.search(self.parent)
        return int(match.group(1)) if match else 0

    @property
    def parent_repo(self) -> str:
        head, separator, _ = self.parent.partition("#")
        return head if separator else ""


def fingerprint(
    title: str,
    details: str = "",
    body: str = "",
    alias: str = "",
    parent: str | int | tuple[str, int] | None = "",
) -> Fingerprint:
    """Build an immutable semantic fingerprint; the input is not mutated."""
    title_text = normalize_text(title)
    details_text = normalize_text(details)
    body_text = normalize_text(body)
    source = "\n".join((str(title or ""), str(details or ""), str(body or "")))
    union: list[str] = []
    for part in (title_text, details_text, body_text):
        union.extend(part.split())
        if len(union) >= MAX_TOKENS:
            break
    return Fingerprint(
        title=title_text,
        details=details_text,
        body=body_text,
        alias=_normalize_scope(alias),
        parent=_normalize_parent(parent),
        title_tokens=frozenset(title_text.split()),
        details_tokens=frozenset(details_text.split()),
        body_tokens=frozenset(body_text.split()),
        tokens=frozenset(union[:MAX_TOKENS]),
        areas=extract_areas(source),
        files=extract_files(source),
        deps=extract_deps(source),
        versions=extract_versions(source),
    )


def duplicate_canonical(issue: Mapping[str, Any]) -> int | None:
    """Issue number this one is declared a duplicate of, if any."""
    text = " ".join(str(issue.get(name) or "") for name in ("title", "body"))
    match = _DUPLICATE_RE.search(text)
    return int(match.group(1)) if match else None


def _merged_pull_request(issue: Mapping[str, Any]) -> bool:
    if issue.get("merged") or issue.get("merged_at"):
        return True
    pull = issue.get("pull_request")
    return isinstance(pull, Mapping) and bool(pull.get("merged_at"))


def classify_closure(
    issue: Mapping[str, Any],
    *,
    canonical: Mapping[str, Any] | None = None,
) -> str:
    """Classify how a closed issue ended.

    Precedence: completed > not_planned > weak_completed > unknown.
    Strong completion evidence is ``harness:done``, «Harness: готово», a
    merged PR or an explicit ``merge ok``.  ``state_reason=completed`` alone
    is only weak.  A ``duplicate #N`` inherits the canonical issue's class
    when that issue is supplied.
    """
    if not isinstance(issue, Mapping):
        return CLOSURE_UNKNOWN
    state = str(issue.get("state") or "").strip().lower()
    if state != "closed":
        # Open issues are handled by their state, not by a closure class.
        return CLOSURE_UNKNOWN
    labels = {label.lower() for label in issue_labels(issue)}
    text = " ".join(str(issue.get(name) or "") for name in ("title", "body", "details"))
    reason = str(issue.get("state_reason") or "").strip().lower()
    completed = (
        "harness:done" in labels
        or bool(_COMPLETED_RE.search(text))
        or _merged_pull_request(issue)
    )
    not_planned = (
        reason == "not_planned"
        or bool(labels & {"not planned", "wontfix", "won't fix"})
        or bool(_NOT_PLANNED_RE.search(text))
    )
    weak_completed = reason == "completed"
    canonical_number = duplicate_canonical(issue)
    if canonical_number is not None and canonical is not None:
        if int(canonical.get("number") or 0) == canonical_number:
            inherited = classify_closure(canonical)
            completed = completed or inherited == CLOSURE_COMPLETED
            not_planned = not_planned or inherited == CLOSURE_NOT_PLANNED
            weak_completed = weak_completed or inherited == CLOSURE_WEAK_COMPLETED
    if completed:
        return CLOSURE_COMPLETED
    if not_planned:
        return CLOSURE_NOT_PLANNED
    if weak_completed:
        return CLOSURE_WEAK_COMPLETED
    return CLOSURE_UNKNOWN


@dataclass(frozen=True)
class Witness:
    """A comparable existing issue: fingerprint plus closure evidence."""

    fingerprint: Fingerprint
    repo: str = ""
    issue: int = 0
    state: str = "closed"
    closure: str = CLOSURE_UNKNOWN
    canonical: int | None = None

    @classmethod
    def from_issue(
        cls,
        issue: Mapping[str, Any],
        *,
        repo: str = "",
        alias: str = "",
        parent: str | int | tuple[str, int] | None = "",
        canonical: Mapping[str, Any] | None = None,
        details: str = "",
    ) -> "Witness":
        body = str(issue.get("body") or "")
        if not parent:
            own_parent = issue_parent(body)
            if own_parent is not None:
                parent = own_parent
        return cls(
            fingerprint=fingerprint(
                str(issue.get("title") or ""),
                details,
                body,
                alias=alias,
                parent=parent,
            ),
            repo=_normalize_scope(repo),
            issue=int(issue.get("number") or 0),
            state=str(issue.get("state") or "").strip().lower() or "closed",
            closure=classify_closure(issue, canonical=canonical),
            canonical=duplicate_canonical(issue),
        )


@dataclass(frozen=True)
class MatchScore:
    """Weighted similarity between a candidate and one witness."""

    total: float
    title: float | None = None
    details: float | None = None
    areas: float | None = None
    files: float | None = None
    deps: float | None = None
    versions: float | None = None
    area_weighted: bool = False
    components: int = 0


def _set_similarity(left: Iterable[str], right: Iterable[str]) -> float | None:
    first, second = set(left), set(right)
    if not first and not second:
        return None
    union = first | second
    return len(first & second) / len(union)


def score(candidate: Fingerprint, witness: "Witness | Fingerprint") -> MatchScore:
    """Weighted, renormalized Jaccard similarity for one witness."""
    other = witness.fingerprint if isinstance(witness, Witness) else witness
    similarities = {
        "areas": _set_similarity(candidate.areas, other.areas),
        "title": _set_similarity(candidate.title_tokens, other.title_tokens),
        "details": _set_similarity(candidate.details_tokens, other.details_tokens),
        "files": _set_similarity(candidate.files, other.files),
        "deps": _set_similarity(candidate.deps, other.deps),
        "versions": _set_similarity(candidate.versions, other.versions),
    }
    weights = (
        _WEIGHTS_WITH_AREAS
        if similarities["areas"] is not None
        else _WEIGHTS_NO_AREAS
    )
    total = 0.0
    used = 0.0
    components = 0
    for name, weight in weights.items():
        similarity = similarities[name]
        if similarity is None:
            continue
        total += weight * similarity
        used += weight
        components += 1
    return MatchScore(
        total=round(total / used, 6) if used else 0.0,
        title=similarities["title"],
        details=similarities["details"],
        areas=similarities["areas"],
        files=similarities["files"],
        deps=similarities["deps"],
        versions=similarities["versions"],
        area_weighted=similarities["areas"] is not None,
        components=components,
    )


@dataclass(frozen=True)
class DedupConfig:
    """Runtime switches for the semantic dedup."""

    mode: str = DEFAULT_DEDUP_MODE
    threshold: float = DEFAULT_DEDUP_THRESHOLD
    lookback_days: int = DEFAULT_DEDUP_LOOKBACK_DAYS

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", str(self.mode).strip().lower())
        object.__setattr__(self, "threshold", float(self.threshold))
        object.__setattr__(self, "lookback_days", int(self.lookback_days))
        if self.mode not in DEDUP_MODES:
            raise ValueError(f"mode must be one of {DEDUP_MODES}, got {self.mode!r}")
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError(
                f"threshold must be in (0, 1], got {self.threshold!r}"
            )
        if self.lookback_days < 1:
            raise ValueError(
                f"lookback_days must be positive, got {self.lookback_days!r}"
            )

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        warn: Callable[[str], None] | None = None,
    ) -> "DedupConfig":
        """Read config from the environment; garbage warns and uses defaults."""
        env = os.environ if environ is None else environ
        emitter = warn or (
            lambda message: warnings.warn(message, RuntimeWarning, stacklevel=2)
        )
        mode = _env_choice(
            str(env.get(ENV_DEDUP_MODE, "")).strip(),
            DEDUP_MODES,
            DEFAULT_DEDUP_MODE,
            ENV_DEDUP_MODE,
            emitter,
        )
        threshold = _env_float(
            str(env.get(ENV_DEDUP_THRESHOLD, "")).strip(),
            DEFAULT_DEDUP_THRESHOLD,
            ENV_DEDUP_THRESHOLD,
            emitter,
        )
        lookback = _env_int(
            str(env.get(ENV_DEDUP_LOOKBACK_DAYS, "")).strip(),
            DEFAULT_DEDUP_LOOKBACK_DAYS,
            ENV_DEDUP_LOOKBACK_DAYS,
            emitter,
        )
        return cls(mode=mode, threshold=threshold, lookback_days=lookback)


def _env_choice(
    raw: str,
    choices: tuple[str, ...],
    default: str,
    name: str,
    warn: Callable[[str], None],
) -> str:
    if not raw:
        return default
    value = raw.lower()
    if value in choices:
        return value
    warn(f"test-user dedup: invalid {name}={raw!r}; using {default!r}")
    return default


def _env_float(
    raw: str,
    default: float,
    name: str,
    warn: Callable[[str], None],
) -> float:
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = None
    if value is None or not 0.0 < value <= 1.0:
        warn(f"test-user dedup: invalid {name}={raw!r}; using {default!r}")
        return default
    return value


def _env_int(
    raw: str,
    default: int,
    name: str,
    warn: Callable[[str], None],
    *,
    maximum: int = 3650,
) -> int:
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if not 1 <= value <= maximum:
        warn(f"test-user dedup: invalid {name}={raw!r}; using {default!r}")
        return default
    return value


@dataclass(frozen=True)
class MatchDecision:
    """Outcome for one candidate: create it or suppress it."""

    action: str
    reason: str
    mode: str = DEFAULT_DEDUP_MODE
    score: float = 0.0
    threshold: float | None = None
    matched_issue: int | None = None
    matched_repo: str = ""
    closure: str = ""
    exact_title: bool = False
    veto: str | None = None
    margin: float | None = None
    considered: int = 0

    @property
    def suppressed(self) -> bool:
        return self.action == "suppress"

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reason": self.reason,
            "mode": self.mode,
            "score": self.score,
            "threshold": self.threshold,
            "matched_issue": self.matched_issue,
            "matched_repo": self.matched_repo,
            "closure": self.closure,
            "exact_title": self.exact_title,
            "veto": self.veto,
            "margin": self.margin,
            "considered": self.considered,
        }


def _match_threshold(base: float, witness: Witness) -> float | None:
    if witness.state == "open":
        delta = THRESHOLD_DELTAS["open"]
    else:
        delta = THRESHOLD_DELTAS.get(witness.closure)
        if delta is None:
            return None
    return max(0.0, min(1.0, round(base + delta, 6)))


def _disjoint(left: Iterable[str], right: Iterable[str]) -> bool:
    first, second = set(left), set(right)
    return bool(first) and bool(second) and not (first & second)


def _version_parts(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.split(".") if part.isdigit())


def _compare_versions(left: str, right: str) -> int:
    first, second = _version_parts(left), _version_parts(right)
    length = max(len(first), len(second))
    first += (0,) * (length - len(first))
    second += (0,) * (length - len(second))
    return (first > second) - (first < second)


def _is_newer(candidate: tuple[str, ...], witness: tuple[str, ...]) -> bool:
    if not candidate or not witness:
        return False
    newest_candidate = max(candidate, key=_version_parts)
    newest_witness = max(witness, key=_version_parts)
    return _compare_versions(newest_candidate, newest_witness) > 0


def _looks_like_regression(candidate: Fingerprint) -> bool:
    return bool(
        _REGRESSION_RE.search(f"{candidate.title} {candidate.details}")
    )


def _veto_reason(
    candidate: Fingerprint,
    witness: Witness,
    *,
    issue: int | None,
) -> str:
    other = witness.fingerprint
    if issue is not None and witness.issue == issue:
        return "self"
    if candidate.parent_issue and witness.issue == candidate.parent_issue:
        if not candidate.parent_repo or candidate.parent_repo == witness.repo:
            return "parent"
    if candidate.alias and other.alias and candidate.alias != other.alias:
        return "project"
    if _disjoint(candidate.areas, other.areas):
        return "areas"
    if _disjoint(candidate.files, other.files):
        return "files"
    if _disjoint(candidate.deps, other.deps):
        return "deps"
    if _is_newer(candidate.versions, other.versions):
        return "version"
    if witness.closure == CLOSURE_COMPLETED and _looks_like_regression(candidate):
        return "regression"
    return ""


def decide(
    candidate: Fingerprint,
    witnesses: Iterable[Witness],
    config: DedupConfig | None = None,
    *,
    issue: int | None = None,
) -> MatchDecision:
    """Decide whether a candidate duplicates one of the witnesses.

    Vetoes always win: another project, disjoint areas/files/deps, a newer
    requested version, a regression report against completed work, or the
    witness being the candidate itself or its parent issue.  ``not_planned``
    witnesses never suppress.  An exact normalized title bypasses the score
    threshold but not a veto.  When two closed closure classes score within
    ``DEDUP_MARGIN`` the evidence is ambiguous and the request is created.
    """
    cfg = config or DedupConfig()
    if cfg.mode == "off":
        return MatchDecision(action="create", reason="disabled", mode=cfg.mode)
    best: tuple[MatchScore, Witness, float, bool] | None = None
    closed_scores: dict[str, float] = {}
    considered = 0
    vetoed = 0
    veto_seen: str | None = None
    for witness in witnesses:
        if considered >= MAX_WITNESSES:
            break
        considered += 1
        veto = _veto_reason(candidate, witness, issue=issue)
        if veto:
            vetoed += 1
            veto_seen = veto_seen or veto
            continue
        if witness.state != "open" and witness.closure == CLOSURE_NOT_PLANNED:
            continue
        threshold = _match_threshold(cfg.threshold, witness)
        if threshold is None:
            continue
        current = score(candidate, witness)
        exact = bool(candidate.title) and candidate.title == witness.fingerprint.title
        if not exact and current.total < threshold:
            continue
        if best is None or (current.total, -witness.issue) > (
            best[0].total,
            -best[1].issue,
        ):
            best = (current, witness, threshold, exact)
        if witness.state != "open" and witness.closure in CLOSED_CLOSURES:
            previous = closed_scores.get(witness.closure)
            if previous is None or current.total > previous:
                closed_scores[witness.closure] = current.total
    if best is None:
        reason = "veto" if considered and vetoed == considered else "no-match"
        return MatchDecision(
            action="create",
            reason=reason,
            mode=cfg.mode,
            veto=veto_seen,
            considered=considered,
        )
    current, witness, threshold, exact = best
    margin = None
    if not exact and witness.state != "open" and len(closed_scores) > 1:
        ranked = sorted(closed_scores.values(), reverse=True)
        margin = round(ranked[0] - ranked[1], 6)
        if margin < DEDUP_MARGIN:
            return MatchDecision(
                action="create",
                reason="margin",
                mode=cfg.mode,
                score=current.total,
                threshold=threshold,
                matched_issue=witness.issue,
                matched_repo=witness.repo,
                closure=witness.closure,
                exact_title=exact,
                margin=margin,
                considered=considered,
            )
    return MatchDecision(
        action="suppress",
        reason="exact-title" if exact else "score",
        mode=cfg.mode,
        score=current.total,
        threshold=threshold,
        matched_issue=witness.issue,
        matched_repo=witness.repo,
        closure=witness.closure,
        exact_title=exact,
        margin=margin,
        considered=considered,
    )


def render_decision_log(
    decisions: MatchDecision | Iterable[MatchDecision],
) -> str:
    """Render compact deterministic log lines (no request bodies)."""
    if isinstance(decisions, MatchDecision):
        items = [decisions]
    else:
        items = []
        for item in decisions:
            items.append(item)
            if len(items) >= MAX_WITNESSES:
                break
    lines = []
    for item in items:
        matched = (
            f"{item.matched_repo}#{item.matched_issue}"
            if item.matched_issue
            else "-"
        )
        threshold = f"{item.threshold:.3f}" if item.threshold is not None else "-"
        margin = f"{item.margin:.3f}" if item.margin is not None else "-"
        lines.append(
            "test-user dedup: "
            f"action={item.action} mode={item.mode} reason={item.reason} "
            f"matched={matched} closure={item.closure or '-'} "
            f"score={item.score:.3f} threshold={threshold} "
            f"exact_title={str(item.exact_title).lower()} "
            f"veto={item.veto or '-'} margin={margin} "
            f"considered={item.considered}"
        )
    return "\n".join(lines)
