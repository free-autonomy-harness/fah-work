#!/usr/bin/env python3
"""Compact request ledger for the test-user.

GitHub is the source of truth.  The ledger is a rebuilt materialized view:
every run lists GitHub issues, keeps only unresolved requests, and may use a
resolved (closed) request as a duplicate witness.  No request state is
committed to this repository.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable


REQUEST_MARKER = "<!-- harness-test-user-request v1"
LEDGER_VERSION = 1
LEDGER_FILENAME = "test-user-ledger.json"
DEDUP_FILENAME = "test-user-dedup.json"
# Explicit retry opt-out: a closed request carrying this label is not a
# duplicate witness, so a fresh request with the same key may be created.
# Reopening the closed issue is the other explicit retry route.
RETRY_LABEL = "harness:retry"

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


def normalize_text(value: str) -> str:
    """Lower-case, punctuation-insensitive text used for stable fingerprints."""
    text = unicodedata.normalize("NFKC", str(value or "")).lower().replace("ё", "е")
    text = re.sub(r"[^0-9a-zа-я]+", " ", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def normalize_title(value: str, *, alias: str = "") -> str:
    """Normalize a request title and remove project/phase prefixes."""
    text = str(value or "")
    scope = normalize_text(alias).replace(" ", "_")
    if scope:
        text = re.sub(rf"^\s*\[\s*{re.escape(scope)}\s*\]\s*", "", text, flags=re.I)
    text = re.sub(r"(?i)\bp\s*\d+(?:\.\d+)?\b", " ", text)
    return normalize_text(text)


def fingerprint(value: str) -> str:
    """Stable compact SHA-256 fingerprint of normalized text."""
    normalized = normalize_text(value)
    return "sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


EMPTY_DETAILS_FINGERPRINT = fingerprint("")
MAX_CANONICAL_KEY_LENGTH = 64


def _tokens(value: str) -> set[str]:
    return set(normalize_text(value).split())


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
    scope = normalize_text(alias).replace(" ", "_")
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
        title_sha256=fingerprint(normalized_title),
        details_sha256=fingerprint(final_details),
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
    repo: str = "",
) -> bool:
    """Legacy issue scope: target label plus an optional parent constraint.

    With a project alias, ``target:<alias>`` is required.  A parent marker is
    optional for old console tasks such as #64, but when present it must name
    the current parent exactly.  Without an alias there is no target label to
    scope by, so only an exact parent match is safe.

    The parent umbrella itself and ``harness:project`` project cards are
    never requests: they may carry ``target:<alias>`` and no parent marker,
    so without this exclusion their title/details would suppress real tasks.
    """
    labels = {label.lower() for label in issue_labels(issue)}
    if "harness:project" in labels:
        return False
    try:
        number = int(issue.get("number") or 0)
        parent_number = int(parent_issue or 0)
    except (TypeError, ValueError):
        number = parent_number = 0
    if parent_number and number == parent_number:
        # ``repo`` is the repo the issues were listed from; when both repos
        # are known, a same-numbered issue in another repo is not the parent.
        if not repo or not parent_repo or repo.lower() == parent_repo.lower():
            return False
    parent = issue_parent(str(issue.get("body") or ""))
    parent_matches = parent == (parent_repo, parent_number)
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
        title_sha256=fingerprint(normalized),
        details_sha256=fingerprint(details),
    ), True


@dataclass(frozen=True)
class RequestRecord:
    repo: str
    issue: int
    parent: int
    identity: RequestIdentity
    state: str
    # A closed request (done or rejected) is resolved: it witnesses a duplicate
    # but is never re-linked or re-created as a live task.
    completed: bool
    legacy: bool
    source: dict[str, Any]
    # For a collapsed open duplicate: the canonical issue number it repeats.
    duplicate_of: int = 0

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
    # Open issues with the same key as a smaller-numbered canonical issue.
    duplicates: list[RequestRecord] = field(default_factory=list)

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

    Every closed request is a resolved duplicate witness, whatever its
    ``state_reason``: an owner may reject a request (``not_planned``) and a
    later run must not silently recreate it.  Retry is explicit only: reopen
    the closed issue, or put ``harness:retry`` on it to opt out of the witness.

    Open requests are unresolved, but several open issues with one canonical
    key collapse into one deterministic canonical issue (the smallest number);
    the rest are reported as ``duplicate_of`` and never grow the ledger.
    """
    records: list[RequestRecord] = []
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
                repo=repo,
            ):
                continue
        else:
            record_scope = normalize_text(identity.key.split(".", 1)[0]).replace(" ", "_")
            current_scope = normalize_text(alias).replace(" ", "_")
            if current_scope and record_scope and record_scope != current_scope:
                continue
        parent = issue_parent(body)
        parent_number = parent[1] if parent and parent[0] == parent_repo else 0
        state = str(issue.get("state") or "").strip().lower()
        labels = {label.lower() for label in issue_labels(issue)}
        if state == "closed" and RETRY_LABEL.lower() in labels:
            # Explicit retry opt-out: not a witness, so the same key may be
            # requested again (the label is removed by the operator).
            continue
        record = RequestRecord(
            repo=repo,
            issue=number,
            parent=parent_number,
            identity=identity,
            state=state,
            completed=state == "closed",
            legacy=legacy,
            source=issue,
        )
        if state in {"open", "closed"}:
            records.append(record)

    # Deterministic canonical issue per key: the smallest issue number, not
    # the first item in GitHub's (newest first) listing.
    canonical_by_key: dict[str, int] = {}
    for record in records:
        if record.state != "open" or not record.identity.key:
            continue
        current = canonical_by_key.get(record.identity.key)
        if current is None or record.issue < current:
            canonical_by_key[record.identity.key] = record.issue

    unresolved: list[RequestRecord] = []
    comparable: list[RequestRecord] = []
    duplicates: list[RequestRecord] = []
    for record in records:
        if record.state == "closed":
            # Resolved requests are usable as duplicate witnesses, but do not
            # grow the unresolved materialized view.
            comparable.append(record)
            continue
        canonical = canonical_by_key.get(record.identity.key, record.issue)
        if record.issue != canonical:
            duplicates.append(replace(record, duplicate_of=canonical))
            continue
        unresolved.append(record)
        comparable.append(record)
    return LedgerView(
        repo=repo,
        unresolved=unresolved,
        comparable=comparable,
        duplicates=duplicates,
    )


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
