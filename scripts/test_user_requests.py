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
from typing import Any, Iterable, Mapping


REQUEST_MARKER = "<!-- harness-test-user-request v1"
LEDGER_VERSION = 1
DEDUP_VERSION = 2
LEDGER_FILENAME = "test-user-ledger.json"
DEDUP_FILENAME = "test-user-dedup.json"
DONE_LABEL = "harness:done"
# Explicit retry opt-out: a closed request carrying this label is not a
# duplicate witness, so a fresh request with the same key may be created.
# Reopening the closed issue is the other explicit retry route.
RETRY_LABEL = "harness:retry"
# T40 recreate-guard: a repeated finding matched a closed request that has no
# live proof of resolution.  Creation is blocked with this exact reason (never
# silently suppressed) and the run must escalate by a witness comment on the
# parent review issue.
UNRESOLVED_CLOSED_REASON = "unresolved closed duplicate"
DEFAULT_BOT_LOGIN = "free-autonomy-harness-bot[bot]"
# Markers of the two bot comments that can carry live resolution proof:
# publish's merge summary ("- PR: <url> (`<merge sha>`)") and the SPEC note
# ("слит автоматически" only when the SPEC PR really merged).
HARNESS_DONE_MARKER = "## Harness: готово"
SPEC_MERGE_NOTE_MARKER = "## SPEC: снимок требований передан в проект"
SPEC_MERGED_MARKER = "слит автоматически"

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
# T40 proof parsing: the merge line of `merge_summary_block` carries the PR
# URL and the merge SHA in backticks; the SPEC note carries a bare PR number.
# The merge SHA is only the backticked token: a bare hex token could be the
# PR number inside the URL (e.g. /pull/1234567).
_PR_LINE_RE = re.compile(r"(?m)^[ \t]*-[ \t]*PR:[ \t]*(.+)$")
_MERGE_SHA_RE = re.compile(r"`([0-9a-f]{7,40})`")
_PR_URL_RE = re.compile(r"https?://github\.com/([^/\s]+/[^/\s]+)/pull/\d+")
_SPEC_PR_RE = re.compile(r"(?m)^[ \t]*-[ \t]*PR:[ \t]*#(\d+)[ \t]*$")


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
    """Compact explanation of a request that was not created.

    ``reason`` is the v3 tier reason (``open_key``/``closed_done``/…);
    ``match`` is the match kind (``key``/``title``/``details``) that fired.
    ``duplicate_of`` always names the primary witness ``repo#issue``;
    ``also`` lists the remaining matched witnesses (never a closed
    ``harness:retry`` record, which lives only in ``retries[]``).
    """

    key: str
    reason: str
    duplicate_of: str
    match: str = ""
    witness_class: str = ""
    also: tuple[str, ...] = ()
    state: str = ""
    state_reason: str = ""
    completed: bool = False
    url: str = ""
    retry: bool = False
    # T40 recreate-guard: filled from a Disposition when one was computed.
    recreate_guard: bool = False
    verified_fix: str = ""
    verified_kind: str = ""
    escalation: bool = False
    evidence: tuple[dict[str, str], ...] = ()
    # Guard decision reason when it differs from the witness tier reason
    # (block: "unresolved closed duplicate"; allow_regress: "verified_fix").
    disposition_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "key": self.key,
            "reason": self.reason,
            "match": self.match,
            "witness_class": self.witness_class,
            "duplicate_of": self.duplicate_of,
            "also": list(self.also),
            "state": self.state,
            "state_reason": self.state_reason,
            "completed": self.completed,
            "url": self.url,
            "retry": self.retry,
        }
        # T40 fields are emitted only when non-default, so the artifact keeps
        # the v2 shape for every entry without guard data (old consumers see
        # no change; new consumers read the guard).  DEDUP_VERSION stays 2.
        if self.recreate_guard:
            data["recreate_guard"] = True
        if self.verified_fix:
            data["verified_fix"] = self.verified_fix
        if self.verified_kind:
            data["verified_kind"] = self.verified_kind
        if self.escalation:
            data["escalation"] = True
        if self.evidence:
            data["evidence"] = [dict(item) for item in self.evidence]
        if self.disposition_reason:
            data["disposition_reason"] = self.disposition_reason
        return data

    @classmethod
    def from_witness(
        cls,
        witness: Witness,
        *,
        key: str,
        disposition: Disposition | None = None,
    ) -> DuplicateResult:
        """Dedup entry for a suppressed/blocked candidate, from its witness.

        ``disposition`` is optional: the v2 call shape (no disposition)
        keeps the v2 field set unchanged.
        """
        primary = witness.primary
        return cls(
            key=key,
            reason=witness.reason,
            duplicate_of=primary.ref,
            match=witness.match,
            witness_class=witness.witness_class,
            also=tuple(record.ref for record in witness.also),
            state=primary.state,
            state_reason=primary.state_reason,
            completed=primary.completed,
            url=primary.url,
            retry=primary.retry,
            recreate_guard=bool(disposition and disposition.recreate_guard),
            verified_fix=disposition.verified_fix if disposition else "",
            verified_kind=disposition.verified_kind if disposition else "",
            escalation=bool(disposition and disposition.escalation),
            evidence=disposition.evidence if disposition else (),
            # N2: keep the guard reason when it is not already the witness
            # tier reason; suppress entries stay byte-identical to v3.
            disposition_reason=(
                disposition.reason
                if disposition is not None and disposition.reason != witness.reason
                else ""
            ),
        )

    @classmethod
    def from_open_duplicate(cls, record: RequestRecord) -> DuplicateResult:
        """Dedup entry for an open duplicate collapsed into its canonical.

        The state fields describe the collapsed duplicate record itself;
        ``duplicate_of`` points at the canonical (minimal open) issue.
        This is not a candidate suppression.
        """
        return cls(
            key=record.identity.key,
            reason="open_duplicate",
            duplicate_of=f"{record.repo}#{record.duplicate_of}",
            match="key",
            witness_class=record.witness_class,
            also=(),
            state=record.state,
            state_reason=record.state_reason,
            completed=record.completed,
            url=record.url,
            retry=record.retry,
        )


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


# Repository renames (old → current), confirmed from live issue bodies and
# the live repositories themselves: fah-core#180/#182/#244 carry parent
# markers with the old name ("Родитель: free-autonomy-harness/harness-core#48"
# / "#25") after the 2026-12-14 harness-core→fah-core rename, and the
# harness-work→fah-work rename happened in the same window.  Keys are stored
# lower-case and cover both the short and the full old name; lookup is
# case-insensitive.  Unknown names resolve to themselves (identity): the
# table only adds knowledge, never invents it.  Data-driven — new renames
# are ordinary PRs extending this table.
REPO_RENAMES: dict[str, str] = {
    "harness-core": "fah-core",
    "free-autonomy-harness/harness-core": "free-autonomy-harness/fah-core",
    "harness-work": "fah-work",
    "free-autonomy-harness/harness-work": "free-autonomy-harness/fah-work",
}
MAX_RENAME_DEPTH = 5


def _canonical_repo_key(name: str) -> str:
    """Case-insensitive lookup key for :data:`REPO_RENAMES`."""
    return str(name or "").strip().casefold()


def canonical_repo(name: str, *, current: str = "") -> str:
    """Resolve a repository name through :data:`REPO_RENAMES`.

    Pure deterministic function: no I/O, no network, no global state.
    Unknown names resolve to themselves (identity); a rename chain is
    followed transitively up to ``MAX_RENAME_DEPTH`` replacements, and a
    depth overflow or a cycle deterministically stops on the last resolved
    value (no exception, no loop, no mutation).  A bare result is attached
    to the org of ``current`` when ``current`` is fully qualified: a short
    historical name belongs to the same org, which was not renamed.
    """
    text = str(name or "").strip()
    if not text:
        return ""
    resolved = text
    seen: set[str] = set()
    steps = 0
    while steps < MAX_RENAME_DEPTH:
        key = _canonical_repo_key(resolved)
        if key in seen:
            # Cycle: deterministic stop on the last resolved value.
            break
        seen.add(key)
        replacement = REPO_RENAMES.get(key)
        if replacement is None:
            break
        resolved = replacement
        steps += 1
    if "/" not in resolved and "/" in str(current or ""):
        resolved = f"{current.split('/', 1)[0]}/{resolved}"
    return resolved


def same_repo(a: str, b: str, *, current: str = "") -> bool:
    """Single comparison point for repository names.

    Canonicalizes both sides (rename resolution plus bare-name org
    attachment against ``current``) and compares case-insensitively, so
    parent markers written before a rename still match the current name.
    """
    return _canonical_repo_key(
        canonical_repo(a, current=current)
    ) == _canonical_repo_key(canonical_repo(b, current=current))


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
    the current parent, up to rename normalization: markers written before a
    repository rename (e.g. ``free-autonomy-harness/harness-core#48`` for the
    renamed ``fah-core``) still match, case-insensitively.  Without an alias
    there is no target label to scope by, so only a parent match is safe.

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
        # are known, a same-numbered issue in another repo is not the parent
        # (rename-aware: an issue under the parent's old repo name is still
        # the parent itself).
        if not repo or not parent_repo or same_repo(
            repo, parent_repo, current=parent_repo
        ):
            return False
    parent = issue_parent(str(issue.get("body") or ""))
    parent_matches = (
        parent is not None
        and same_repo(parent[0], parent_repo, current=parent_repo)
        and int(parent[1]) == parent_number
    )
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
    """One request issue rebuilt from GitHub.

    Lifecycle definitions (spec §1.1): ``resolved = state == "closed"`` is
    the witness predicate (any closed request, done or rejected, suppresses
    a duplicate by key/title/details and is never re-linked or reopened);
    ``completed = resolved and "harness:done" in labels`` is only the
    done-vs-rejected classification for the report, never the witness
    predicate; ``rejected = resolved and not completed``; ``retry`` is
    ``"harness:retry" in labels or state_reason == "reopened"`` — but only
    ``closed`` + ``harness:retry`` is a retry *event* (excluded from
    witnesses, listed in ``retries[]``), while an open record with
    ``retry=true`` stays a canonical/open witness outside ``retries[]``.
    """

    repo: str
    issue: int
    parent: int
    identity: RequestIdentity
    state: str              # "open" | "closed"
    state_reason: str = ""  # "completed" | "not_planned" | "reopened" | ""
    resolved: bool = False  # state == "closed" (the witness predicate)
    completed: bool = False  # resolved and harness:done (classification only)
    retry: bool = False     # label harness:retry or state_reason == "reopened"
    legacy: bool = False
    source: dict[str, Any] = field(default_factory=dict)
    # For a collapsed open duplicate: the canonical issue number it repeats.
    duplicate_of: int = 0

    @property
    def rejected(self) -> bool:
        """Closed without ``harness:done`` — classification, not a predicate."""
        return self.resolved and not self.completed

    @property
    def witness_class(self) -> str:
        """Witness tier: ``open`` / ``closed_done`` / ``closed_rejected``."""
        if self.state != "closed":
            return "open"
        return "closed_done" if self.completed else "closed_rejected"

    @property
    def retry_event(self) -> bool:
        """True only for ``closed`` + ``harness:retry`` (a retries[] entry)."""
        if self.state != "closed":
            return False
        labels = {label.lower() for label in issue_labels(self.source or {})}
        return RETRY_LABEL.lower() in labels

    @property
    def ref(self) -> str:
        return f"{self.repo}#{self.issue}"

    @property
    def url(self) -> str:
        html_url = str((self.source or {}).get("html_url") or "")
        return html_url or f"https://github.com/{self.repo}/issues/{self.issue}"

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
    # Closed + harness:retry records only: excluded from witnesses, so the
    # same key may be requested again. Open retry/reopened records are
    # canonical witnesses and never appear here.
    retries: list[RequestRecord] = field(default_factory=list)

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
    later run must not silently recreate it.  ``completed`` narrows to the
    done classification (``closed`` + ``harness:done``); a rejected closed
    request has ``resolved=True, completed=False``.  Retry is explicit only
    for a closed record: ``closed`` + ``harness:retry`` is not a witness and
    lands in ``retries[]`` so the same key may be requested again.  An open
    record with ``harness:retry`` or ``state_reason="reopened"`` keeps
    ``retry=true`` but stays a canonical/open witness outside ``retries[]``.

    Open requests are unresolved, but several open issues with one canonical
    key collapse into one deterministic canonical issue (the smallest number);
    the rest are reported as ``duplicate_of`` and never grow the ledger.
    """
    records: list[RequestRecord] = []
    retries: list[RequestRecord] = []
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
            if current_scope:
                if record_scope and record_scope != current_scope:
                    continue
            else:
                # Пустой alias не значит «совпадает всё» (§2.7): marked-запись
                # включается только при parent-маркере текущего прогона,
                # нормализованном по переименованиям (старое имя репо в
                # маркере не выбрасывает запись из scope). Без маркера —
                # только пустой key-scope (key без «.») или scope текущего
                # repo.
                parent_marker = issue_parent(body)
                if parent_marker is not None:
                    if not (
                        same_repo(parent_marker[0], parent_repo, current=parent_repo)
                        and parent_marker[1] == parent_issue
                    ):
                        continue
                else:
                    key_scope = (
                        record_scope if "." in identity.key else ""
                    )
                    repo_scope = normalize_text(parent_repo).replace(" ", "_")
                    if key_scope and key_scope != repo_scope:
                        continue
        parent = issue_parent(body)
        parent_number = (
            parent[1]
            if parent and same_repo(parent[0], parent_repo, current=parent_repo)
            else 0
        )
        state = str(issue.get("state") or "").strip().lower()
        state_reason = str(issue.get("state_reason") or "").strip().lower()
        labels = {label.lower() for label in issue_labels(issue)}
        resolved = state == "closed"
        record = RequestRecord(
            repo=repo,
            issue=number,
            parent=parent_number,
            identity=identity,
            state=state,
            state_reason=state_reason,
            resolved=resolved,
            completed=resolved and DONE_LABEL.lower() in labels,
            retry=RETRY_LABEL.lower() in labels or state_reason == "reopened",
            legacy=legacy,
            source=issue,
        )
        if record.retry_event:
            # Explicit retry opt-out (closed + harness:retry only): not a
            # witness, so the same key may be requested again (the label is
            # removed by the operator).  Open + label / reopened records
            # keep retry=true above but stay canonical open witnesses.
            retries.append(record)
            continue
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
        retries=retries,
    )


@dataclass(frozen=True)
class Witness:
    """The matched record that suppresses a candidate, plus the rest.

    ``primary`` wins by tier priority (below); ``also`` holds the remaining
    matched witnesses in the same deterministic order.  ``reason`` is the
    v3 tier reason, ``match`` the match kind, ``witness_class`` the tier of
    the primary.
    """

    primary: RequestRecord
    also: list[RequestRecord]
    reason: str
    match: str              # "key" | "title" | "details"
    witness_class: str      # "open" | "closed_done" | "closed_rejected"


def _tier_priority(record: RequestRecord) -> int:
    """Tier order: open canonical (1) > closed done (2) > closed rejected (3)."""
    if record.state != "closed":
        return 0
    return 1 if record.completed else 2


def _match_kind(
    candidate: RequestIdentity, record: RequestRecord
) -> str | None:
    """Match kind for one record; label order is key > title > details."""
    if candidate.key and candidate.key == record.identity.key:
        return "key"
    if candidate.title and candidate.title == record.identity.title:
        return "title"
    if (
        candidate.details_sha256
        and candidate.details_sha256 != EMPTY_DETAILS_FINGERPRINT
        and candidate.details_sha256 == record.identity.details_sha256
    ):
        return "details"
    return None


def _witness_reason(record: RequestRecord, match: str) -> str:
    """V3 reason for a matched witness (spec §2.3 table)."""
    if match == "key" and record.legacy:
        return "legacy_key"
    if record.state != "closed":
        return f"open_{match}"
    return "closed_done" if record.completed else "closed_rejected"


def select_witness(
    candidate: RequestIdentity,
    records: Iterable[RequestRecord],
) -> Witness | None:
    """Select the deterministic witness suppressing ``candidate``, if any.

    The match predicate is identical for every tier — key (including an
    inferred legacy key), normalized title, or a non-empty details
    fingerprint — so any closed record (done or rejected) suppresses by
    key alone.  Only the choice among several matches is tiered: open
    canonical first, then closed done, then closed rejected; within a
    tier the smallest issue number wins, regardless of listing order.

    Closed ``harness:retry`` records are retry events, never witnesses
    (they are not in ``also`` either).  Open non-canonical duplicates do
    not participate: only the minimal open issue per key is considered,
    the rest are ``open_duplicate`` records.  An open record with
    ``retry=true`` (label or reopened) stays a canonical witness.
    """
    materialized = list(records)
    canonical_open: dict[str, int] = {}
    for record in materialized:
        if record.state == "closed" or not record.identity.key:
            continue
        current = canonical_open.get(record.identity.key)
        if current is None or record.issue < current:
            canonical_open[record.identity.key] = record.issue

    matches: list[tuple[RequestRecord, str]] = []
    for record in materialized:
        if record.retry_event:
            continue
        if (
            record.state != "closed"
            and record.identity.key
            and canonical_open.get(record.identity.key) != record.issue
        ):
            continue
        match = _match_kind(candidate, record)
        if match is not None:
            matches.append((record, match))
    if not matches:
        return None
    matches.sort(key=lambda item: (_tier_priority(item[0]), item[0].issue))
    primary, match = matches[0]
    return Witness(
        primary=primary,
        also=[record for record, _ in matches[1:]],
        reason=_witness_reason(primary, match),
        match=match,
        witness_class=primary.witness_class,
    )


@dataclass(frozen=True)
class Disposition:
    """T40 classification of a repeated finding against one witness record.

    ``action`` is one of ``allow`` (no witness), ``suppress`` (open duplicate,
    unchanged v3 rule), ``block`` (recreate-guard: a closed request without
    live proof of resolution) or ``allow_regress`` (closed *resolved* request:
    a new issue is allowed as a regression, witness attached).

    ``resolved`` in UVA-4 terms is ``closed and harness:done and
    verified_fix != ""``: the done label alone is not a proof.  A blocked
    disposition always carries ``escalation=True``: the absence of a fix is a
    finding, never a silent suppression.
    """

    action: str = "allow"
    reason: str = ""
    recreate_guard: bool = False
    verified_fix: str = ""
    verified_kind: str = ""
    escalation: bool = False
    evidence: tuple[dict[str, str], ...] = ()

    @property
    def create_blocked(self) -> bool:
        return self.action == "block"

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "action": self.action,
            "reason": self.reason,
            "recreate_guard": self.recreate_guard,
            "verified_fix": self.verified_fix,
            "verified_kind": self.verified_kind,
            "escalation": self.escalation,
        }
        if self.evidence:
            data["evidence"] = [dict(item) for item in self.evidence]
        return data


def _comment_login(comment: dict[str, Any]) -> str:
    user = comment.get("user")
    return str(user.get("login") or "") if isinstance(user, dict) else ""


def _merge_sha_from_comment(body: str) -> str:
    """Merge SHA from the ``- PR: <url> (`<sha>`)`` line of a merge summary."""
    match = _PR_LINE_RE.search(body)
    if not match:
        return ""
    sha = _MERGE_SHA_RE.search(match.group(1))
    return sha.group(1) if sha else ""


def extract_verified_fix(
    comments: Iterable[dict[str, Any]],
    *,
    bot_login: str = DEFAULT_BOT_LOGIN,
    repo: str = "",
) -> tuple[str, str]:
    """Live resolution proof from the witness issue's own bot comments.

    Returns ``(verified_fix, verified_kind)``:

    - ``merge_sha``: a bot comment carrying ``## Harness: готово`` with a
      merge line; the backticked 7-40 char hex token of that line is the merge
      SHA (as found, not normalized), and ``verified_fix`` is
      ``<pr-repo or repo>@<sha>``.
    - ``spec_accepted``: a bot ``render_spec_merge_note`` comment stating the
      SPEC PR really merged (``слит автоматически``); ``verified_fix`` is
      ``<repo>#<pr> (spec merged)``.

    Only comments authored by ``bot_login`` count.  The ``harness:done``
    label alone, user comments and arbitrary bot comments are *not* proof:
    the result is ``("", "")`` = "not confirmed".  ``repo`` is an optional
    fallback when the comment itself does not name the repository.
    """
    merge_fix = ""
    spec_fix = ""
    for comment in comments or ():
        if not isinstance(comment, dict) or _comment_login(comment) != bot_login:
            continue
        body = str(comment.get("body") or "")
        if HARNESS_DONE_MARKER in body and not merge_fix:
            sha = _merge_sha_from_comment(body)
            if sha:
                pr_repo_match = _PR_URL_RE.search(body)
                pr_repo = pr_repo_match.group(1) if pr_repo_match else repo
                merge_fix = f"{pr_repo}@{sha}" if pr_repo else sha
        if SPEC_MERGE_NOTE_MARKER in body and not spec_fix:
            number = _SPEC_PR_RE.search(body)
            if number and SPEC_MERGED_MARKER in body:
                pr = number.group(1)
                spec_fix = f"{repo}#{pr} (spec merged)" if repo else f"#{pr} (spec merged)"
    if merge_fix:
        return merge_fix, "merge_sha"
    if spec_fix:
        return spec_fix, "spec_accepted"
    return "", ""


def disposition_for(
    candidate: RequestIdentity,
    record: RequestRecord,
    *,
    verified_fix: str = "",
    verified_kind: str = "",
) -> Disposition:
    """Disposition matrix for a repeated finding matched by ``record``.

    - open record: ``suppress`` (v3 duplicate rule, guard not engaged);
    - closed retry event: ``allow`` (retry semantics, v3 unchanged);
    - closed without ``harness:done``: ``block`` + recreate-guard;
    - closed with ``harness:done`` but no live ``verified_fix``: behaves
      unresolved -> ``block`` + recreate-guard (the label is not proof);
    - closed with ``harness:done`` and ``verified_fix``: ``allow_regress``.

    The classification is deterministic and independent of any desired
    verdict: no fix found means a finding, not suppression.
    """
    if record.retry_event:
        return Disposition(action="allow", reason="retry")
    if record.state != "closed":
        match = _match_kind(candidate, record) or "key"
        return Disposition(action="suppress", reason=_witness_reason(record, match))
    if not record.completed or not verified_fix:
        return Disposition(
            action="block",
            reason=UNRESOLVED_CLOSED_REASON,
            recreate_guard=True,
            escalation=True,
            verified_fix=verified_fix,
            verified_kind=verified_kind,
        )
    return Disposition(
        action="allow_regress",
        reason="verified_fix",
        verified_fix=verified_fix,
        verified_kind=verified_kind,
    )


def _block_evidence(
    record: RequestRecord,
    *,
    verified_fix: str,
    verified_kind: str,
    comments_fetched: bool,
) -> dict[str, str]:
    """Brief conservative evidence for one closed witness that blocks.

    Names only what was checked and its outcome: never comment bodies,
    titles or other free text from GitHub.
    """
    if not record.completed:
        proof = "closed_without_done"
    elif verified_fix:
        proof = f"live_proof:{verified_kind}" if verified_kind else "live_proof"
    elif comments_fetched:
        proof = "done_without_live_proof"
    else:
        proof = "comments_not_fetched"
    return {
        "ref": record.ref,
        "done": "yes" if record.completed else "no",
        "proof": proof,
    }


_DISPOSITION_RANK = {"allow": 0, "suppress": 1, "allow_regress": 2, "block": 3}


def _disposition_rank(disposition: Disposition) -> int:
    return _DISPOSITION_RANK.get(disposition.action, 0)


def select_witness_with_disposition(
    candidate: RequestIdentity,
    records: Iterable[RequestRecord],
    *,
    comments_by_ref: Mapping[str, Iterable[dict[str, Any]]] | None = None,
    bot_login: str = DEFAULT_BOT_LOGIN,
) -> tuple[Witness | None, Disposition]:
    """``select_witness`` plus a T40 disposition backed by live proof.

    ``comments_by_ref`` maps ``repo#issue`` to that issue's comments (the
    bounded fetch belongs to the caller).  A missing entry means "not
    confirmed" -> fail-closed ``block``, never a silent create.

    For a group of matched closed records the worst guard outcome wins:
    one unresolved witness blocks even when another witness has proof
    (conflicting evidence).  An open primary stays a v3 ``suppress``.
    """
    witness = select_witness(candidate, records)
    if witness is None:
        return None, Disposition(action="allow")
    if witness.primary.state != "closed":
        return witness, Disposition(action="suppress", reason=witness.reason)
    comments_map = comments_by_ref or {}
    dispositions: list[Disposition] = []
    evidence: list[dict[str, str]] = []
    for record in (witness.primary, *witness.also):
        if record.state != "closed":
            continue
        comments = comments_map.get(record.ref)
        verified_fix, verified_kind = extract_verified_fix(
            comments or (),
            bot_login=bot_login,
            repo=record.repo,
        )
        disposition = disposition_for(
            candidate,
            record,
            verified_fix=verified_fix,
            verified_kind=verified_kind,
        )
        if disposition.create_blocked:
            # N3: block-path evidence only (resolved/suppress paths stay
            # empty), one brief entry per witness that blocks.
            evidence.append(
                _block_evidence(
                    record,
                    verified_fix=verified_fix,
                    verified_kind=verified_kind,
                    comments_fetched=record.ref in comments_map
                    and comments is not None,
                )
            )
        dispositions.append(disposition)
    if not dispositions:
        return witness, Disposition(action="suppress", reason=witness.reason)
    best = max(dispositions, key=_disposition_rank)
    if best.create_blocked and evidence:
        best = replace(best, evidence=tuple(evidence))
    return witness, best


def queued_duplicate_reason(witness: Witness) -> str:
    """Match-kind label kept in ``queued[].duplicate_reason`` for compatibility.

    The dedup artifact carries the v3 tier ``reason``; the queued summary
    historically reports the match kind (``key``/``title``/``details``),
    with ``legacy_key`` for an inferred legacy key match.
    """
    if witness.match == "key" and witness.primary.legacy:
        return "legacy_key"
    return witness.match


def find_duplicate_request(
    candidate: RequestIdentity,
    records: Iterable[RequestRecord],
) -> tuple[RequestRecord, str] | None:
    """Backward-compatible wrapper over :func:`select_witness`.

    Returns ``(primary_record, match_kind)`` where the second element is
    the historical queued label (see :func:`queued_duplicate_reason`).
    """
    witness = select_witness(candidate, records)
    if witness is None:
        return None
    return witness.primary, queued_duplicate_reason(witness)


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
        state_reason="",
        resolved=False,
        completed=False,
        retry=False,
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


def retry_entry(record: RequestRecord) -> dict[str, Any]:
    """Serialize one closed ``harness:retry`` retry event for the artifact."""
    return {
        "key": record.identity.key,
        "issue": record.issue,
        "url": record.url,
        "reason": "harness:retry",
    }


def write_duplicate_results(
    path: Path,
    results: Iterable[DuplicateResult],
    *,
    repo: str,
    dry_run: bool,
    reconciled: bool,
    error: str = "",
    retries: Iterable[RequestRecord] = (),
    counts: dict[str, Any] | None = None,
) -> None:
    """Write the compact run-level explanation of suppressed duplicates.

    ``retries[]`` lists only closed ``harness:retry`` events (sorted by
    issue number); open retry/reopened records are witnesses, not events.

    T40 keeps ``version`` at 2 (backward compatible): each entry only gains
    the guard fields when they are set, and the run-level block adds
    ``recreate_guard`` (blocked/escalated) plus ``verified_resolved``.
    ``counts`` is an optional T37 counter block passed through verbatim.
    Serialization is ``sort_keys`` so an unchanged world gives byte-equal
    artifacts (idempotency).
    """
    materialized = list(results)
    payload: dict[str, Any] = {
        "version": DEDUP_VERSION,
        "repo": repo,
        "dry_run": bool(dry_run),
        "reconciled": bool(reconciled),
        "duplicates": [result.as_dict() for result in materialized],
        "retries": [
            retry_entry(record)
            for record in sorted(retries, key=lambda item: item.issue)
        ],
        "recreate_guard": {
            "blocked": sum(1 for result in materialized if result.recreate_guard),
            "escalated": sum(1 for result in materialized if result.escalation),
        },
        "verified_resolved": sum(
            1
            for result in materialized
            if result.verified_fix and not result.recreate_guard
        ),
    }
    if counts is not None:
        payload["counts"] = dict(counts)
    if error:
        payload["error"] = error
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
