#!/usr/bin/env python3
"""Compact request ledger for the test-user.

GitHub is the source of truth.  The ledger is a rebuilt materialized view:
every run lists GitHub issues, keeps only unresolved requests, and may use a
resolved (closed) request as a duplicate witness.  No request state is
committed to this repository.

The module also carries the pure semantic matcher (phase 0): fingerprints,
closure classification, weighted scoring and a deterministic decision.  That
part never touches the network, the filesystem or global state, does not
mutate its inputs, and is bounded by the ``MAX_*`` limits below.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sys
import unicodedata
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

# A-39: канонические имена — из REPO_ANCHOR-пина repo_scope (единственное
# место значений); импорт якоря не читает конфиг (см. repo_scope).
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from repo_scope import REPO_ANCHOR  # noqa: E402

# Верхний предел анализируемого текста: защита от гигантских issue body.
MAX_TEXT_CHARS = 20_000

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
# Служебная причина записи test-user-dedup.json для открытого дубля,
# схлопнутого в канонический witness (не подавление находки-кандидата).
OPEN_DUPLICATE_REASON = "open_duplicate"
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


def normalize_text(value: str, *, limit: int | None = None) -> str:
    """Lower-case, punctuation-insensitive text used for stable fingerprints.

    RU/EN friendly: ``ё`` folds to ``е``, case and punctuation are dropped.
    Without ``limit`` the whole input is normalized: identity hashes must see
    a difference past :data:`MAX_TEXT_CHARS`.  Semantic helpers pass
    ``limit=MAX_TEXT_CHARS`` so a hostile body cannot make their regex work
    unbounded.
    """
    text = str(value or "")
    if limit is not None:
        text = text[:limit]
    text = unicodedata.normalize("NFKC", text)
    text = text.lower().replace("ё", "е")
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


_NOT_PROVIDED = object()


def fingerprint(
    value: str,
    details: Any = _NOT_PROVIDED,
    body: Any = _NOT_PROVIDED,
    alias: Any = _NOT_PROVIDED,
    parent: Any = _NOT_PROVIDED,
) -> str | Fingerprint:
    """Stable fingerprint of a request.

    Called with a single argument it keeps the legacy ledger contract: a
    compact ``sha256:...`` string of the full normalized text.  The ledger
    identity fields (``RequestIdentity.title_sha256`` and
    ``details_sha256``) are built from it, so it never clips the input.
    Called with the full request shape
    ``fingerprint(title, details, body, alias, parent)`` it returns a
    :class:`Fingerprint` dataclass for semantic matching, whose excerpts
    are bounded by :data:`MAX_TEXT_CHARS`.
    """
    if (
        details is _NOT_PROVIDED
        and body is _NOT_PROVIDED
        and alias is _NOT_PROVIDED
        and parent is _NOT_PROVIDED
    ):
        normalized = normalize_text(value)
        return "sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return _request_fingerprint(
        value,
        "" if details is _NOT_PROVIDED else details,
        "" if body is _NOT_PROVIDED else body,
        "" if alias is _NOT_PROVIDED else alias,
        None if parent is _NOT_PROVIDED else parent,
    )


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
            reason=OPEN_DUPLICATE_REASON,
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
    except (TypeError, ValueError, RecursionError):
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


def _int_or(value: Any, default: int = 0) -> int:
    """One fail-closed coercion for GitHub number fields.

    Used for ``issue.number``, ``parent_issue`` and the ``parent[n]`` of a
    body marker: ``None``, empty or non-numeric strings, booleans,
    containers, non-finite or fractional floats all become ``default``
    instead of raising ``ValueError``/``TypeError``.  Issue numbers are
    positive, so ``0`` and negative values count as absent as well.
    """
    if value is None or isinstance(value, bool):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if isinstance(value, float) and not value.is_integer():
        return default
    if number <= 0:
        return default
    return number


def issue_parent(body: str) -> tuple[str, int] | None:
    match = _PARENT_RE.search(str(body or ""))
    if not match:
        return None
    return match.group(1), _int_or(match.group(2))


# Repository renames (old → current), confirmed from live issue bodies and
# the live repositories themselves: fah-core#180/#182/#244 carry parent
# markers with the old name ("Родитель: free-autonomy-harness/harness-core#48"
# / "#25") after the 2026-12-14 harness-core→fah-core rename, and the
# harness-work→fah-work rename happened in the same window.  Keys are stored
# lower-case and cover both the short and the full old name; lookup is
# case-insensitive.  Unknown names resolve to themselves (identity): the
# table only adds knowledge, never invents it.  Data-driven — new renames
# are ordinary PRs extending this table.
_CANON_OWNER = REPO_ANCHOR["owner"]
_CANON_REPOS = REPO_ANCHOR["repos"]
REPO_RENAMES: dict[str, str] = {
    "harness-core": _CANON_REPOS["core"],
    f"{_CANON_OWNER}/harness-core": f"{_CANON_OWNER}/{_CANON_REPOS['core']}",
    "harness-work": _CANON_REPOS["work"],
    f"{_CANON_OWNER}/harness-work": f"{_CANON_OWNER}/{_CANON_REPOS['work']}",
}
MAX_RENAME_DEPTH = 5

# A rename participant is either a fully qualified ``owner/repo`` or a bare
# historical short name (the table stores both forms); each segment uses the
# same character class as ``repo_scope.REPO_RE``.  An all-dots segment is
# rejected separately: it matches the class but is never a repository name.
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?$")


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
        if not replacement:
            # Empty/invalid target: identity, never a partial "<org>/" join.
            break
        if _canonical_repo_key(replacement) == key:
            # Self rename is a no-op, not a step.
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


def _valid_repo_name(value: str) -> bool:
    """Shape check for one rename participant (bare or ``owner/repo``)."""
    text = str(value or "").strip()
    if not text or not _REPO_NAME_RE.match(text):
        return False
    return all(segment.strip(".") for segment in text.split("/"))


def validate_repo_renames(
    table: Mapping[str, str] | None = None,
) -> list[str]:
    """Deterministic problems of a rename table (empty list == valid).

    Classes: empty key/value, malformed name, self rename (case-insensitive),
    duplicate key after case-folding, cycle.  Pure: no I/O, no mutation of
    the table; the order of the messages is deterministic (raw keys sorted).
    """
    data = REPO_RENAMES if table is None else table
    problems: list[str] = []
    normalized: dict[str, str] = {}
    for raw_key in sorted(data, key=str):
        raw_value = data[raw_key]
        key = _canonical_repo_key(raw_key)
        value = _canonical_repo_key(raw_value)
        if not key:
            problems.append("empty rename key")
            continue
        if key in normalized:
            problems.append(f"duplicate rename key: {key}")
            continue
        normalized[key] = value
        if not value:
            problems.append(f"empty rename value: {key}")
        elif not (_valid_repo_name(raw_key) and _valid_repo_name(raw_value)):
            problems.append(
                f"malformed rename name: {str(raw_key)!r} -> {str(raw_value)!r}"
            )
        if key == value:
            problems.append(f"self rename: {key}")
    # Cycles: walk the normalized graph, report each cycle once in the
    # canonical (minimum) rotation, bounded by the table size.
    seen_cycles: set[tuple[str, ...]] = set()
    for start in sorted(normalized):
        path: list[str] = []
        node = start
        while True:
            if node in path:
                cycle = tuple(path[path.index(node):])
                if len(cycle) < 2:
                    # A self rename is reported above, not as a 1-cycle.
                    break
                rotation = min(
                    cycle[index:] + cycle[:index]
                    for index in range(len(cycle))
                )
                if rotation not in seen_cycles:
                    seen_cycles.add(rotation)
                    chain = " -> ".join(rotation + rotation[:1])
                    problems.append(f"rename cycle: {chain}")
                break
            path.append(node)
            following = normalized.get(node)
            if not following or following not in normalized:
                break
            if len(path) > len(normalized):
                break
            node = following
    return problems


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
    number = _int_or(issue.get("number"))
    parent_number = _int_or(parent_issue)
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
        # ``parent_number`` 0 means no parent constraint for this run: a
        # malformed marker coerces to ``("repo", 0)`` and must not count as
        # matching "parent 0" (fail closed instead).
        and parent_number > 0
        and same_repo(parent[0], parent_repo, current=parent_repo)
        and parent[1] == parent_number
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
        number = _int_or(issue.get("number"))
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
                        and parent_marker[1] == _int_or(parent_issue)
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

    ``verified_fix``/``verified_kind`` are carried only by the resolved
    ``allow_regress`` outcome: a blocked witness never emits proof, even when
    a SHA-like bot comment was parsed next to it (the matrix §2.3 is explicit:
    a closed request without ``harness:done`` is unresolved regardless).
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
    comments_fetched: bool,
) -> dict[str, str]:
    """Brief conservative evidence for one closed witness that blocks.

    Names only what was checked and its outcome: never comment bodies,
    titles or other free text from GitHub.  A blocking record has no live
    proof by definition (``disposition_for``: done + proof is never a
    block), so the proof field is one of the three unresolved outcomes.
    """
    if not record.completed:
        proof = "closed_without_done"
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
    # The primary is closed, so every matched record is closed too: an open
    # match has tier priority 0 and would have won the ordering above.
    for record in (witness.primary, *witness.also):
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
                    comments_fetched=record.ref in comments_map
                    and comments is not None,
                )
            )
        dispositions.append(disposition)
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
    number = _int_or(created.get("number"))
    if not number:
        return None
    source = dict(created)
    source.setdefault("title", identity.title)
    source.setdefault("state", "open")
    record = RequestRecord(
        repo=view.repo,
        issue=number,
        parent=_int_or(parent_issue),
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


def write_text_atomic_no_follow(path: Path, text: str) -> None:
    """Write *path* atomically without following symlinks.

    A predictable ``<name>.tmp`` opened with ``open()`` follows a planted
    symlink and overwrites an arbitrary host file.  Use a unique temp name
    with ``O_CREAT|O_EXCL|O_NOFOLLOW`` in the target's directory and replace
    via ``dir_fd``; a symlink at *path* itself is replaced, never followed.
    """
    path = Path(path)
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    dir_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    tmp_name = f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(6)}"
    fd = -1
    try:
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644,
            dir_fd=dir_fd,
        )
        data = text.encode("utf-8")
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.close(fd)
        fd = -1
        os.replace(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


def write_request_ledger(path: Path, view: LedgerView) -> None:
    """Write the compact rebuilt ledger atomically."""
    write_text_atomic_no_follow(
        Path(path),
        json.dumps(view.ledger_payload(), ensure_ascii=False, indent=2) + "\n",
    )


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
    write_text_atomic_no_follow(
        Path(path),
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


# ---------------------------------------------------------------------------
# Semantic request matching (phase 0)
# ---------------------------------------------------------------------------
# Чистые функции: без сети, чтения файлов и глобального состояния.  Входы не
# мутируются, объёмы ограничены константами.  Секция не зависит от ledger-части
# выше и не меняет её поведение: test_user.py продолжает пользоваться прежним
# API, а новый матчер подключается отдельно.

SEMANTIC_LEDGER_VERSION = 1

MAX_TOKENS = 400
MAX_AREAS = 20
MAX_FILES = 40
MAX_DEPS = 40
MAX_VERSIONS = 20
MAX_LOG_CHARS = 4_000

BASE_THRESHOLD = 0.78
DEFAULT_THRESHOLD = BASE_THRESHOLD
MARGIN = 0.08
DEFAULT_LOOKBACK_DAYS = 365
DEFAULT_DEDUP_MODE = "shadow"
DEDUP_MODES = ("off", "shadow", "enforce")

CLOSURE_OPEN = "open"
CLOSURE_COMPLETED = "completed"
CLOSURE_NOT_PLANNED = "not_planned"
CLOSURE_WEAK_COMPLETED = "weak_completed"
CLOSURE_UNKNOWN = "unknown"
CLOSURES = (
    CLOSURE_OPEN,
    CLOSURE_COMPLETED,
    CLOSURE_NOT_PLANNED,
    CLOSURE_WEAK_COMPLETED,
    CLOSURE_UNKNOWN,
)

# Порог = база + дельта класса.  not_planned дельты не имеет: отказ от задачи
# не подавляет новую заявку (её всё равно можно создать).
CLOSURE_THRESHOLD_DELTA = {
    CLOSURE_OPEN: -0.06,
    CLOSURE_COMPLETED: 0.02,
    CLOSURE_NOT_PLANNED: 0.0,
    CLOSURE_WEAK_COMPLETED: 0.08,
    CLOSURE_UNKNOWN: 0.12,
}

ACTION_CREATE = "create"
ACTION_SKIP = "skip"
ACTION_LINK = "link"

# Веса компонентов скоринга.  При наличии areas работает первый набор, иначе
# второй; недоступные компоненты (нет данных с одной из сторон) выпадают и
# веса перенормируются по сумме оставшихся.
SCORE_WEIGHTS_WITH_AREAS: tuple[tuple[str, float], ...] = (
    ("areas", 0.40),
    ("files", 0.25),
    ("deps", 0.15),
    ("versions", 0.10),
    ("text", 0.05),
    ("title", 0.05),
)
SCORE_WEIGHTS_WITHOUT_AREAS: tuple[tuple[str, float], ...] = (
    ("files", 0.25),
    ("deps", 0.15),
    ("versions", 0.10),
    ("text", 0.45),
    ("title", 0.05),
)


@dataclass(frozen=True)
class Fingerprint:
    """Compact deterministic view of one request.

    ``title`` is normalized (project/phase prefixes removed), ``tokens`` are
    content tokens of title+details+body, and the structured fields are the
    extracted areas/files/deps/versions.  ``number`` is filled by the caller
    when the fingerprint belongs to a real issue (used for self-veto).
    """

    title: str = ""
    project: str = ""
    parent: int | None = None
    number: int | None = None
    tokens: tuple[str, ...] = ()
    title_tokens: tuple[str, ...] = ()
    areas: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    deps: tuple[str, ...] = ()
    versions: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SemanticWitness:
    """A known request the candidate may duplicate."""

    fingerprint: Fingerprint
    closure: str = CLOSURE_UNKNOWN
    number: int | None = None
    canonical: int | None = None


@dataclass(frozen=True)
class MatchScore:
    """Weighted similarity plus hard-gate diagnostics for one pair."""

    total: float = 0.0
    components: tuple[tuple[str, float], ...] = ()
    weights: tuple[tuple[str, float], ...] = ()
    shared_tokens: int = 0
    veto: str = ""
    note: str = ""


@dataclass(frozen=True)
class MatchDecision:
    """Final deterministic decision for one candidate.

    ``action`` is the semantic outcome (create/skip/link) and does not depend
    on the mode; ``applied`` says whether the caller may act on it (only in
    ``enforce``).  ``alternatives`` is a bounded sorted list of
    ``(issue_number, closure, score)`` for the decision log.
    """

    action: str = ACTION_CREATE
    applied: bool = False
    mode: str = DEFAULT_DEDUP_MODE
    score: float = 0.0
    threshold: float = BASE_THRESHOLD
    matched_number: int | None = None
    closure: str = ""
    reasons: tuple[str, ...] = ()
    veto: str = ""
    alternatives: tuple[tuple[int | None, str, float], ...] = ()


class Closure(str):
    """Closure class string plus the canonical issue of a duplicate, if named.

    Subclasses ``str`` so the result can be used as the plain class name
    (``classify_closure(...) == "completed"``), while ``kind`` and
    ``canonical`` expose the structured view.
    """

    canonical: int | None

    def __new__(cls, kind: str, canonical: int | None = None) -> Closure:
        obj = super().__new__(cls, str(kind or CLOSURE_UNKNOWN))
        obj.canonical = canonical
        return obj

    @property
    def kind(self) -> str:
        return str(self)


# --- text/token helpers ----------------------------------------------------

_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does doing for
    from had has have having he her here hers him his how i if in into is it
    its just like may me might more most my no nor not of off on once only or
    other our out over own same she should so some such than that the their
    them then there these they this those through to too under until up very
    was we were what when where which while who whom why will with would you
    your
    """.split()
) | frozenset(
    """
    и в во не что он на я с со как а то все она так его но да ты к у же вы за
    бы по только ее мне было вот от меня еще нет о из ему теперь когда даже ну
    вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь там
    потом себя ничего ей может они тут где есть надо ней для мы тебя их чем
    была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того
    потому этого какой совсем ним здесь этом один почти мой тем чтобы нее
    сейчас были куда зачем всех никогда можно при наконец два об другой хоть
    после над больше тот через эти нас про всего них какая много разве три эту
    моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им
    более всегда конечно всю между это
    """.split()
)

# Слова, которые сами по себе не делают совпадение специфичным.
_GENERIC_TOKENS = frozenset(
    """
    ошибка ошибку ошибки баг бага проблема проблемы broken fail fails failed
    failure issue request задача запрос нужно надо можно должен должна
    сделать добавить исправить починить проверить работает работало не так
    тоже этот эта это все еще уже
    """.split()
)

_REGRESSION_MARKERS = (
    "регресс",
    "regression",
    "снова",
    "опять",
    "повторно",
    "по-прежнему",
    "по прежнему",
    "still broken",
    "still fails",
    "still failing",
    "not fixed",
    "не исправлено",
    "не починили",
    "вернулось",
    "reopened",
    "reopen",
)


def _clip(value: Any, limit: int = MAX_TEXT_CHARS) -> str:
    """Stringify and bound a value without mutating it."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    return text[:limit]


def content_tokens(value: str, *, limit: int = MAX_TEXT_CHARS) -> tuple[str, ...]:
    """Meaningful unique tokens in first-seen order (RU/EN stopwords dropped).

    The input is bounded to ``limit`` characters; identity hashing does not
    use this helper.
    """
    tokens: list[str] = []
    seen: set[str] = set()
    for token in normalize_text(value, limit=limit).split():
        if token in _STOPWORDS or token in seen:
            continue
        if len(token) == 1 and not token.isdigit():
            continue
        seen.add(token)
        tokens.append(token)
        if len(tokens) >= MAX_TOKENS:
            break
    return tuple(tokens)


# --- structured extraction ------------------------------------------------

AREA_TERMS: dict[str, tuple[str, ...]] = {
    "api": ("api", "endpoint", "эндпоинт"),
    "auth": ("auth", "oauth", "login", "логин", "авторизация", "аутентификация"),
    "billing": ("billing", "cost", "costs", "стоимость", "бюджет", "budget", "расход"),
    "ci": ("ci", "github actions", "workflow", "workflows", "пайплайн", "pipeline"),
    "console": ("console", "консоль", "dashboard", "дашборд"),
    "deploy": ("deploy", "deployment", "деплой", "release", "релиз", "publish", "публикация"),
    "docs": ("docs", "documentation", "документация", "readme", "runbook", "гайд"),
    "keys": ("api key", "api keys", "ключ", "ключи", "ключей", "secret", "секрет"),
    "ledger": ("ledger", "реестр", "dedup", "дедуп", "дубликат", "duplicate"),
    "linux": ("linux", "линукс", "ubuntu"),
    "memory": ("memory", "память", "recall", "запомни", "вспомни"),
    "merge": ("merge", "мерж", "merge queue", "review", "ревью"),
    "providers": ("provider", "providers", "провайдер", "llm"),
    "repo": ("repo", "repository", "репозиторий", "репо"),
    "security": ("security", "безопасность", "уязвимость", "vulnerability", "gitleaks", "cve"),
    "subagents": ("subagent", "subagents", "субагент", "субагенты"),
    "tests": ("test", "tests", "тест", "тесты", "pytest", "unittest", "coverage", "покрытие"),
    "test-user": ("test-user", "test user", "тест юзер", "тестирующий юзер"),
    "windows": ("windows", "виндовс"),
}


def extract_areas(value: str, *, limit: int = MAX_TEXT_CHARS) -> tuple[str, ...]:
    """Canonical RU/EN areas mentioned in the text, sorted and bounded."""
    padded = f" {normalize_text(value, limit=limit)} "
    found: list[str] = []
    for area, terms in AREA_TERMS.items():
        for term in terms:
            needle = normalize_text(term)
            if needle and f" {needle} " in padded:
                found.append(area)
                break
    return tuple(sorted(found)[:MAX_AREAS])


_FILE_EXTENSIONS = (
    "py|sh|bash|yml|yaml|json|md|rst|txt|toml|cfg|ini|ts|tsx|js|jsx|html|css|"
    "sql|go|rs|java|kt"
)
_FILE_RE = re.compile(
    rf"(?<![\w/.:-])((?:[\w.-]+/)*[\w.-]+\.(?:{_FILE_EXTENSIONS}))(?![\w.-])",
    re.IGNORECASE,
)


def extract_files(value: str, *, limit: int = MAX_TEXT_CHARS) -> tuple[str, ...]:
    """Repository-relative file paths mentioned in the text (sorted, unique)."""
    found: set[str] = set()
    for match in _FILE_RE.finditer(_clip(value, limit)):
        path = match.group(1).replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        if path:
            found.add(path)
        if len(found) >= MAX_FILES:
            break
    return tuple(sorted(found)[:MAX_FILES])


_KNOWN_DEPS = frozenset(
    """
    aiohttp anthropic boto3 click django fastapi flask ghapi httpx jinja2 numpy
    openai playwright pydantic pytest requests rich ruamel sqlalchemy torch
    urllib3
    """.split()
)
_DEP_INSTALL_RE = re.compile(
    r"\b(?:pip3?|uv|poetry)\s+(?:install|add)\s+([A-Za-z0-9][A-Za-z0-9_.-]*)"
)
_DEP_PIN_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_.-]{1,40})\s*(?:==|>=|<=|~=|!=)\s*\d")
_DEP_IMPORT_RE = re.compile(r"\b(?:from|import)\s+([A-Za-z_][A-Za-z0-9_.]*)")


def _normalize_dep(name: str) -> str:
    text = str(name or "").strip().lower().replace("_", "-")
    text = text.split(".", 1)[0]
    return text.strip("-")


def extract_deps(value: str, *, limit: int = MAX_TEXT_CHARS) -> tuple[str, ...]:
    """Dependency names from install/pin/import forms and a known vocabulary."""
    text = _clip(value, limit)
    found: set[str] = set()
    for pattern in (_DEP_INSTALL_RE, _DEP_PIN_RE, _DEP_IMPORT_RE):
        for match in pattern.finditer(text):
            name = _normalize_dep(match.group(1))
            if name:
                found.add(name)
    for token in normalize_text(text, limit=limit).split():
        if token in _KNOWN_DEPS:
            found.add(token)
    return tuple(sorted(found)[:MAX_DEPS])


_VERSION_TOKEN_RE = re.compile(
    r"(?<![\w.])(?:v(?:ersion)?\s*)?(\d+(?:\.\d+){1,3})(?![\w.])",
    re.IGNORECASE,
)
_VERSION_NAME_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_.+-]{1,30})\s*(==|>=|<=|~=|!=|=|:)?\s*$"
)
_VERSION_NAME_ALIASES = {
    "py": "python",
    "python3": "python",
    "nodejs": "node",
    "node.js": "node",
}
_KNOWN_VERSION_COMPONENTS = frozenset(
    """
    actions chrome chromium debian django docker fastapi firefox flask gcc
    github glibc go java k8s kubernetes node npm opencode playwright postgres
    postgresql pydantic pytest python redis requests runner rust savant subq
    ubuntu webkit
    """.split()
)


def extract_versions(value: str, *, limit: int = MAX_TEXT_CHARS) -> tuple[tuple[str, str], ...]:
    """``(component, version)`` pairs; component is empty for a bare version.

    A name is kept only for an explicit pin (``name==1.2``) or a known
    runtime/dependency; «релиз 2.1» therefore yields ``("", "2.1")``.
    """
    text = _clip(value, limit)
    found: set[tuple[str, str]] = set()
    for match in _VERSION_TOKEN_RE.finditer(text):
        version = match.group(1)
        name_match = _VERSION_NAME_RE.search(text[: match.start()])
        name = ""
        if name_match:
            raw = name_match.group(1).lower().replace("_", "-")
            raw = _VERSION_NAME_ALIASES.get(raw, raw)
            pinned = bool(name_match.group(2))
            if (pinned or raw in _KNOWN_VERSION_COMPONENTS) and raw not in _STOPWORDS:
                name = raw
        found.add((name, version))
        if len(found) >= MAX_VERSIONS:
            break
    return tuple(sorted(found)[:MAX_VERSIONS])


def _version_parts(value: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in str(value or "").split(".")[:4]:
        digits = re.match(r"\d{1,9}", chunk)
        parts.append(int(digits.group(0)) if digits else 0)
    return tuple(parts)


def _request_fingerprint(
    title: str,
    details: str,
    body: str,
    alias: str,
    parent: int | None,
    *,
    limit: int = MAX_TEXT_CHARS,
) -> Fingerprint:
    title_text = _clip(title, limit)
    details_text = _clip(details, limit)
    body_text = _clip(body, limit)
    combined = "\n".join(
        part for part in (title_text, details_text, body_text) if part
    )
    parent_number: int | None = None
    if parent is not None and not isinstance(parent, bool):
        try:
            parent_number = int(parent)
        except (TypeError, ValueError):
            parent_number = None
    return Fingerprint(
        title=normalize_title(title_text, alias=alias),
        project=normalize_text(alias),
        parent=parent_number,
        tokens=content_tokens(combined, limit=limit),
        title_tokens=content_tokens(title_text, limit=limit),
        areas=extract_areas(combined, limit=limit),
        files=extract_files(combined, limit=limit),
        deps=extract_deps(combined, limit=limit),
        versions=extract_versions(combined, limit=limit),
    )


# --- scoring ---------------------------------------------------------------

def _jaccard(left: Iterable[Any], right: Iterable[Any]) -> float | None:
    a, b = set(left), set(right)
    if not a or not b:
        return None
    return len(a & b) / len(a | b)


def _group_versions(
    values: tuple[tuple[str, str], ...],
) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = {}
    for name, version in values:
        grouped.setdefault(name, set()).add(version)
    return grouped


def _version_similarity(
    left: tuple[tuple[str, str], ...],
    right: tuple[tuple[str, str], ...],
) -> float | None:
    """Share of common component names whose version sets are equal.

    Versions are grouped by name first: a flat ``dict`` would keep only the
    last version of each component, so ``py 3.12 py 3.11`` against
    ``py 3.12`` would wrongly score 1.0.
    """
    lmap, rmap = _group_versions(left), _group_versions(right)
    common = set(lmap) & set(rmap)
    if not common:
        return None
    equal = sum(1 for name in common if lmap[name] == rmap[name])
    return equal / len(common)


def _disjoint(left: Iterable[Any], right: Iterable[Any]) -> bool:
    a, b = set(left), set(right)
    return bool(a) and bool(b) and not (a & b)


def _newer_version(
    candidate: tuple[tuple[str, str], ...],
    witness: tuple[tuple[str, str], ...],
) -> bool:
    witness_map = dict(witness)
    for name, version in candidate:
        if name in witness_map and _version_parts(version) > _version_parts(
            witness_map[name]
        ):
            return True
    return False


def _has_regression_markers(fingerprint_value: Fingerprint) -> bool:
    tokens = set(fingerprint_value.tokens)
    for marker in _REGRESSION_MARKERS:
        parts = normalize_text(marker).split()
        if parts and set(parts) <= tokens:
            return True
    return False


def _witness_number(witness: SemanticWitness) -> int | None:
    return witness.number if witness.number is not None else witness.fingerprint.number


def score(candidate: Fingerprint, witness: SemanticWitness) -> MatchScore:
    """Weighted similarity of a candidate against one witness.

    Hard gates set ``veto`` (project/parent/self, disjoint areas/files/deps,
    newer candidate version, regression markers against a completed request).
    A veto means "not a duplicate" regardless of the numeric score.
    """
    if not isinstance(candidate, Fingerprint):
        raise TypeError("candidate must be a Fingerprint")
    if not isinstance(witness, SemanticWitness):
        raise TypeError("witness must be a SemanticWitness")
    other = witness.fingerprint
    witness_number = _witness_number(witness)

    veto = ""
    if candidate.number is not None and witness_number == candidate.number:
        veto = "self"
    elif candidate.project and other.project and candidate.project != other.project:
        veto = "project"
    elif candidate.parent is not None and witness_number == candidate.parent:
        veto = "parent"
    elif _disjoint(candidate.areas, other.areas):
        veto = "areas"
    elif _disjoint(candidate.files, other.files):
        veto = "files"
    elif _disjoint(candidate.deps, other.deps):
        veto = "deps"
    elif _newer_version(candidate.versions, other.versions):
        veto = "version"
    elif witness.closure in (CLOSURE_COMPLETED, CLOSURE_WEAK_COMPLETED) and (
        _has_regression_markers(candidate)
    ):
        veto = "regression"

    similarities: dict[str, float | None] = {
        "areas": _jaccard(candidate.areas, other.areas),
        "files": _jaccard(candidate.files, other.files),
        "deps": _jaccard(candidate.deps, other.deps),
        "versions": _version_similarity(candidate.versions, other.versions),
        "text": _jaccard(candidate.tokens, other.tokens),
        "title": _jaccard(candidate.title_tokens, other.title_tokens),
    }
    weights = (
        SCORE_WEIGHTS_WITH_AREAS
        if similarities["areas"] is not None
        else SCORE_WEIGHTS_WITHOUT_AREAS
    )
    used = [
        (name, weight, similarities[name])
        for name, weight in weights
        if similarities.get(name) is not None
    ]
    available = sum(weight for _, weight, _ in used)
    total = (
        sum(weight * float(sim) for _, weight, sim in used) / available
        if available
        else 0.0
    )

    shared = set(candidate.tokens) & set(other.tokens)
    distinctive = shared - _GENERIC_TOKENS
    exact_title = bool(candidate.title) and candidate.title == other.title
    structured = any(
        similarities[name] is not None for name in ("areas", "files", "deps", "versions")
    )
    note = ""
    # Specificity guard: короткое общее совпадение («не работает») не должно
    # проходить порог только за счёт веса текста.
    if not exact_title and not structured and len(distinctive) < 2:
        total = min(total, 0.5)
        note = "specificity"

    return MatchScore(
        total=round(total, 4),
        components=tuple(
            (name, round(float(sim), 4))
            for name, sim in similarities.items()
            if sim is not None
        ),
        weights=tuple(
            (name, round(weight / available, 4) if available else 0.0)
            for name, weight, _ in used
        ),
        shared_tokens=len(shared),
        veto=veto,
        note=note,
    )


# --- closure classification ------------------------------------------------

_DUPLICATE_PATTERNS = (
    re.compile(r"(?i)\bduplicate\s+(?:of\s+)?#?(\d+)"),
    re.compile(r"(?i)\bdup(?:e)?\s+(?:of\s+)?#?(\d+)"),
    re.compile(r"(?i)\bдубликат\s+(?:#)?(\d+)"),
    re.compile(r"(?i)\bдубль\s+(?:#)?(\d+)"),
)
_NOT_PLANNED_LABELS = frozenset(
    {
        "duplicate",
        "harness:duplicate",
        "harness:wontfix",
        "invalid",
        "not planned",
        "not_planned",
        "wontfix",
    }
)
_CONTRADICTION_MARKERS = (
    "not done",
    "not fixed",
    "still broken",
    "still fails",
    "не готово",
    "не исправлено",
    "не работает",
    "не починили",
    "reopen",
    "вернулось",
)
_WEAK_DONE_MARKERS = (
    "готово",
    "done",
    "fixed",
    "resolved",
    "исправлено",
    "сделано",
)


def _issue_state(issue: dict[str, Any]) -> str:
    try:
        return str(issue.get("state") or "").strip().lower()
    except Exception:  # noqa: BLE001 — битый issue не должен ронять классификацию
        return ""


def _state_reason(issue: dict[str, Any]) -> str:
    for key in ("state_reason", "stateReason"):
        try:
            value = issue.get(key)
        except Exception:  # noqa: BLE001
            continue
        if value:
            return normalize_text(str(value))
    return ""


def _label_names(issue: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    try:
        labels = issue.get("labels") or []
    except Exception:  # noqa: BLE001
        return names
    # GitHub normally sends a list, but a single label may arrive as a plain
    # string or dict: iterate it as one item, never as characters/keys.
    if isinstance(labels, (str, dict)):
        labels = [labels]
    for item in labels:
        try:
            raw = item.get("name") if isinstance(item, dict) else item
        except Exception:  # noqa: BLE001
            continue
        text = str(raw or "").strip().lower()
        if text:
            names.add(text)
    return names


def _comment_texts(comments: Any) -> tuple[tuple[str, ...], bool]:
    """Comment bodies plus a degraded flag; never raises."""
    if comments is None:
        return (), False
    if isinstance(comments, (str, dict)):
        comments = [comments]
    try:
        iterator = iter(comments)
    except TypeError:
        return (), True
    texts: list[str] = []
    degraded = False
    for item in iterator:
        try:
            raw = item.get("body") if isinstance(item, dict) else item
            if raw is None:
                continue
            texts.append(str(raw))
        except Exception:  # noqa: BLE001
            degraded = True
            continue
    return tuple(texts), degraded


def _canonical_duplicate(text: str) -> int | None:
    for pattern in _DUPLICATE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        try:
            number = int(match.group(1))
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    return None


def _has_not_planned_text(text: str) -> bool:
    for match in re.finditer(
        r"(?i)\b(?:wontfix|won t fix|not planned|дубликат|duplicate)\b", text
    ):
        prefix = text[max(0, match.start() - 12) : match.start()]
        if re.search(r"(?i)(?:\bnot\s+(?:a\s+)?|\bне\s+)$", prefix):
            continue
        return True
    return False


def _has_merged_marker(text: str) -> bool:
    if re.search(r"(?i)\b(?:not|never|не)\s+(?:merged|смержен|замержен)\b", text):
        return False
    if re.search(r"(?i)\bmerge(?:d)?\s+ok\b", text):
        return True
    return bool(
        re.search(r"(?i)\bmerged\b", text)
        and re.search(r"(?i)\b(?:pr|pull request|merge|мерж)\b", text)
    )


def classify_closure(
    issue: dict[str, Any],
    comments: Any = None,
) -> Closure:
    """Classify a known request as open/completed/not_planned/weak/unknown.

    Priority for closed issues: completed (harness:done label, «Harness:
    готово» comment, merged PR, merge ok) > not_planned (state_reason, labels,
    wontfix/duplicate text; a named duplicate yields the canonical number) >
    weak_completed (state_reason=completed without contradiction, or a weak
    done comment) > unknown.  Matching is case-insensitive.  Unreadable
    comments degrade the result instead of raising.
    """
    if not isinstance(issue, dict):
        return Closure(CLOSURE_UNKNOWN, None)
    state = _issue_state(issue)
    labels = _label_names(issue)
    reason = _state_reason(issue)
    texts, _degraded = _comment_texts(comments)
    try:
        body = str(issue.get("body") or "")
    except Exception:  # noqa: BLE001
        body = ""
    joined = "\n".join(texts)
    all_text = f"{body}\n{joined}".lower()
    canonical = _canonical_duplicate(all_text)

    if state == "open":
        return Closure(CLOSURE_OPEN, canonical)
    if state != "closed":
        return Closure(CLOSURE_UNKNOWN, canonical)

    pull_request = issue.get("pull_request")
    merged_pr = bool(
        isinstance(pull_request, dict) and pull_request.get("merged_at")
    )
    completed = (
        "harness:done" in labels
        or "harness: готово" in all_text
        or merged_pr
        or _has_merged_marker(all_text)
    )

    not_planned = (
        reason
        in {
            "not planned",
            "not_planned",
            "wontfix",
            "won t fix",
            "duplicate",
            "invalid",
            "stale",
        }
        or bool(labels & _NOT_PLANNED_LABELS)
        or _has_not_planned_text(all_text)
    )
    contradiction = any(marker in all_text for marker in _CONTRADICTION_MARKERS)
    weak_done = any(marker in joined.lower() for marker in _WEAK_DONE_MARKERS)

    if completed:
        return Closure(CLOSURE_COMPLETED, canonical)
    if not_planned:
        return Closure(CLOSURE_NOT_PLANNED, canonical)
    if (reason == "completed" or weak_done) and not contradiction:
        return Closure(CLOSURE_WEAK_COMPLETED, canonical)
    return Closure(CLOSURE_UNKNOWN, canonical)


# --- config ----------------------------------------------------------------

def _warn(message: str) -> None:
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _parse_threshold(raw: str) -> float | None:
    try:
        value = float(str(raw).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None
    if value != value or value in (float("inf"), float("-inf")):  # NaN/inf
        return None
    if not 0.0 < value <= 1.0:
        return None
    return value


def _parse_lookback(raw: str) -> int | None:
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not 1 <= value <= 3650:
        return None
    return value


@dataclass(frozen=True)
class DedupConfig:
    """Dedup knobs; invalid environment values fall back with a warning."""

    mode: str = DEFAULT_DEDUP_MODE
    threshold: float = DEFAULT_THRESHOLD
    lookback_days: int = DEFAULT_LOOKBACK_DAYS
    margin: float = MARGIN

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> DedupConfig:
        """Read the knobs from an explicit mapping, never from global state.

        ``environ`` is required: ``None`` is rejected instead of falling back
        to ``os.environ``, because the semantic section promises not to touch
        the process environment.
        """
        if environ is None:
            raise TypeError(
                "environ must be an explicit Mapping; from_env never reads os.environ"
            )
        source = environ
        raw_mode = str(source.get("HARNESS_TEST_USER_DEDUP", "") or "").strip().lower()
        mode = raw_mode or DEFAULT_DEDUP_MODE
        if mode not in DEDUP_MODES:
            _warn(
                f"HARNESS_TEST_USER_DEDUP={raw_mode!r} is invalid; "
                f"using {DEFAULT_DEDUP_MODE!r}"
            )
            mode = DEFAULT_DEDUP_MODE

        raw_threshold = source.get("HARNESS_TEST_USER_DEDUP_THRESHOLD")
        threshold = DEFAULT_THRESHOLD
        if raw_threshold is not None and str(raw_threshold).strip():
            parsed = _parse_threshold(str(raw_threshold))
            if parsed is None:
                _warn(
                    "HARNESS_TEST_USER_DEDUP_THRESHOLD="
                    f"{raw_threshold!r} is invalid; using {DEFAULT_THRESHOLD}"
                )
            else:
                threshold = parsed

        raw_lookback = source.get("HARNESS_TEST_USER_DEDUP_LOOKBACK_DAYS")
        lookback = DEFAULT_LOOKBACK_DAYS
        if raw_lookback is not None and str(raw_lookback).strip():
            parsed_days = _parse_lookback(str(raw_lookback))
            if parsed_days is None:
                _warn(
                    "HARNESS_TEST_USER_DEDUP_LOOKBACK_DAYS="
                    f"{raw_lookback!r} is invalid; using {DEFAULT_LOOKBACK_DAYS}"
                )
            else:
                lookback = parsed_days

        return cls(
            mode=mode,
            threshold=threshold,
            lookback_days=lookback,
        )


def threshold_for(closure: str, base: float = BASE_THRESHOLD) -> float:
    """Threshold for a closure class (clamped to 0..1)."""
    kind = str(closure or CLOSURE_UNKNOWN).strip().lower()
    delta = CLOSURE_THRESHOLD_DELTA.get(
        kind, CLOSURE_THRESHOLD_DELTA[CLOSURE_UNKNOWN]
    )
    return round(min(1.0, max(0.0, float(base) + delta)), 4)


# --- decision --------------------------------------------------------------

def _decision_key(item: tuple[float, SemanticWitness, float, bool, bool]) -> tuple[Any, ...]:
    total, witness, _threshold, _exact, _qualifies = item
    number = _witness_number(witness)
    return (-total, number if number is not None else 10**9, witness.closure)


def decide(
    candidate: Fingerprint,
    witnesses: Iterable[SemanticWitness],
    config: DedupConfig | None = None,
) -> MatchDecision:
    """Deterministic dedup decision for a candidate against known witnesses.

    Open duplicates win over closed ones (``skip``).  A closed duplicate is
    ``link`` unless it is ``not_planned`` (does not suppress creation), or two
    closed witnesses of different classes are within ``margin`` (ambiguous →
    ``create``).  An exact title bypasses the threshold but never a veto.
    ``applied`` is true only in ``enforce`` mode.

    The witness policy (which known requests may suppress a candidate) is
    owned by #29/v2.  This function is deliberately not wired into the
    ledger: do not connect it to ``test_user.py`` as is, and do not change
    its policy without agreement on that issue.
    """
    if not isinstance(candidate, Fingerprint):
        raise TypeError("candidate must be a Fingerprint")
    if config is None:
        config = DedupConfig()
    if not isinstance(config, DedupConfig):
        raise TypeError("config must be a DedupConfig")

    witness_list = [item for item in witnesses or [] if isinstance(item, SemanticWitness)]
    scored: list[tuple[float, SemanticWitness, float, bool, bool]] = []
    vetoed: list[tuple[SemanticWitness, MatchScore]] = []
    for witness in witness_list:
        match = score(candidate, witness)
        if match.veto:
            vetoed.append((witness, match))
            continue
        threshold = threshold_for(witness.closure, config.threshold)
        exact = bool(candidate.title) and candidate.title == witness.fingerprint.title
        scored.append((match.total, witness, threshold, exact, match.total >= threshold or exact))
    vetoed.sort(key=lambda pair: (_witness_number(pair[0]) or 10**9, pair[1].veto))

    alternatives = tuple(
        (_witness_number(witness), witness.closure, total)
        for total, witness, _t, _e, _q in sorted(scored, key=_decision_key)[:5]
    )
    open_items = sorted(
        (item for item in scored if item[1].closure == CLOSURE_OPEN and item[4]),
        key=_decision_key,
    )
    closed_items = sorted(
        (item for item in scored if item[1].closure != CLOSURE_OPEN and item[4]),
        key=_decision_key,
    )

    def build(
        action: str,
        item: tuple[float, SemanticWitness, float, bool, bool] | None,
        reasons: tuple[str, ...],
    ) -> MatchDecision:
        number = _witness_number(item[1]) if item else None
        closure = item[1].closure if item else ""
        threshold = item[2] if item else config.threshold
        total = item[0] if item else 0.0
        applied = config.mode == "enforce" and action in (ACTION_SKIP, ACTION_LINK)
        return MatchDecision(
            action=action,
            applied=applied,
            mode=config.mode,
            score=total,
            threshold=threshold,
            matched_number=number,
            closure=closure,
            reasons=reasons + (f"mode:{config.mode}",),
            veto=vetoed[0][1].veto if vetoed and not item else "",
            alternatives=alternatives,
        )

    if open_items:
        best = open_items[0]
        reasons = ["open_duplicate"]
        if best[3]:
            reasons.append("exact_title")
        return build(ACTION_SKIP, best, tuple(reasons))

    if closed_items:
        best = closed_items[0]
        different_class = next(
            (item for item in closed_items[1:] if item[1].closure != best[1].closure),
            None,
        )
        if different_class is not None and (best[0] - different_class[0]) < config.margin:
            return build(ACTION_CREATE, best, ("ambiguous_margin",))
        if best[1].closure == CLOSURE_NOT_PLANNED:
            return build(ACTION_CREATE, best, ("not_planned_does_not_suppress",))
        reasons = [f"closed_duplicate:{best[1].closure}"]
        if best[3]:
            reasons.append("exact_title")
        return build(ACTION_LINK, best, tuple(reasons))

    return build(ACTION_CREATE, None, ("no_match",))


def render_decision_log(
    candidate: Fingerprint,
    decision: MatchDecision,
    *,
    limit: int = 10,
) -> str:
    """Compact deterministic human-readable explanation of a decision."""
    if not isinstance(candidate, Fingerprint):
        raise TypeError("candidate must be a Fingerprint")
    if not isinstance(decision, MatchDecision):
        raise TypeError("decision must be a MatchDecision")
    limit = max(0, min(int(limit), 50))
    applied = "yes" if decision.applied else "no"
    lines = [
        f"test-user ledger v{SEMANTIC_LEDGER_VERSION}: {decision.action}"
        f" (mode={decision.mode}, applied={applied})",
        f"- candidate: {_clip(candidate.title or '-', 120)}"
        f" [project={candidate.project or '-'},"
        f" parent={candidate.parent if candidate.parent is not None else '-'}]",
        f"- score: {decision.score:.4f} threshold: {decision.threshold:.4f}"
        f" matched: "
        f"{'#' + str(decision.matched_number) if decision.matched_number is not None else '-'}"
        f" closure: {decision.closure or '-'}",
    ]
    if decision.veto:
        lines.append(f"- veto: {decision.veto}")
    if decision.reasons:
        lines.append("- reasons: " + ", ".join(decision.reasons))
    for number, closure, value in decision.alternatives[:limit]:
        label = f"#{number}" if number is not None else "?"
        lines.append(f"  {label} {closure} {value:.4f}")
    return _clip("\n".join(lines), MAX_LOG_CHARS)
