from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import os
import re
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import test_user as tu  # noqa: E402
import test_user_requests as tur  # noqa: E402


class LedgerFakeGH:
    """Small GitHub fake for test-user integration tests."""

    def __init__(self, issues: list[dict] | None = None) -> None:
        self.calls: list[tuple] = []
        self.issues = list(issues or [])
        self.created = 0

    def get_file(self, repo: str, path: str, ref: str = "main") -> str | None:
        return None

    def get_issue(self, repo: str, number: int) -> dict:
        return {"title": "parent", "body": "parent", "state": "open", "labels": []}

    def get_comments(self, repo: str, number: int) -> list[dict]:
        self.calls.append(("get_comments", repo, number))
        return []

    def get_issues(self, repo: str, *, state: str = "all") -> list[dict]:
        self.calls.append(("get_issues", repo, state))
        return list(self.issues)

    def comment(self, repo: str, number: int, body: str) -> dict:
        self.calls.append(("comment", repo, number))
        return {}

    def _request(self, method: str, path: str, data: dict | None = None):
        self.calls.append((method.lower(), path))
        return {}

    def create_issue(
        self,
        repo: str,
        title: str,
        body: str = "",
        labels: list[str] | None = None,
    ) -> dict:
        self.created += 1
        number = 100 + self.created
        result = {"number": number, "id": 5000 + number}
        self.issues.append({
            **result,
            "title": title,
            "body": body,
            "labels": list(labels or ()),
            "state": "open",
        })
        self.calls.append(("create_issue", repo, title, tuple(labels or ())))
        return result

    def add_sub_issue(self, repo: str, parent_number: int, child_issue_id: int):
        self.calls.append(("add_sub_issue", repo, parent_number, child_issue_id))
        return {"id": 1}


def marked_issue(
    number: int,
    title: str,
    details: str,
    *,
    key: str,
    alias: str = "console",
    state: str = "open",
    labels: list[str] | None = None,
    state_reason: str = "",
) -> dict:
    identity = tur.request_identity(
        {"key": key, "title": title, "details": details},
        alias=alias,
        title=title,
        details=details,
    )
    return {
        "id": 9000 + number,
        "number": number,
        "title": title,
        "body": tur.render_request_marker(identity),
        "state": state,
        "state_reason": state_reason,
        "labels": labels or [],
    }


def legacy_issue(
    number: int,
    title: str,
    *,
    alias: str = "console",
    state: str = "open",
    completed: bool = False,
    body: str = "legacy body",
    extra_labels: list[str] | None = None,
) -> dict:
    labels = [f"target:{alias}"] if alias else []
    if completed:
        labels.append("harness:done")
    labels.extend(extra_labels or [])
    return {
        "id": 8000 + number,
        "number": number,
        "title": title,
        "body": body,
        "state": state,
        "labels": labels,
    }


BOT = tur.DEFAULT_BOT_LOGIN


def bot_comment(body: str, *, login: str = BOT, id: int = 1) -> dict:
    return {"id": id, "user": {"login": login}, "body": body}


def merged_comment(
    sha: str = "abcdef123456",
    *,
    pr: int = 77,
    repo: str = "o/core",
    extra: str = "",
    login: str = BOT,
) -> dict:
    """Bot merge summary in the live ``merge_summary_block`` shape."""
    body = (
        "## Harness: готово\n\n"
        "### Сделано\n\n"
        f"- Задача: Fix the thing\n"
        f"- PR: https://github.com/{repo}/pull/{pr} (`{sha}`)\n"
        "- Маршрут: `coder`\n"
    )
    if extra:
        body += extra
    return bot_comment(body, login=login)


def spec_comment(pr: int = 42, *, merged: bool = True) -> dict:
    """Bot SPEC note rendered by the live ``render_spec_merge_note``."""
    spec: dict = {"pr": pr}
    if merged:
        spec["merged"] = True
    else:
        spec["skipped"] = True
        spec["reason"] = "SPEC уже совпадает"
    return bot_comment(tu.render_spec_merge_note(spec))


def recreate_candidate(
    key: str = "console.create_repository",
    title: str = "[console] Another request",
    details: str = "other details",
) -> tur.RequestIdentity:
    return tur.request_identity(
        {"key": key, "title": title, "details": details},
        alias="console",
        title=title,
        details=details,
    )


def recreate_view(*issues: dict) -> tur.LedgerView:
    return tur.reconcile_request_ledger(
        list(issues), repo="o/core", alias="console",
        parent_issue=48, parent_repo="o/core",
    )


class RequestLedgerRegressionTest(unittest.TestCase):
    """The twelve audit regressions plus the real #64/#236 case."""

    def test_01_key_duplicate_blocks_even_when_title_and_details_differ(self) -> None:
        existing = marked_issue(
            10,
            "[console] First title",
            "first details",
            key="console.create_repository",
        )
        view = tur.reconcile_request_ledger(
            [existing], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        candidate = tur.request_identity(
            {"key": "console.create_repository", "title": "Another title", "details": "other"},
            alias="console",
            title="[console] Another title",
        )
        duplicate = tur.find_duplicate_request(candidate, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[1], "key")

    def test_02_normalized_title_duplicate_blocks(self) -> None:
        existing = marked_issue(
            11,
            "[console] Добавить rate limit",
            "other details",
            key="console.different",
        )
        view = tur.reconcile_request_ledger(
            [existing], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        candidate = tur.request_identity(
            {"key": "console.candidate", "title": "добавить  rate-limit", "details": "other"},
            alias="console",
            title="[console] добавить  rate-limit",
        )
        duplicate = tur.find_duplicate_request(candidate, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[1], "title")

    def test_03_details_fingerprint_duplicate_blocks(self) -> None:
        identity = tur.request_identity(
            {"key": "console.one", "title": "One", "details": "Нажать «Создать»"},
            alias="console",
            title="[console] One",
        )
        existing = marked_issue(
            12,
            "[console] Completely different title",
            "Нажать «Создать»",
            key="console.two",
        )
        # Keep the marker details fingerprint while deliberately changing the key/title.
        existing["body"] = tur.render_request_marker(
            tur.RequestIdentity(
                key="console.two",
                title="different title",
                title_sha256=tur.fingerprint("different title"),
                details_sha256=identity.details_sha256,
            )
        )
        view = tur.reconcile_request_ledger(
            [existing], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        duplicate = tur.find_duplicate_request(identity, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[1], "details")

    def test_04_genuinely_different_request_is_not_duplicate(self) -> None:
        create_repo = legacy_issue(
            64,
            "P6.2: кнопка «Создать репозиторий» через задачу харнесу",
            state="closed",
            completed=True,
        )
        manage_keys = legacy_issue(
            65,
            "P6.3: NVIDIA-ключи в UI: маска, ротация, количество",
            state="closed",
            completed=True,
        )
        view = tur.reconcile_request_ledger(
            [create_repo, manage_keys],
            repo="o/core",
            alias="console",
            parent_issue=48,
            parent_repo="o/core",
        )
        candidate = tur.request_identity(
            {
                "key": "console.create_repository",
                "title": "Реализовать кнопку «Создать репозиторий»",
                "details": "Карточка issue",
            },
            alias="console",
            title="[console] Реализовать кнопку «Создать репозиторий»",
        )
        duplicate = tur.find_duplicate_request(candidate, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[0].issue, 64)
        self.assertNotEqual(duplicate[0].issue, 65)

    def test_05_reconcile_keeps_open_request_unresolved(self) -> None:
        existing = marked_issue(
            13, "[console] Open", "details", key="console.open"
        )
        view = tur.reconcile_request_ledger(
            [existing], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        self.assertEqual([record.issue for record in view.unresolved], [13])

    def test_06_reconcile_removes_closed_done_from_unresolved(self) -> None:
        existing = marked_issue(
            14,
            "[console] Closed",
            "details",
            key="console.closed",
            state="closed",
            labels=["harness:done"],
        )
        view = tur.reconcile_request_ledger(
            [existing], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [14])

    def test_07_github_record_is_restored_without_local_state(self) -> None:
        existing = marked_issue(
            15, "[console] Restored", "details", key="console.restored"
        )
        view = tur.reconcile_request_ledger(
            [existing], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        self.assertEqual(view.unresolved[0].issue, 15)
        self.assertEqual(view.ledger_payload()["requests"][0]["issue"], 15)

    def test_08_stale_local_ledger_is_ignored_and_rebuilt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            stale = out / tur.LEDGER_FILENAME
            stale.write_text(
                json.dumps({"requests": [{"issue": 999, "key": "stale"}]}),
                encoding="utf-8",
            )
            gh = LedgerFakeGH()
            rc, summary = self._run_main(gh, out)
            self.assertEqual(rc, 0)
            rebuilt = json.loads(stale.read_text(encoding="utf-8"))
            self.assertNotIn(999, [item["issue"] for item in rebuilt["requests"]])
            self.assertTrue(summary["ledger"]["reconciled"])

    def test_09_api_error_fail_closed_does_not_drop_review(self) -> None:
        gh = LedgerFakeGH()

        def failing(repo: str, *, state: str = "all") -> list[dict]:
            raise RuntimeError("api down")

        gh.get_issues = failing  # type: ignore[method-assign]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc, summary = self._run_main(gh, out)
            self.assertEqual(rc, 0)
            self.assertEqual(gh.created, 0)
            self.assertTrue(summary["queued"][0]["create_blocked"])
            self.assertFalse(summary["ledger"]["reconciled"])
            self.assertTrue(any(call[0] == "get_comments" for call in gh.calls))

    def test_empty_issue_list_is_valid_reconciled_ledger(self) -> None:
        view = tur.reconcile_request_ledger(
            [], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual(view.comparable, [])
        payload = view.ledger_payload()
        self.assertTrue(payload["reconciled"])
        self.assertEqual(payload["requests"], [])

    def test_empty_issue_list_still_allows_create(self) -> None:
        gh = LedgerFakeGH()
        with tempfile.TemporaryDirectory() as tmp:
            rc, summary = self._run_main(gh, Path(tmp))
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 1)
        self.assertFalse(summary["queued"][0]["create_blocked"])
        self.assertTrue(summary["ledger"]["reconciled"])

    def test_invalid_json_marker_falls_back_to_legacy_identity(self) -> None:
        issue = legacy_issue(30, "[console] Legacy invalid marker")
        issue["body"] = f"{tur.REQUEST_MARKER} {{not valid json}} -->"
        self.assertIsNone(tur.parse_request_marker(issue["body"]))
        identity, legacy = tur.identity_from_issue(issue, alias="console")
        self.assertTrue(legacy)
        self.assertEqual(
            identity.title,
            tur.normalize_title(issue["title"], alias="console"),
        )
        self.assertEqual(identity.title_sha256, tur.fingerprint(identity.title))

    def test_missing_required_marker_fields_are_ignored(self) -> None:
        bodies = (
            (
                "key_only",
                f'{tur.REQUEST_MARKER} {{"key": "console.only"}} -->',
            ),
            (
                "list_payload",
                f'{tur.REQUEST_MARKER} ["console.list"] -->',
            ),
            (
                "empty_key",
                f'{tur.REQUEST_MARKER} {{"key": "", "title": "x", '
                '"title_sha256": "sha256:a", "details_sha256": "sha256:b"}} -->',
            ),
        )
        for name, body in bodies:
            with self.subTest(case=name):
                self.assertIsNone(tur.parse_request_marker(body))
        # Ignored markers fall back to the legacy identity, not a crash.
        issue = legacy_issue(31, "[console] Missing fields")
        issue["body"] = bodies[2][1]
        _, legacy = tur.identity_from_issue(issue, alias="console")
        self.assertTrue(legacy)

    def test_corrupt_local_ledger_file_is_rebuilt(self) -> None:
        gh = LedgerFakeGH()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / tur.LEDGER_FILENAME).write_text(
                "{ not json !!!", encoding="utf-8"
            )
            rc, summary = self._run_main(gh, out)
            rebuilt = json.loads(
                (out / tur.LEDGER_FILENAME).read_text(encoding="utf-8")
            )
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 1)
        self.assertTrue(summary["ledger"]["reconciled"])
        self.assertEqual([item["issue"] for item in rebuilt["requests"]], [101])

    def test_http_error_from_get_issues_fails_closed(self) -> None:
        gh = LedgerFakeGH()
        error = urllib.error.HTTPError(
            "https://api.github.com/repos/o/core/issues?state=all",
            503,
            "Service Unavailable",
            hdrs=None,
            fp=io.BytesIO(b"{}"),
        )

        def failing(repo: str, *, state: str = "all") -> list[dict]:
            raise error

        gh.get_issues = failing  # type: ignore[method-assign]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc, summary = self._run_main(gh, out)
            ledger = json.loads(
                (out / tur.LEDGER_FILENAME).read_text(encoding="utf-8")
            )
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 0)
        self.assertTrue(summary["queued"][0]["create_blocked"])
        self.assertFalse(summary["ledger"]["reconciled"])
        self.assertFalse(ledger["reconciled"])
        self.assertIn("HTTPError", ledger["error"])

    def test_create_issue_follows_get_issues_listing(self) -> None:
        gh = LedgerFakeGH()
        with tempfile.TemporaryDirectory() as tmp:
            rc, _ = self._run_main(gh, Path(tmp))
        self.assertEqual(rc, 0)
        kinds = [call[0] for call in gh.calls]
        self.assertIn("get_issues", kinds)
        self.assertIn("create_issue", kinds)
        self.assertLess(kinds.index("get_issues"), kinds.index("create_issue"))

    def test_created_issue_carries_marker_before_local_ledger_append(self) -> None:
        gh = LedgerFakeGH()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc, _ = self._run_main(gh, out)
            ledger = json.loads(
                (out / tur.LEDGER_FILENAME).read_text(encoding="utf-8")
            )
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 1)
        marker = tur.parse_request_marker(gh.issues[0]["body"])
        self.assertIsNotNone(marker)
        self.assertEqual(marker.key, "console.create_repository")
        self.assertEqual(ledger["requests"][0]["issue"], 101)
        self.assertEqual(ledger["requests"][0]["key"], "console.create_repository")

    def test_10_two_sequential_runs_do_not_duplicate(self) -> None:
        gh = LedgerFakeGH()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc1, first = self._run_main(gh, out)
            rc2, second = self._run_main(gh, out)
        self.assertEqual((rc1, rc2), (0, 0))
        self.assertEqual(gh.created, 1)
        self.assertFalse(first["queued"][0]["duplicate"])
        self.assertTrue(second["queued"][0]["duplicate"])
        self.assertEqual(second["queued"][0]["number"], 101)

    def test_11_closed_legacy_issue_is_witness_not_unresolved(self) -> None:
        existing = legacy_issue(
            64,
            "P6.2: кнопка «Создать репозиторий» через задачу харнесу",
            state="closed",
            completed=True,
        )
        view = tur.reconcile_request_ledger(
            [existing], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        self.assertEqual(view.unresolved, [])
        self.assertTrue(view.comparable[0].resolved)
        self.assertTrue(view.comparable[0].completed)
        self.assertFalse(view.comparable[0].rejected)
        self.assertTrue(view.comparable[0].legacy)

    def test_12_unresolved_ledger_has_no_body_or_transcript(self) -> None:
        existing = marked_issue(
            16,
            "[console] Compact",
            "secret details must not be copied",
            key="console.compact",
        )
        view = tur.reconcile_request_ledger(
            [existing], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        payload = json.dumps(view.ledger_payload(), ensure_ascii=False)
        self.assertNotIn("secret details must not be copied", payload)
        self.assertNotIn('"body"', payload)
        self.assertNotIn("transcript", payload)
        self.assertLess(len(payload), 1000)

    def test_dry_run_duplicate_is_reported_without_any_github_write(self) -> None:
        existing = marked_issue(
            10,
            "[console] First title",
            "first details",
            key="console.create_repository",
        )
        gh = LedgerFakeGH([existing])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc, summary = self._run_main(gh, out, dry_run=True)
            dedup = json.loads((out / tur.DEDUP_FILENAME).read_text(encoding="utf-8"))
            ledger = json.loads(
                (out / tur.LEDGER_FILENAME).read_text(encoding="utf-8")
            )
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 0)
        self.assertFalse(any(
            call[0] in {"create_issue", "comment", "add_sub_issue"}
            for call in gh.calls
        ))
        self.assertFalse(any(
            call[0] in {"post", "patch", "put", "delete"}
            for call in gh.calls
        ))
        self.assertTrue(summary["queued"][0]["duplicate"])
        self.assertEqual(summary["queued"][0]["duplicate_of"], "o/core#10")
        self.assertFalse(summary["queued"][0]["would_create"])
        self.assertTrue(dedup["dry_run"])
        self.assertTrue(dedup["reconciled"])
        self.assertEqual(dedup["version"], 2)
        self.assertEqual(dedup["retries"], [])
        self.assertEqual(dedup["duplicates"], [{
            "key": "console.create_repository",
            "reason": "open_key",
            "match": "key",
            "witness_class": "open",
            "duplicate_of": "o/core#10",
            "also": [],
            "state": "open",
            "state_reason": "",
            "completed": False,
            "url": "https://github.com/o/core/issues/10",
            "retry": False,
        }])
        self.assertEqual([item["issue"] for item in ledger["requests"]], [10])

    def test_dry_run_reconciliation_error_never_falls_back_to_a_write(self) -> None:
        gh = LedgerFakeGH()

        def failing(repo: str, *, state: str = "all") -> list[dict]:
            raise RuntimeError("api down")

        gh.get_issues = failing  # type: ignore[method-assign]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc, summary = self._run_main(gh, out, dry_run=True)
            dedup = json.loads((out / tur.DEDUP_FILENAME).read_text(encoding="utf-8"))
            ledger = json.loads(
                (out / tur.LEDGER_FILENAME).read_text(encoding="utf-8")
            )
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 0)
        self.assertFalse(any(
            call[0] in {"create_issue", "comment", "add_sub_issue"}
            for call in gh.calls
        ))
        self.assertFalse(any(
            call[0] in {"post", "patch", "put", "delete"}
            for call in gh.calls
        ))
        self.assertFalse(dedup["reconciled"])
        self.assertEqual(dedup["duplicates"], [])
        self.assertIn("api down", dedup["error"])
        self.assertEqual(ledger["requests"], [])
        self.assertTrue(summary["queued"][0]["create_blocked"])

    def test_normal_duplicate_result_is_available_to_daily_artifact(self) -> None:
        existing = marked_issue(
            18,
            "[console] Existing",
            "same details",
            key="console.create_repository",
        )
        gh = LedgerFakeGH([existing])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc, summary = self._run_main(gh, out)
            dedup = json.loads((out / tur.DEDUP_FILENAME).read_text(encoding="utf-8"))
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 0)
        self.assertFalse(dedup["dry_run"])
        self.assertEqual(dedup["retries"], [])
        self.assertEqual(dedup["duplicates"], [{
            "key": "console.create_repository",
            "reason": "open_key",
            "match": "key",
            "witness_class": "open",
            "duplicate_of": "o/core#18",
            "also": [],
            "state": "open",
            "state_reason": "",
            "completed": False,
            "url": "https://github.com/o/core/issues/18",
            "retry": False,
        }])
        self.assertEqual(summary["queued"][0]["duplicate_of"], "o/core#18")

    def test_legacy_details_section_can_supply_a_details_fingerprint(self) -> None:
        existing = legacy_issue(
            23,
            "[console] Completely different title",
            body="## Что сделать\n\nНажать «Создать»\n\n## Done when\n\n- [ ] done",
        )
        view = tur.reconcile_request_ledger(
            [existing], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        candidate = tur.request_identity(
            {"title": "[console] Another title", "details": "нажать «создать»"},
            alias="console",
            title="[console] Another title",
        )
        duplicate = tur.find_duplicate_request(candidate, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[1], "details")

    def test_empty_details_fingerprint_is_not_a_duplicate(self) -> None:
        existing = marked_issue(
            19,
            "[console] Existing",
            "",
            key="console.existing",
        )
        view = tur.reconcile_request_ledger(
            [existing], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        candidate = tur.request_identity(
            {"key": "console.candidate", "title": "[console] Candidate", "details": ""},
            alias="console",
            title="[console] Candidate",
        )
        self.assertIsNone(tur.find_duplicate_request(candidate, view.comparable))

    def test_identity_details_hash_covers_text_beyond_max_text_chars(self) -> None:
        # Identity hashes must see the whole text: semantic helpers clip to
        # MAX_TEXT_CHARS, but a tail difference past that limit still has to
        # produce different fingerprints and never a duplicate.
        prefix = "x" * tur.MAX_TEXT_CHARS
        first = tur.request_identity(
            {"key": "console.first", "title": "First", "details": prefix + "AAAA"},
            alias="console",
            title="[console] First",
        )
        second = tur.request_identity(
            {"key": "console.second", "title": "Second", "details": prefix + "BBBB"},
            alias="console",
            title="[console] Second",
        )
        self.assertNotEqual(first.details_sha256, second.details_sha256)
        self.assertNotEqual(
            tur.fingerprint(prefix + "AAAA"),
            tur.fingerprint(prefix + "BBBB"),
        )
        record = tur.RequestRecord(
            repo="o/core",
            issue=1,
            parent=0,
            identity=first,
            state="open",
            completed=False,
            legacy=False,
            source={},
        )
        self.assertIsNone(tur.find_duplicate_request(second, [record]))
        # The semantic fingerprint still bounds its own excerpts.
        semantic = _semantic_fp("huge", prefix + "AAAA")
        self.assertLessEqual(len(semantic.tokens), tur.MAX_TOKENS)

    def test_real_64_vs_236_legacy_titles_match(self) -> None:
        issue_64 = legacy_issue(
            64,
            "P6.2: кнопка «Создать репозиторий» через задачу харнесу",
            state="closed",
            completed=True,
        )
        candidate_236 = tur.request_identity(
            {
                "key": "console.create_repository",
                "title": "Реализовать кнопку «Создать репозиторий» на карточке ишью",
                "details": "Добавить действие на карточке issue",
            },
            alias="console",
            title="[console] Реализовать кнопку «Создать репозиторий» на карточке ишью",
        )
        view = tur.reconcile_request_ledger(
            [issue_64], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        duplicate = tur.find_duplicate_request(candidate_236, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[0].issue, 64)
        self.assertEqual(duplicate[1], "legacy_key")

    def test_legacy_create_repository_variants_match(self) -> None:
        issue_64 = legacy_issue(
            64,
            "P6.2: кнопка «Создать репозиторий» через задачу харнесу",
            state="closed",
            completed=True,
        )
        view = tur.reconcile_request_ledger(
            [issue_64], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        for title in (
            "Добавить кнопку создания репозитория",
            "Создать репозиторий из интерфейса",
            "Реализовать кнопку «Создать репозиторий» на карточке ишью",
        ):
            with self.subTest(title=title):
                candidate = tur.request_identity(
                    {"title": title, "details": "details"},
                    alias="console",
                    title=f"[console] {title}",
                )
                duplicate = tur.find_duplicate_request(candidate, view.comparable)
                self.assertIsNotNone(duplicate)
                self.assertEqual(duplicate[0].issue, 64)

    def test_65_keys_is_not_duplicate_of_64(self) -> None:
        issue_64 = legacy_issue(
            64,
            "P6.2: кнопка «Создать репозиторий» через задачу харнесу",
            state="closed",
            completed=True,
        )
        issue_65 = legacy_issue(
            65,
            "P6.3: NVIDIA-ключи в UI: маска, ротация, количество",
            state="closed",
            completed=True,
        )
        view = tur.reconcile_request_ledger(
            [issue_64, issue_65], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        keys = tur.request_identity(
            {"title": "Управлять NVIDIA-ключами", "details": "mask rotate count"},
            alias="console",
            title="[console] Управлять NVIDIA-ключами",
        )
        duplicate = tur.find_duplicate_request(keys, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[0].issue, 65)
        self.assertNotEqual(duplicate[0].issue, 64)

    def test_legacy_scope_requires_target_label_and_matching_optional_parent(self) -> None:
        unrelated = legacy_issue(20, "Unrelated console request", alias="")
        wrong_parent = legacy_issue(
            21,
            "Old console request",
            alias="console",
            body="Родитель: o/core#999",
        )
        eligible = legacy_issue(22, "Old console request", alias="console")
        view = tur.reconcile_request_ledger(
            [unrelated, wrong_parent, eligible],
            repo="o/core",
            alias="console",
            parent_issue=48,
            parent_repo="o/core",
        )
        self.assertEqual([record.issue for record in view.unresolved], [22])

    def test_empty_alias_scope_excludes_foreign_marked_record(self) -> None:
        # T17 alias-часть (§2.7): пустой alias не матчит чужой scope. Marked
        # без alias включается только при точном parent-маркере текущего
        # прогона; без маркера — только пустой key-scope.
        foreign = marked_issue(
            31, "[other] Foreign", "foreign details",
            key="otherproj.create_repository", alias="otherproj",
        )
        wrong_parent = marked_issue(
            34, "[other] Wrong parent", "wrong details",
            key="otherproj.manage_keys", alias="otherproj",
        )
        wrong_parent["body"] += "\nРодитель: o/core#999\n"
        same_parent = marked_issue(
            32, "[other] Same parent", "same details",
            key="otherproj.create_repository", alias="otherproj",
        )
        same_parent["body"] += "\nРодитель: o/core#48\n"
        scopeless = marked_issue(
            33, "Scopeless", "scopeless details",
            key="create_repository", alias="",
        )
        view = tur.reconcile_request_ledger(
            [foreign, wrong_parent, same_parent, scopeless],
            repo="o/core", alias="", parent_issue=48, parent_repo="o/core",
        )
        self.assertEqual([record.issue for record in view.unresolved], [32, 33])
        self.assertEqual([record.issue for record in view.comparable], [32, 33])

    def test_legacy_parent_umbrella_without_parent_marker_is_not_a_request(self) -> None:
        # Real shape: harness-core#25 carries target:fain and no parent
        # marker, so legacy scope used to adopt the umbrella itself as an
        # unresolved request and let its title/details suppress real tasks.
        parent = legacy_issue(
            25,
            "[fain] Проект fain: создать репозиторий и ключи",
            alias="fain",
            body="## Что сделать\n\nСоздать репозиторий и настроить ключи\n\n## Done when\n\n- [ ] done",
        )
        self.assertFalse(
            tur.legacy_in_scope(
                parent, alias="fain", parent_issue=25, parent_repo="o/core", repo="o/core"
            )
        )
        self.assertFalse(
            tur.legacy_in_scope(
                parent, alias="fain", parent_issue=25, parent_repo="o/core"
            )
        )
        view = tur.reconcile_request_ledger(
            [parent], repo="o/core", alias="fain", parent_issue=25, parent_repo="o/core"
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual(view.comparable, [])
        candidate = tur.request_identity(
            {
                "title": "[fain] Проект fain: создать репозиторий и ключи",
                "details": "Создать репозиторий и настроить ключи",
            },
            alias="fain",
            title="[fain] Проект fain: создать репозиторий и ключи",
        )
        self.assertIsNone(tur.find_duplicate_request(candidate, view.comparable))

    def test_legacy_harness_project_umbrella_is_not_a_request(self) -> None:
        umbrella = legacy_issue(
            26,
            "[fain] Проект fain: создать репозиторий и ключи",
            alias="fain",
            body="## Что сделать\n\nСоздать репозиторий и настроить ключи",
            extra_labels=["harness:project"],
        )
        closed_umbrella = legacy_issue(
            27,
            "[fain] Закрытый проектный зонтик",
            alias="fain",
            state="closed",
            completed=True,
            extra_labels=["harness:project"],
        )
        self.assertFalse(
            tur.legacy_in_scope(
                umbrella, alias="fain", parent_issue=25, parent_repo="o/core", repo="o/core"
            )
        )
        capitalized = legacy_issue(28, "[fain] Umbrella", alias="fain")
        capitalized["labels"] = [{"name": "target:fain"}, {"name": "Harness:Project"}]
        self.assertFalse(
            tur.legacy_in_scope(
                capitalized, alias="fain", parent_issue=25, parent_repo="o/core", repo="o/core"
            )
        )
        view = tur.reconcile_request_ledger(
            [umbrella, closed_umbrella],
            repo="o/core",
            alias="fain",
            parent_issue=25,
            parent_repo="o/core",
        )
        # A project card is not a request, not even a completed witness.
        self.assertEqual(view.unresolved, [])
        self.assertEqual(view.comparable, [])
        candidate = tur.request_identity(
            {
                "title": "[fain] Проект fain: создать репозиторий и ключи",
                "details": "Создать репозиторий и настроить ключи",
            },
            alias="fain",
            title="[fain] Проект fain: создать репозиторий и ключи",
        )
        self.assertIsNone(tur.find_duplicate_request(candidate, view.comparable))

    def test_parent_exclusion_preserves_child_and_completed_64_witness(self) -> None:
        parent = legacy_issue(
            25,
            "[fain] Проект fain: создать репозиторий и ключи",
            alias="fain",
            body="## Что сделать\n\nСоздать репозиторий и настроить ключи",
        )
        child = legacy_issue(
            70,
            "[fain] Настоящий дочерний запрос",
            alias="fain",
            body="Родитель: o/core#25\n\n## Что сделать\n\nchild details",
        )
        witness_64 = legacy_issue(
            64,
            "P6.2: кнопка «Создать репозиторий» через задачу харнесу",
            alias="fain",
            state="closed",
            completed=True,
        )
        view = tur.reconcile_request_ledger(
            [parent, child, witness_64],
            repo="o/core",
            alias="fain",
            parent_issue=25,
            parent_repo="o/core",
        )
        self.assertEqual([record.issue for record in view.unresolved], [70])
        self.assertEqual([record.issue for record in view.comparable], [70, 64])
        self.assertTrue(view.comparable[1].completed)

        # Regression #64/#236: the completed witness still matches by key.
        candidate_236 = tur.request_identity(
            {
                "key": "fain.create_repository",
                "title": "Реализовать кнопку «Создать репозиторий» на карточке ишью",
                "details": "Добавить действие на карточке issue",
            },
            alias="fain",
            title="[fain] Реализовать кнопку «Создать репозиторий» на карточке ишью",
        )
        duplicate = tur.find_duplicate_request(candidate_236, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[0].issue, 64)
        self.assertEqual(duplicate[1], "legacy_key")

        # A candidate shaped like the umbrella resolves to #64 by key,
        # never to the excluded parent #25 by title/details.
        parent_candidate = tur.request_identity(
            {
                "title": "[fain] Проект fain: создать репозиторий и ключи",
                "details": "Создать репозиторий и настроить ключи",
            },
            alias="fain",
            title="[fain] Проект fain: создать репозиторий и ключи",
        )
        duplicate = tur.find_duplicate_request(parent_candidate, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[0].issue, 64)
        self.assertEqual(duplicate[1], "legacy_key")

    def test_legacy_same_number_in_other_repo_is_not_the_parent(self) -> None:
        issue = legacy_issue(25, "[fain] Реальный запрос в другом репо", alias="fain")
        self.assertTrue(
            tur.legacy_in_scope(
                issue, alias="fain", parent_issue=25, parent_repo="o/other", repo="o/core"
            )
        )
        view = tur.reconcile_request_ledger(
            [issue], repo="o/core", alias="fain", parent_issue=25, parent_repo="o/other"
        )
        self.assertEqual([record.issue for record in view.unresolved], [25])

    def test_explicit_canonical_key_is_not_rewritten_by_title_semantics(self) -> None:
        identity = tur.request_identity(
            {
                "key": "console.repository_settings",
                "title": "Добавить репозиторий в список",
                "details": "details",
            },
            alias="console",
            title="[console] Добавить репозиторий в список",
        )
        self.assertEqual(identity.key, "console.repository_settings")

    def test_unbounded_model_key_is_compacted(self) -> None:
        identity = tur.request_identity(
            {"key": "console." + "x" * 200, "title": "Short", "details": "details"},
            alias="console",
            title="[console] Short",
        )
        self.assertLessEqual(len(identity.key), tur.MAX_CANONICAL_KEY_LENGTH)
        self.assertTrue(identity.key.startswith("console.request_"))

    def test_marker_round_trip_and_compact_identity(self) -> None:
        identity = tur.request_identity(
            {"key": "console.create_repository", "title": "Create", "details": "Do it"},
            alias="console",
            title="[console] Create",
        )
        marker = tur.render_request_marker(identity)
        self.assertEqual(tur.parse_request_marker(marker), identity)
        self.assertLess(len(marker), 400)
        self.assertNotIn("Do it", marker)

    def test_closed_not_planned_request_is_a_resolved_witness(self) -> None:
        rejected = marked_issue(
            244, "[console] Rejected", "old details",
            key="console.create_repository", state="closed",
            state_reason="not_planned",
        )
        view = tur.reconcile_request_ledger(
            [rejected], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [244])
        record = view.comparable[0]
        self.assertTrue(record.resolved)
        self.assertFalse(record.completed)
        self.assertTrue(record.rejected)
        self.assertEqual(record.state, "closed")
        self.assertEqual(record.state_reason, "not_planned")
        self.assertEqual(view.duplicates, [])
        self.assertEqual(view.retries, [])

    def test_closed_not_planned_same_key_blocks_create(self) -> None:
        rejected = marked_issue(
            244, "[console] Rejected", "old details",
            key="console.create_repository", state="closed",
            state_reason="not_planned",
        )
        gh = LedgerFakeGH([rejected])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc, summary = self._run_main(gh, out)
            dedup = json.loads(
                (out / tur.DEDUP_FILENAME).read_text(encoding="utf-8")
            )
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 0)
        entry = summary["queued"][0]
        # T74 (T40-b): closed-unresolved больше не подавляется молча.
        self.assertTrue(entry["create_blocked"])
        self.assertEqual(entry["create_blocked_reason"], tur.UNRESOLVED_CLOSED_REASON)
        self.assertTrue(entry["recreate_guard"])
        self.assertFalse(entry["duplicate"])
        self.assertEqual(entry["duplicate_of"], "o/core#244")
        self.assertTrue(entry["resolved"])
        self.assertFalse(entry["completed"])
        self.assertEqual(entry["state"], "closed")
        self.assertEqual(entry["state_reason"], "not_planned")
        # Key alone matches (different title/details): the v3 tier reason in
        # the artifact is closed_rejected, match stays "key", and the guard
        # adds its own disposition reason.
        self.assertEqual(len(dedup["duplicates"]), 1)
        artifact = dedup["duplicates"][0]
        self.assertEqual(artifact["key"], "console.create_repository")
        self.assertEqual(artifact["reason"], "closed_rejected")
        self.assertEqual(artifact["match"], "key")
        self.assertEqual(artifact["witness_class"], "closed_rejected")
        self.assertEqual(artifact["duplicate_of"], "o/core#244")
        self.assertEqual(artifact["also"], [])
        self.assertEqual(artifact["state"], "closed")
        self.assertEqual(artifact["state_reason"], "not_planned")
        self.assertFalse(artifact["completed"])
        self.assertEqual(artifact["url"], "https://github.com/o/core/issues/244")
        self.assertFalse(artifact["retry"])
        self.assertTrue(artifact["recreate_guard"])
        self.assertTrue(artifact["escalation"])
        self.assertEqual(
            artifact["disposition_reason"], tur.UNRESOLVED_CLOSED_REASON
        )
        self.assertEqual(dedup["recreate_guard"], {"blocked": 1, "escalated": 1})
        self.assertEqual(dedup["verified_resolved"], 0)
        self.assertEqual(dedup["retries"], [])

    def test_closed_witness_with_other_key_does_not_block(self) -> None:
        closed_other = marked_issue(
            245, "[console] Other", "other details",
            key="console.other_request", state="closed",
        )
        gh = LedgerFakeGH([closed_other])
        with tempfile.TemporaryDirectory() as tmp:
            rc, summary = self._run_main(gh, Path(tmp))
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 1)
        self.assertFalse(summary["queued"][0]["duplicate"])

    def test_closed_request_with_retry_label_allows_create(self) -> None:
        retry = marked_issue(
            244, "[console] Rejected", "old details",
            key="console.create_repository", state="closed",
            labels=["harness:retry"],
            state_reason="not_planned",
        )
        view = tur.reconcile_request_ledger(
            [retry], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual(view.comparable, [])
        self.assertEqual([record.issue for record in view.retries], [244])
        self.assertTrue(view.retries[0].retry)
        self.assertTrue(view.retries[0].retry_event)
        self.assertEqual(tur.retry_entry(view.retries[0]), {
            "key": "console.create_repository",
            "issue": 244,
            "url": "https://github.com/o/core/issues/244",
            "reason": "harness:retry",
        })
        gh = LedgerFakeGH([retry])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc, summary = self._run_main(gh, out)
            dedup = json.loads(
                (out / tur.DEDUP_FILENAME).read_text(encoding="utf-8")
            )
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 1)
        self.assertFalse(summary["queued"][0]["duplicate"])
        # The closed retry event is visible in retries[], never a witness.
        self.assertEqual(dedup["duplicates"], [])
        self.assertEqual(dedup["retries"], [{
            "key": "console.create_repository",
            "issue": 244,
            "url": "https://github.com/o/core/issues/244",
            "reason": "harness:retry",
        }])
        self.assertEqual(summary["dedup"]["retries"], dedup["retries"])

    def test_reopened_request_is_unresolved_and_blocks_create(self) -> None:
        reopened = marked_issue(
            244, "[console] Rejected", "old details",
            key="console.create_repository", state="open",
            state_reason="reopened",
        )
        view = tur.reconcile_request_ledger(
            [reopened], repo="o/core", alias="console",
            parent_issue=48, parent_repo="o/core",
        )
        # retry=true comes from state_reason="reopened" (not the label),
        # but the record stays an open canonical witness outside retries[].
        self.assertEqual([record.issue for record in view.unresolved], [244])
        self.assertTrue(view.unresolved[0].retry)
        self.assertFalse(view.unresolved[0].retry_event)
        self.assertEqual(view.retries, [])
        gh = LedgerFakeGH([reopened])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc, summary = self._run_main(gh, out)
            dedup = json.loads(
                (out / tur.DEDUP_FILENAME).read_text(encoding="utf-8")
            )
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 0)
        self.assertTrue(summary["queued"][0]["duplicate"])
        self.assertEqual(summary["queued"][0]["duplicate_of"], "o/core#244")
        self.assertEqual(summary["ledger"]["unresolved"], 1)
        self.assertTrue(summary["queued"][0]["retry"])
        self.assertFalse(summary["queued"][0]["resolved"])
        self.assertEqual(summary["queued"][0]["state_reason"], "reopened")
        self.assertEqual(dedup["retries"], [])
        self.assertEqual(len(dedup["duplicates"]), 1)
        self.assertEqual(dedup["duplicates"][0]["reason"], "open_key")
        self.assertTrue(dedup["duplicates"][0]["retry"])

    def test_open_duplicates_collapse_to_minimal_canonical_issue(self) -> None:
        higher = marked_issue(93, "[console] Same", "second", key="console.same")
        lower = marked_issue(92, "[console] Same", "first", key="console.same")
        # GitHub lists newest first: canonical must still be the smallest number.
        view = tur.reconcile_request_ledger(
            [higher, lower], repo="o/core", alias="console",
            parent_issue=48, parent_repo="o/core",
        )
        self.assertEqual([record.issue for record in view.unresolved], [92])
        self.assertEqual([record.issue for record in view.comparable], [92])
        self.assertEqual([record.issue for record in view.duplicates], [93])
        self.assertEqual(view.duplicates[0].duplicate_of, 92)

    def test_open_duplicate_collapse_is_reported_in_run_artifact(self) -> None:
        higher = marked_issue(
            93, "[console] Same", "second", key="console.create_repository"
        )
        lower = marked_issue(
            92, "[console] Same", "first", key="console.create_repository"
        )
        gh = LedgerFakeGH([higher, lower])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rc, summary = self._run_main(gh, out)
            ledger = json.loads(
                (out / tur.LEDGER_FILENAME).read_text(encoding="utf-8")
            )
            dedup = json.loads(
                (out / tur.DEDUP_FILENAME).read_text(encoding="utf-8")
            )
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 0)
        self.assertEqual(summary["ledger"]["unresolved"], 1)
        self.assertEqual([item["issue"] for item in ledger["requests"]], [92])
        # The collapsed open duplicate is reported (not a suppression);
        # the candidate suppression names the canonical #92 as primary.
        self.assertEqual(dedup["duplicates"], [
            {
                "key": "console.create_repository",
                "reason": "open_duplicate",
                "match": "key",
                "witness_class": "open",
                "duplicate_of": "o/core#92",
                "also": [],
                "state": "open",
                "state_reason": "",
                "completed": False,
                "url": "https://github.com/o/core/issues/93",
                "retry": False,
            },
            {
                "key": "console.create_repository",
                "reason": "open_key",
                "match": "key",
                "witness_class": "open",
                "duplicate_of": "o/core#92",
                "also": [],
                "state": "open",
                "state_reason": "",
                "completed": False,
                "url": "https://github.com/o/core/issues/92",
                "retry": False,
            },
        ])
        self.assertEqual(dedup["retries"], [])

    def test_live_shape_closed_244_and_closed_done_286_share_a_key(self) -> None:
        closed_done_286 = marked_issue(
            286, "[console] Fix lock", "new details",
            key="console.create_repository", state="closed",
            labels=["harness:done", "target:fain"],
            state_reason="completed",
        )
        closed_244 = marked_issue(
            244, "[console] Resolve deps", "old details",
            key="console.create_repository", state="closed",
            state_reason="not_planned",
        )
        view = tur.reconcile_request_ledger(
            [closed_done_286, closed_244], repo="o/core", alias="console",
            parent_issue=48, parent_repo="o/core",
        )
        # Live shape v3: #286 is closed_done (tier 2), #244 closed rejected
        # (tier 3).  Neither is unresolved; nothing is reopened/relinked.
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [286, 244])
        candidate = tur.request_identity(
            {"key": "console.create_repository", "title": "Another", "details": "other"},
            alias="console",
            title="[console] Another",
        )
        witness = tur.select_witness(candidate, view.comparable)
        self.assertIsNotNone(witness)
        self.assertEqual(witness.primary.issue, 286)
        self.assertEqual([record.issue for record in witness.also], [244])
        self.assertEqual(witness.reason, "closed_done")
        self.assertEqual(witness.match, "key")
        self.assertEqual(witness.witness_class, "closed_done")
        self.assertTrue(witness.primary.resolved)
        self.assertTrue(witness.primary.completed)
        self.assertFalse(witness.also[0].completed)
        self.assertTrue(witness.also[0].rejected)
        duplicate = tur.find_duplicate_request(candidate, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[0].issue, 286)
        self.assertEqual(duplicate[1], "key")

    def test_resolved_and_completed_are_separate(self) -> None:
        # T1: resolved is the witness predicate (any closed); completed is
        # only the done classification (closed + harness:done).
        issues = [
            marked_issue(
                300, "[console] Rejected", "d", key="console.a",
                state="closed", state_reason="not_planned",
            ),
            marked_issue(
                301, "[console] Done", "d", key="console.b",
                state="closed", labels=["harness:done"],
                state_reason="completed",
            ),
            marked_issue(
                302, "[console] Bare closed", "d", key="console.c",
                state="closed",
            ),
            marked_issue(303, "[console] Open", "d", key="console.d"),
            marked_issue(
                304, "[console] Reopened", "d", key="console.e",
                state_reason="reopened",
            ),
            marked_issue(
                305, "[console] Open retry", "d", key="console.f",
                labels=["harness:retry"],
            ),
        ]
        view = tur.reconcile_request_ledger(
            issues, repo="o/core", alias="console",
            parent_issue=48, parent_repo="o/core",
        )
        by_issue = {record.issue: record for record in view.comparable}
        self.assertEqual(
            {
                issue: (
                    record.resolved,
                    record.completed,
                    record.rejected,
                    record.retry,
                )
                for issue, record in by_issue.items()
            },
            {
                300: (True, False, True, False),
                301: (True, True, False, False),
                302: (True, False, True, False),
                303: (False, False, False, False),
                304: (False, False, False, True),
                305: (False, False, False, True),
            },
        )
        self.assertEqual(by_issue[301].state_reason, "completed")
        self.assertEqual(by_issue[300].state_reason, "not_planned")
        self.assertFalse(by_issue[304].retry_event)
        self.assertFalse(by_issue[305].retry_event)
        # No closed+harness:retry here: retries[] stays empty and the open
        # retry/reopened records remain unresolved canonical witnesses.
        self.assertEqual(view.retries, [])
        self.assertEqual(
            sorted(record.issue for record in view.unresolved), [303, 304, 305]
        )

    def test_witness_priority_open_then_closed_done_then_closed_rejected(self) -> None:
        # T6: tier priority beats issue number and listing order; the open
        # non-canonical duplicate never participates (not even in also).
        rejected = marked_issue(
            10, "[console] Rejected", "old", key="console.create_repository",
            state="closed", state_reason="not_planned",
        )
        done = marked_issue(
            20, "[console] Done", "old", key="console.create_repository",
            state="closed", labels=["harness:done"],
            state_reason="completed",
        )
        canonical = marked_issue(
            30, "[console] Open", "old", key="console.create_repository",
        )
        open_duplicate = marked_issue(
            31, "[console] Open dup", "old", key="console.create_repository",
        )
        candidate = tur.request_identity(
            {"key": "console.create_repository", "title": "Another", "details": "other"},
            alias="console", title="[console] Another",
        )
        view = tur.reconcile_request_ledger(
            [open_duplicate, done, rejected, canonical],
            repo="o/core", alias="console", parent_issue=48, parent_repo="o/core",
        )
        witness = tur.select_witness(
            candidate, list(reversed(view.comparable + view.duplicates))
        )
        self.assertIsNotNone(witness)
        self.assertEqual(witness.primary.issue, 30)
        self.assertEqual([record.issue for record in witness.also], [20, 10])
        self.assertEqual(witness.reason, "open_key")
        self.assertEqual(witness.witness_class, "open")

        view = tur.reconcile_request_ledger(
            [rejected, done], repo="o/core", alias="console",
            parent_issue=48, parent_repo="o/core",
        )
        witness = tur.select_witness(candidate, view.comparable)
        self.assertIsNotNone(witness)
        self.assertEqual(witness.primary.issue, 20)
        self.assertEqual([record.issue for record in witness.also], [10])
        self.assertEqual(witness.reason, "closed_done")
        self.assertEqual(witness.witness_class, "closed_done")

        view = tur.reconcile_request_ledger(
            [rejected], repo="o/core", alias="console",
            parent_issue=48, parent_repo="o/core",
        )
        witness = tur.select_witness(candidate, view.comparable)
        self.assertIsNotNone(witness)
        self.assertEqual(witness.primary.issue, 10)
        self.assertEqual(witness.also, [])
        self.assertEqual(witness.reason, "closed_rejected")
        self.assertEqual(witness.witness_class, "closed_rejected")

    def test_closed_rejected_suppresses_on_key_like_closed_done(self) -> None:
        # T8: the match predicate is identical for closed done and closed
        # rejected (PR#29 is not tightened); classification changes only
        # reason/witness_class.
        def view_for(issue: dict) -> tur.LedgerView:
            return tur.reconcile_request_ledger(
                [issue], repo="o/core", alias="console",
                parent_issue=48, parent_repo="o/core",
            )

        def candidate_for(key: str, title: str, details: str) -> tur.RequestIdentity:
            return tur.request_identity(
                {"key": key, "title": title, "details": details},
                alias="console", title=title,
            )

        cases = [
            (
                "rejected_key",
                marked_issue(
                    400, "[console] A", "x", key="console.create_repository",
                    state="closed", state_reason="not_planned",
                ),
                candidate_for("console.create_repository", "[console] B", "y"),
                "closed_rejected", "key",
            ),
            (
                "done_key",
                marked_issue(
                    401, "[console] A", "x", key="console.create_repository",
                    state="closed", labels=["harness:done"],
                    state_reason="completed",
                ),
                candidate_for("console.create_repository", "[console] B", "y"),
                "closed_done", "key",
            ),
            (
                "rejected_title",
                marked_issue(
                    402, "[console] Same Title", "x", key="console.other",
                    state="closed", state_reason="not_planned",
                ),
                candidate_for("console.candidate", "[console] Same Title", "y"),
                "closed_rejected", "title",
            ),
        ]
        for name, issue, candidate, reason, match in cases:
            with self.subTest(case=name):
                witness = tur.select_witness(
                    candidate, view_for(issue).comparable
                )
                self.assertIsNotNone(witness)
                self.assertEqual(witness.reason, reason)
                self.assertEqual(witness.match, match)
                self.assertEqual(witness.witness_class, reason)

        # An empty details fingerprint never produces a details match.
        empty = marked_issue(
            403, "[console] Other", "", key="console.other2",
            state="closed", state_reason="not_planned",
        )
        witness = tur.select_witness(
            candidate_for("console.candidate2", "[console] Different", ""),
            view_for(empty).comparable,
        )
        self.assertIsNone(witness)

    def test_witness_reasons_cover_open_title_open_details_and_legacy_key(self) -> None:
        # T7 (reasons reachable in this slice): open_title/open_details/legacy_key.
        def witness_for(issue: dict, candidate: tur.RequestIdentity) -> tur.Witness:
            view = tur.reconcile_request_ledger(
                [issue], repo="o/core", alias="console",
                parent_issue=48, parent_repo="o/core",
            )
            witness = tur.select_witness(candidate, view.comparable)
            self.assertIsNotNone(witness)
            return witness

        title_witness = witness_for(
            marked_issue(
                410, "[console] Rate Limit", "x", key="console.one",
            ),
            tur.request_identity(
                {"key": "console.two", "title": "[console] Rate Limit", "details": "y"},
                alias="console", title="[console] Rate Limit",
            ),
        )
        self.assertEqual(
            (title_witness.reason, title_witness.match, title_witness.witness_class),
            ("open_title", "title", "open"),
        )

        details_witness = witness_for(
            marked_issue(
                411, "[console] One", "Нажать «Создать»", key="console.one",
            ),
            tur.request_identity(
                {"key": "console.two", "title": "[console] Two", "details": "нажать «создать»"},
                alias="console", title="[console] Two",
            ),
        )
        self.assertEqual(
            (details_witness.reason, details_witness.match, details_witness.witness_class),
            ("open_details", "details", "open"),
        )

        legacy_witness = witness_for(
            legacy_issue(
                64,
                "P6.2: кнопка «Создать репозиторий» через задачу харнесу",
                state="closed",
                completed=True,
            ),
            tur.request_identity(
                {
                    "key": "console.create_repository",
                    "title": "Реализовать кнопку «Создать репозиторий»",
                    "details": "Карточка issue",
                },
                alias="console",
                title="[console] Реализовать кнопку «Создать репозиторий»",
            ),
        )
        self.assertEqual(legacy_witness.primary.issue, 64)
        self.assertEqual(
            (legacy_witness.reason, legacy_witness.match, legacy_witness.witness_class),
            ("legacy_key", "key", "closed_done"),
        )

    def test_retry_label_is_visible_and_skips_witness(self) -> None:
        # T11: only closed+harness:retry is a retry event (retries[],
        # skipped as witness even if handed to select_witness).  Open +
        # label and reopened keep retry=true as canonical open witnesses.
        candidate = tur.request_identity(
            {"key": "console.create_repository", "title": "Another", "details": "other"},
            alias="console", title="[console] Another",
        )

        closed_retry = marked_issue(
            500, "[console] Rejected", "old", key="console.create_repository",
            state="closed", labels=["harness:retry"],
            state_reason="not_planned",
        )
        view = tur.reconcile_request_ledger(
            [closed_retry], repo="o/core", alias="console",
            parent_issue=48, parent_repo="o/core",
        )
        self.assertEqual(view.comparable, [])
        self.assertEqual([record.issue for record in view.retries], [500])
        self.assertEqual(tur.retry_entry(view.retries[0]), {
            "key": "console.create_repository",
            "issue": 500,
            "url": "https://github.com/o/core/issues/500",
            "reason": "harness:retry",
        })
        self.assertIsNone(
            tur.select_witness(candidate, view.comparable + view.retries)
        )

        for name, issue in (
            (
                "open_label",
                marked_issue(
                    501, "[console] Open", "old",
                    key="console.create_repository",
                    labels=["harness:retry"],
                ),
            ),
            (
                "reopened",
                marked_issue(
                    502, "[console] Open", "old",
                    key="console.create_repository",
                    state_reason="reopened",
                ),
            ),
        ):
            with self.subTest(case=name):
                view = tur.reconcile_request_ledger(
                    [issue], repo="o/core", alias="console",
                    parent_issue=48, parent_repo="o/core",
                )
                self.assertEqual(view.retries, [])
                self.assertEqual(
                    [record.issue for record in view.unresolved],
                    [issue["number"]],
                )
                record = view.unresolved[0]
                self.assertTrue(record.retry)
                self.assertFalse(record.retry_event)
                witness = tur.select_witness(candidate, view.comparable)
                self.assertIsNotNone(witness)
                self.assertEqual(witness.primary.issue, issue["number"])
                self.assertEqual(witness.witness_class, "open")
                self.assertTrue(witness.primary.retry)
                result = tur.DuplicateResult.from_witness(
                    witness, key=candidate.key
                )
                self.assertTrue(result.as_dict()["retry"])

    def _run_main(
        self,
        gh: LedgerFakeGH,
        out: Path,
        *,
        dry_run: bool = False,
    ) -> tuple[int, dict]:
        raw = json.dumps({
            "verdict": "new_tasks",
            "aligned_with_issue": True,
            "good": [],
            "broken": [],
            "missing": [],
            "tasks": [{
                "key": "console.create_repository",
                "title": "Реализовать кнопку «Создать репозиторий» на карточке ишью",
                "details": "Добавить действие на карточке issue",
                "priority": "high",
                "from_issue": True,
            }],
        })
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tu, "GitHub", lambda token: gh))
            stack.enter_context(mock.patch.object(tu, "collect_screenshots", return_value=[]))
            stack.enter_context(mock.patch.object(tu, "fetch_url", return_value=(200, b"ok")))
            stack.enter_context(mock.patch.object(
                tu, "review_with_fallback", return_value=(raw, "model", [])
            ))
            stack.enter_context(mock.patch.dict(
                os.environ, {"NVIDIA_API_KEY": "k", "GH_TOKEN": "t"}
            ))
            output = io.StringIO()
            stack.enter_context(contextlib.redirect_stdout(output))
            args = [
                "--live-url", "https://x.test/",
                "--issue-repo", "o/core",
                "--issue", "48",
                "--out-dir", str(out),
                "--target-alias", "console",
            ]
            if dry_run:
                args.append("--dry-run")
            rc = tu.main(args)
        return rc, json.loads(output.getvalue())


    def test_closed_rejected_no_longer_silently_suppresses(self) -> None:
        # T40 regression: the v3 witness still suppresses, but a match on a
        # closed-unresolved request is now classified as a recreate-guard
        # block with escalation instead of a silent suppression.
        rejected = marked_issue(
            244, "[console] Rejected", "old details",
            key="console.create_repository", state="closed",
            state_reason="not_planned",
        )
        view = recreate_view(rejected)
        candidate = recreate_candidate()
        witness = tur.select_witness(candidate, view.comparable)
        self.assertIsNotNone(witness)
        self.assertEqual(witness.reason, "closed_rejected")
        disposition = tur.disposition_for(candidate, witness.primary)
        self.assertEqual(disposition.action, "block")
        self.assertTrue(disposition.create_blocked)
        self.assertEqual(disposition.reason, tur.UNRESOLVED_CLOSED_REASON)
        self.assertEqual(disposition.reason, "unresolved closed duplicate")
        self.assertTrue(disposition.recreate_guard)
        self.assertTrue(disposition.escalation)


class RepoRenameNormalizationTest(unittest.TestCase):
    """B T38: rename normalization of parent markers (spec §4, TC1–TC16).

    Fixtures fix live facts read from GitHub before coding (spec U1):
    ``fah-core#180``/``#182`` are closed ``harness:done`` legacy issues whose
    parent marker still names the old repository —
    ``Родитель: free-autonomy-harness/harness-core#48`` (full old name, not
    the short form) — and ``#244``/``#286`` are marked records with key
    ``fain.project.resolve_dependency_guard`` carrying the old
    (``...harness-core#25``) and the new (``...fah-core#25``) marker.
    """

    FAH_CORE = "free-autonomy-harness/fah-core"
    OLD_CORE = "free-autonomy-harness/harness-core"

    def test_tc1_real_180_182_legacy_closed_done_old_full_name_marker(self) -> None:
        # Live shape of fah-core#180/#182: legacy (no request marker), closed
        # + harness:done, parent marker with the old full repo name.  Before
        # the fix both records were dropped by the scope gate (tuple equality
        # against the current name failed) and the same requests were
        # recreated as new issues.
        issues = [
            legacy_issue(
                180,
                "[console] Добавить кнопку «Создать репозиторий» на карточку ишью",
                state="closed",
                completed=True,
                body=(
                    "Задача от тестирующего юзера (автономное ревью проекта).\n\n"
                    "Родитель: free-autonomy-harness/harness-core#48\n\n"
                    "## Что сделать\n\n"
                    "Реализовать кнопку с выбором target и полем ввода названия репо\n\n"
                    "## Done when\n\n- [ ] Кнопка создаёт репозиторий\n"
                ),
            ),
            legacy_issue(
                182,
                "[console] Реализовать GitHub OAuth вход и личную хронику",
                state="closed",
                completed=True,
                body=(
                    "Задача от тестирующего юзера (автономное ревью проекта).\n\n"
                    "Родитель: free-autonomy-harness/harness-core#48\n\n"
                    "## Что сделать\n\nРеализовать GitHub OAuth вход\n\n"
                    "## Done when\n\n- [ ] Вход работает\n"
                ),
            ),
        ]
        view = tur.reconcile_request_ledger(
            issues, repo=self.FAH_CORE, alias="console",
            parent_issue=48, parent_repo=self.FAH_CORE,
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [180, 182])
        self.assertTrue(all(record.legacy for record in view.comparable))
        self.assertEqual(
            [record.witness_class for record in view.comparable],
            ["closed_done", "closed_done"],
        )
        self.assertTrue(all(record.parent == 48 for record in view.comparable))

    def test_tc2_live_244_286_marked_shape_with_old_and_new_markers(self) -> None:
        # Live shape v3 with the real key and real parent markers: #286
        # closed_done carries the new name, #244 closed rejected still carries
        # the old name.  The witness order and C4 parent recovery (25 for both)
        # must hold; nothing becomes unresolved.
        done_286 = marked_issue(
            286,
            "[fain] Исправить блокировку package.json/package-lock.json",
            "Исправить блокировку package.json/package-lock.json",
            key="fain.project.resolve_dependency_guard",
            alias="fain", state="closed",
            labels=["harness:done", "allow-deps", "target:fain"],
            state_reason="completed",
        )
        done_286["body"] += "\nРодитель: free-autonomy-harness/fah-core#25\n"
        rejected_244 = marked_issue(
            244,
            "[fain] Разрешить проблему с зависимостями (package-lock.json)",
            "Разрешить проблему с зависимостями (package-lock.json)",
            key="fain.project.resolve_dependency_guard",
            alias="fain", state="closed",
            labels=["harness:backlog", "target:fain"],
            state_reason="not_planned",
        )
        rejected_244["body"] += "\nРодитель: free-autonomy-harness/harness-core#25\n"
        view = tur.reconcile_request_ledger(
            [done_286, rejected_244], repo=self.FAH_CORE, alias="fain",
            parent_issue=25, parent_repo=self.FAH_CORE,
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [286, 244])
        # C4 recovery on the marked record with the old-name marker.
        self.assertEqual([record.parent for record in view.comparable], [25, 25])
        candidate = tur.request_identity(
            {
                "key": "fain.project.resolve_dependency_guard",
                "title": "Совсем другой запрос",
                "details": "other",
            },
            alias="fain", title="[fain] Совсем другой запрос",
        )
        witness = tur.select_witness(candidate, view.comparable)
        self.assertIsNotNone(witness)
        self.assertEqual(witness.primary.issue, 286)
        self.assertEqual([record.issue for record in witness.also], [244])
        self.assertEqual(witness.reason, "closed_done")
        self.assertEqual(witness.match, "key")
        self.assertEqual(witness.witness_class, "closed_done")

    def test_tc3_case_insensitive_markers_and_parent_repo(self) -> None:
        issues = [
            legacy_issue(
                180, "[console] Case upper", state="closed", completed=True,
                body="Родитель: HARNESS-CORE#48",
            ),
            legacy_issue(
                182, "[console] Case mixed", state="closed", completed=True,
                body="Родитель: Harness-Core#48",
            ),
        ]
        view = tur.reconcile_request_ledger(
            issues, repo=self.FAH_CORE, alias="console",
            parent_issue=48, parent_repo="Free-Autonomy-Harness/FAH-Core",
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [180, 182])
        self.assertTrue(all(record.parent == 48 for record in view.comparable))
        candidate = tur.request_identity(
            {"key": "console.candidate", "title": "[console] Case upper", "details": "y"},
            alias="console", title="[console] Case upper",
        )
        witness = tur.select_witness(candidate, view.comparable)
        self.assertIsNotNone(witness)
        self.assertEqual(witness.primary.issue, 180)
        self.assertEqual(witness.match, "title")

    def test_tc4_transitive_chain_resolves(self) -> None:
        table = {"o/a": "o/b", "o/b": "o/c"}
        with mock.patch.dict(tur.REPO_RENAMES, table):
            self.assertEqual(tur.canonical_repo("o/a"), "o/c")
            self.assertEqual(tur.canonical_repo("o/b"), "o/c")
            issue = legacy_issue(
                70, "[fain] Child", alias="fain", state="closed", completed=True,
                body="Родитель: o/a#25",
            )
            view = tur.reconcile_request_ledger(
                [issue], repo="o/c", alias="fain",
                parent_issue=25, parent_repo="o/c",
            )
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [70])
        self.assertEqual(view.comparable[0].parent, 25)
        self.assertEqual(view.comparable[0].witness_class, "closed_done")

    def test_tc5_chain_deeper_than_max_stops_deterministically(self) -> None:
        # Seven links (n0→…→n7) exceed MAX_RENAME_DEPTH=5: the resolution
        # stops on the last resolved value, without an exception or a hang,
        # and repeated calls return the same value.
        chain = {f"o/n{index}": f"o/n{index + 1}" for index in range(7)}
        with mock.patch.dict(tur.REPO_RENAMES, chain):
            first = tur.canonical_repo("o/n0")
            for _ in range(10):
                self.assertEqual(tur.canonical_repo("o/n0"), first)
        self.assertEqual(first, "o/n5")

    def test_tc6_cycle_stops_deterministically(self) -> None:
        with mock.patch.dict(tur.REPO_RENAMES, {"o/a": "o/b", "o/b": "o/a"}):
            first_a = tur.canonical_repo("o/a")
            first_b = tur.canonical_repo("o/b")
            for _ in range(10):
                self.assertEqual(tur.canonical_repo("o/a"), first_a)
                self.assertEqual(tur.canonical_repo("o/b"), first_b)
            self.assertFalse(tur.same_repo("o/a", "o/unrelated", current="o/a"))
        # Deterministic stop on the last resolved value: back where it started.
        self.assertEqual(first_a, "o/a")
        self.assertEqual(first_b, "o/b")

    def test_tc7_unknown_rename_is_identity_and_out_of_scope(self) -> None:
        # The table only adds knowledge: an unknown name resolves to itself
        # and must never produce a false parent match.
        self.assertEqual(tur.canonical_repo("o/other"), "o/other")
        self.assertFalse(tur.same_repo("o/other", "o/core", current="o/core"))
        issue = legacy_issue(
            70, "[console] Foreign marker", alias="console",
            body="Родитель: o/other#48",
        )
        view = tur.reconcile_request_ledger(
            [issue], repo="o/core", alias="console",
            parent_issue=48, parent_repo="o/core",
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual(view.comparable, [])

    def test_tc8_empty_alias_marked_record_with_old_marker_is_in_scope(self) -> None:
        # C3 fix: with an empty alias a marked record joins the scope through
        # the run's parent marker; the old short name in the marker no longer
        # drops the record, while a foreign marker stays excluded.
        included = marked_issue(
            35, "[console] Old marker", "details",
            key="create_repository", alias="",
        )
        included["body"] += "\nРодитель: harness-core#48\n"
        foreign = marked_issue(
            36, "[console] Foreign marker", "details",
            key="otherproj.manage_keys", alias="",
        )
        foreign["body"] += "\nРодитель: o/core#999\n"
        view = tur.reconcile_request_ledger(
            [included, foreign], repo=self.FAH_CORE, alias="",
            parent_issue=48, parent_repo=self.FAH_CORE,
        )
        self.assertEqual([record.issue for record in view.comparable], [35])
        self.assertEqual([record.issue for record in view.unresolved], [35])
        self.assertEqual(view.comparable[0].parent, 48)

    def test_tc9_legacy_64_without_marker_still_witness_after_rename(self) -> None:
        # #64 is a separate legacy form: closed done, no parent marker,
        # target:<alias> only; rename normalization must not touch it.
        issue_64 = legacy_issue(
            64,
            "P6.2: кнопка «Создать репозиторий» через задачу харнесу",
            state="closed",
            completed=True,
        )
        view = tur.reconcile_request_ledger(
            [issue_64], repo=self.FAH_CORE, alias="console",
            parent_issue=48, parent_repo=self.FAH_CORE,
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [64])
        self.assertEqual(view.comparable[0].parent, 0)
        candidate_236 = tur.request_identity(
            {
                "key": "console.create_repository",
                "title": "Реализовать кнопку «Создать репозиторий» на карточке ишью",
                "details": "Добавить действие на карточке issue",
            },
            alias="console",
            title="[console] Реализовать кнопку «Создать репозиторий» на карточке ишью",
        )
        duplicate = tur.find_duplicate_request(candidate_236, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[0].issue, 64)
        self.assertEqual(duplicate[1], "legacy_key")

    def test_tc10_closed_rejected_with_old_marker_stays_rejected_witness(self) -> None:
        # Rename normalization never "fixes" a status: a closed rejected
        # record with the old marker stays resolved+not completed, suppresses
        # as closed_rejected, and is not reopened or recreated.
        rejected = marked_issue(
            244,
            "[fain] Разрешить проблему с зависимостями (package-lock.json)",
            "Разрешить проблему с зависимостями",
            key="fain.project.resolve_dependency_guard",
            alias="fain", state="closed",
            labels=["harness:backlog", "target:fain"],
            state_reason="not_planned",
        )
        rejected["body"] += "\nРодитель: free-autonomy-harness/harness-core#25\n"
        view = tur.reconcile_request_ledger(
            [rejected], repo=self.FAH_CORE, alias="fain",
            parent_issue=25, parent_repo=self.FAH_CORE,
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [244])
        record = view.comparable[0]
        self.assertEqual(record.state, "closed")
        self.assertEqual(record.state_reason, "not_planned")
        self.assertTrue(record.resolved)
        self.assertFalse(record.completed)
        self.assertTrue(record.rejected)
        self.assertEqual(record.witness_class, "closed_rejected")
        self.assertEqual(record.parent, 25)
        self.assertEqual(view.retries, [])
        candidate = tur.request_identity(
            {
                "key": "fain.project.resolve_dependency_guard",
                "title": "Другой запрос",
                "details": "x",
            },
            alias="fain", title="[fain] Другой запрос",
        )
        witness = tur.select_witness(candidate, view.comparable)
        self.assertIsNotNone(witness)
        self.assertEqual(witness.reason, "closed_rejected")
        self.assertEqual(witness.match, "key")
        self.assertEqual(witness.witness_class, "closed_rejected")

    def test_tc11_record_parent_recovered_from_old_short_marker(self) -> None:
        # C4 fix: the parent link is restored in the data (was 0 before).
        issue = legacy_issue(
            180,
            "[console] Добавить кнопку «Создать репозиторий» на карточку ишью",
            state="closed",
            completed=True,
            body="Задача от тестирующего юзера.\n\nРодитель: harness-core#48",
        )
        view = tur.reconcile_request_ledger(
            [issue], repo=self.FAH_CORE, alias="console",
            parent_issue=48, parent_repo=self.FAH_CORE,
        )
        record = view.comparable[0]
        self.assertEqual(record.parent, 48)
        entry = record.ledger_entry()
        self.assertEqual(entry["parent"], 48)
        self.assertEqual(entry["repo"], self.FAH_CORE)
        self.assertEqual(entry["issue"], 180)

    def test_tc12_cross_repo_same_number_is_not_the_parent(self) -> None:
        # The rename table must not map unrelated repositories.
        self.assertEqual(tur.canonical_repo("o/other"), "o/other")
        self.assertFalse(tur.same_repo("o/other", "o/core", current="o/core"))
        # Existing test_15 semantic: a same-numbered issue listed from
        # another repo is not the parent umbrella and stays in scope.
        issue = legacy_issue(48, "[fain] Реальный запрос в другом репо", alias="fain")
        self.assertTrue(
            tur.legacy_in_scope(
                issue, alias="fain", parent_issue=48,
                parent_repo="o/core", repo="o/other",
            )
        )
        view = tur.reconcile_request_ledger(
            [issue], repo="o/other", alias="fain",
            parent_issue=48, parent_repo="o/core",
        )
        self.assertEqual([record.issue for record in view.unresolved], [48])
        self.assertEqual(view.unresolved[0].parent, 0)
        # A marker naming the other repo's same number is not a parent match:
        # the record is out of scope and no parent is attributed.
        marker_issue = legacy_issue(
            70, "[fain] Маркер чужого репо", alias="fain",
            body="Родитель: o/other#48",
        )
        self.assertFalse(
            tur.legacy_in_scope(
                marker_issue, alias="fain", parent_issue=48,
                parent_repo="o/core", repo="o/core",
            )
        )
        view = tur.reconcile_request_ledger(
            [marker_issue], repo="o/core", alias="fain",
            parent_issue=48, parent_repo="o/core",
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual(view.comparable, [])

    def test_tc13_parent_repo_in_other_case_and_full_form(self) -> None:
        # C1–C4 comparisons survive a differently-cased parent_repo; no case
        # surprises in the exclusion or the parent recovery.
        issue = legacy_issue(
            180,
            "[console] Добавить кнопку «Создать репозиторий» на карточку ишью",
            state="closed",
            completed=True,
            body="Родитель: free-autonomy-harness/harness-core#48",
        )
        view = tur.reconcile_request_ledger(
            [issue], repo=self.FAH_CORE, alias="console",
            parent_issue=48, parent_repo="FREE-AUTONOMY-HARNESS/FAH-CORE",
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [180])
        self.assertEqual(view.comparable[0].parent, 48)
        self.assertEqual(view.comparable[0].witness_class, "closed_done")

    def test_tc14_marked_non_legacy_with_old_marker_no_alias_scope_regressions(
        self,
    ) -> None:
        # §2.7 with an empty alias: a non-legacy marked record joins via the
        # rename-normalized parent marker, a scopeless key stays in, a
        # foreign key-scope without a marker stays out.
        old_marker = marked_issue(
            40, "[fain] Old marker", "details",
            key="fain.project.resolve_dependency_guard", alias="",
        )
        old_marker["body"] += "\nРодитель: free-autonomy-harness/harness-core#25\n"
        scopeless = marked_issue(41, "Scopeless", "details", key="manage_keys", alias="")
        foreign = marked_issue(
            42, "[other] Foreign", "details",
            key="otherproj.create_repository", alias="",
        )
        view = tur.reconcile_request_ledger(
            [old_marker, scopeless, foreign], repo=self.FAH_CORE, alias="",
            parent_issue=25, parent_repo=self.FAH_CORE,
        )
        self.assertEqual([record.issue for record in view.comparable], [40, 41])
        self.assertTrue(all(not record.legacy for record in view.comparable))
        self.assertEqual(view.comparable[0].parent, 25)
        self.assertEqual([record.issue for record in view.unresolved], [40, 41])

    def test_tc15_duplicate_result_v2_shape_against_old_marker_witness(self) -> None:
        # T38 adds no fields to the dedup artifact: suppressing against a
        # closed_done witness carrying the old marker yields exactly the v2
        # field set with the same values as before.
        witness_issue = marked_issue(
            286, "[fain] Fix lock", "new details",
            key="fain.project.resolve_dependency_guard",
            alias="fain", state="closed",
            labels=["harness:done", "target:fain"],
            state_reason="completed",
        )
        witness_issue["body"] += "\nРодитель: free-autonomy-harness/harness-core#25\n"
        view = tur.reconcile_request_ledger(
            [witness_issue], repo=self.FAH_CORE, alias="fain",
            parent_issue=25, parent_repo=self.FAH_CORE,
        )
        candidate = tur.request_identity(
            {
                "key": "fain.project.resolve_dependency_guard",
                "title": "Другой запрос",
                "details": "x",
            },
            alias="fain", title="[fain] Другой запрос",
        )
        witness = tur.select_witness(candidate, view.comparable)
        self.assertIsNotNone(witness)
        result = tur.DuplicateResult.from_witness(witness, key=candidate.key)
        self.assertEqual(list(result.as_dict()), [
            "key", "reason", "match", "witness_class", "duplicate_of",
            "also", "state", "state_reason", "completed", "url", "retry",
        ])
        self.assertEqual(result.as_dict(), {
            "key": "fain.project.resolve_dependency_guard",
            "reason": "closed_done",
            "match": "key",
            "witness_class": "closed_done",
            "duplicate_of": "free-autonomy-harness/fah-core#286",
            "also": [],
            "state": "closed",
            "state_reason": "completed",
            "completed": True,
            "url": "https://github.com/free-autonomy-harness/fah-core/issues/286",
            "retry": False,
        })

    def test_tc16_canonical_repo_is_deterministic_and_pure(self) -> None:
        # 100 repeated calls on the TC4–TC6 inputs (plus real-table entries)
        # give byte-identical results; the function mutates no state.
        snapshot = dict(tur.REPO_RENAMES)
        table = {
            **{f"o/n{index}": f"o/n{index + 1}" for index in range(7)},
            "o/a": "o/b",
            "o/b": "o/c",
            "o/c1": "o/c2",
            "o/c2": "o/c1",
        }
        inputs = [
            "o/a", "o/n0", "o/c1", "o/c2",
            "harness-core", "FREE-AUTONOMY-HARNESS/HARNESS-CORE", "", "   ",
        ]
        with mock.patch.dict(tur.REPO_RENAMES, table):
            expected = {
                value: tur.canonical_repo(value, current=self.FAH_CORE)
                for value in inputs
            }
            for _ in range(100):
                for value in inputs:
                    self.assertEqual(
                        tur.canonical_repo(value, current=self.FAH_CORE),
                        expected[value],
                    )
                self.assertTrue(
                    tur.same_repo("harness-core", self.FAH_CORE, current=self.FAH_CORE)
                )
                self.assertFalse(
                    tur.same_repo("o/other", self.FAH_CORE, current=self.FAH_CORE)
                )
        self.assertEqual(tur.REPO_RENAMES, snapshot)
        self.assertEqual(expected["o/a"], "o/c")
        self.assertEqual(expected["o/n0"], "o/n5")
        self.assertEqual(expected["o/c1"], "o/c1")
        self.assertEqual(expected["harness-core"], self.FAH_CORE)
        self.assertEqual(expected["FREE-AUTONOMY-HARNESS/HARNESS-CORE"], self.FAH_CORE)
        self.assertEqual(expected[""], "")
        self.assertEqual(expected["   "], "")


class RepoRenameTableValidationTest(unittest.TestCase):
    """T84: REPO_RENAMES is validated data, not trusted data."""

    def test_live_table_has_no_problems(self) -> None:
        self.assertEqual(tur.validate_repo_renames(), [])

    def test_empty_key_and_value_are_reported(self) -> None:
        self.assertEqual(
            tur.validate_repo_renames({"": "o/a", "o/b": ""}),
            ["empty rename key", "empty rename value: o/b"],
        )

    def test_malformed_names_are_reported(self) -> None:
        problems = tur.validate_repo_renames(
            {"o a": "o/c", "o/d": "o/e/f", "o/g": "/h"}
        )
        self.assertEqual(
            len([item for item in problems if item.startswith("malformed")]), 3
        )

    def test_all_dots_segment_is_rejected(self) -> None:
        # review69 follow-up: "..." matches the character class but is never
        # a repository name; pin the extra segment check in _valid_repo_name.
        self.assertFalse(tur._valid_repo_name("..."))
        self.assertFalse(tur._valid_repo_name("o/..."))
        self.assertTrue(tur._valid_repo_name("o/.github"))
        self.assertEqual(
            tur.validate_repo_renames({"o/a": "..."}),
            ["malformed rename name: 'o/a' -> '...'"],
        )

    def test_self_rename_is_reported_case_insensitively(self) -> None:
        self.assertEqual(
            tur.validate_repo_renames({"o/a": "O/A"}), ["self rename: o/a"]
        )

    def test_duplicate_key_after_casefold_is_reported(self) -> None:
        self.assertEqual(
            tur.validate_repo_renames({"o/a": "o/b", "O/A": "o/c"}),
            ["duplicate rename key: o/a"],
        )

    def test_cycle_is_reported_once_deterministically(self) -> None:
        table = {"o/b": "o/a", "o/a": "o/b"}
        expected = ["rename cycle: o/a -> o/b -> o/a"]
        for _ in range(10):
            self.assertEqual(tur.validate_repo_renames(table), expected)

    def test_long_cycle_is_deterministic_in_resolver(self) -> None:
        cycle = {f"o/n{index}": f"o/n{(index + 1) % 7}" for index in range(7)}
        problems = tur.validate_repo_renames(cycle)
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith("rename cycle: o/n0 ->"))
        with mock.patch.dict(tur.REPO_RENAMES, cycle):
            first = tur.canonical_repo("o/n0")
            for _ in range(10):
                self.assertEqual(tur.canonical_repo("o/n0"), first)
        # Seven links exceed MAX_RENAME_DEPTH=5: deterministic stop, no hang.
        self.assertEqual(first, "o/n5")

    def test_valid_chain_has_no_problems(self) -> None:
        self.assertEqual(
            tur.validate_repo_renames({"o/a": "o/b", "o/b": "o/c"}), []
        )

    def test_empty_and_self_values_resolve_to_identity(self) -> None:
        # Even invalid data patched in at runtime must not produce the
        # partial "<org>/" artifact or a case-only rewrite.
        with mock.patch.dict(tur.REPO_RENAMES, {"o/a": "", "o/b": "O/B"}):
            self.assertEqual(tur.canonical_repo("o/a"), "o/a")
            self.assertEqual(tur.canonical_repo("o/b"), "o/b")

    def test_whitespace_and_case_are_normalized(self) -> None:
        self.assertEqual(
            tur.validate_repo_renames({" Harness-Core ": " fah-core "}), []
        )

    def test_falsy_names_are_treated_as_empty(self) -> None:
        # T38 nit closure: TC16 pinned only ""/"   " for str(name or "").
        for value in (None, 0, False, "", "   "):
            self.assertEqual(tur.canonical_repo(value), "")
            self.assertFalse(tur.same_repo(value, "o/core", current="o/core"))

    def test_canonical_key_falsy_is_empty(self) -> None:
        # review69 follow-up: canonical_repo pre-normalizes, so only a direct
        # call pins the str(name or "") guard of _canonical_repo_key itself.
        for value in (None, 0, False, "", "   "):
            self.assertEqual(tur._canonical_repo_key(value), "")
        self.assertEqual(
            tur._canonical_repo_key(" Harness-Core "), "harness-core"
        )


class NumberCoercionTest(unittest.TestCase):
    """T84: one fail-closed int() helper for issue/parent numbers."""

    def test_int_or_matrix(self) -> None:
        self.assertEqual(tur._int_or(None), 0)
        self.assertEqual(tur._int_or("x"), 0)
        self.assertEqual(tur._int_or(0), 0)
        self.assertEqual(tur._int_or(-5), 0)
        self.assertEqual(tur._int_or(True), 0)
        self.assertEqual(tur._int_or(2.5), 0)
        self.assertEqual(tur._int_or(float("inf")), 0)
        self.assertEqual(tur._int_or("42"), 42)
        self.assertEqual(tur._int_or(42), 42)
        self.assertEqual(tur._int_or(" 7 "), 7)
        self.assertEqual(tur._int_or("x", 9), 9)

    def test_issue_parent_huge_number_marker_is_fail_closed(self) -> None:
        # int() has a digit limit: an untrusted body must not raise.
        marker = "Родитель: o/core#" + "9" * 5000
        self.assertEqual(tur.issue_parent(marker), ("o/core", 0))

    def test_legacy_in_scope_survives_invalid_numbers(self) -> None:
        self.assertFalse(
            tur.legacy_in_scope(
                {"number": "x", "body": ""},
                alias="",
                parent_issue="y",  # type: ignore[arg-type]
                parent_repo="o/core",
                repo="o/core",
            )
        )
        self.assertFalse(
            tur.legacy_in_scope(
                {"number": 49, "body": "Родитель: o/core#" + "9" * 5000},
                alias="",
                parent_issue=48,
                parent_repo="o/core",
                repo="o/core",
            )
        )

    def test_legacy_in_scope_zero_parent_never_matches_garbage_marker(self) -> None:
        # parent_issue=0 is "no parent constraint": a huge marker whose
        # number overflows int() coerces to ("o/core", 0) and must not be
        # accepted as matching "parent 0" (with or without an alias).
        garbage = {
            "number": 49,
            "body": "Родитель: o/core#" + "9" * 5000,
            "labels": [{"name": "target:console"}],
        }
        self.assertFalse(
            tur.legacy_in_scope(
                garbage, alias="", parent_issue=0, parent_repo="o/core", repo="o/core"
            )
        )
        self.assertFalse(
            tur.legacy_in_scope(
                garbage,
                alias="console",
                parent_issue=0,
                parent_repo="o/core",
                repo="o/core",
            )
        )
        # Positive control: a well-formed marker still matches its parent.
        self.assertTrue(
            tur.legacy_in_scope(
                {"number": 50, "body": "Родитель: o/core#48"},
                alias="",
                parent_issue=48,
                parent_repo="o/core",
                repo="o/core",
            )
        )

    def test_reconcile_skips_non_positive_issue_numbers(self) -> None:
        valid = marked_issue(
            48, "[console] Valid", "details",
            key="console.create_repository", alias="console",
        )
        issues = [
            {"number": "x"}, {"number": None}, {"number": -1},
            {"number": 0}, valid,
        ]
        view = tur.reconcile_request_ledger(
            issues, repo="o/core", alias="console"
        )
        self.assertEqual([record.issue for record in view.comparable], [48])

    def test_reconcile_string_parent_issue_is_symmetric(self) -> None:
        # The legacy path coerces parent_issue, the marked-record path used
        # to compare it raw: "48" != 48 dropped an in-scope record.
        issue = marked_issue(
            35, "[console] Old marker", "details",
            key="create_repository", alias="",
        )
        issue["body"] += "\nРодитель: o/core#48\n"
        view = tur.reconcile_request_ledger(
            [issue], repo="o/core", alias="",
            parent_issue="48",  # type: ignore[arg-type]
            parent_repo="o/core",
        )
        self.assertEqual([record.issue for record in view.comparable], [35])
        self.assertEqual(view.comparable[0].parent, 48)

    def test_append_created_request_invalid_number_returns_none(self) -> None:
        view = tur.LedgerView(repo="o/core", unresolved=[], comparable=[])
        identity = tur.request_identity(
            {"key": "console.create_repository", "title": "t", "details": "d"},
            alias="console", title="[console] t",
        )
        for bad in (
            {"number": "x"}, {"number": 0}, {"number": -3},
            {"number": None}, {},
        ):
            self.assertIsNone(tur.append_created_request(view, bad, identity))
        record = tur.append_created_request(
            view, {"number": 51}, identity,
            parent_issue="x",  # type: ignore[arg-type]
        )
        self.assertIsNotNone(record)
        self.assertEqual(record.issue, 51)
        self.assertEqual(record.parent, 0)


class RecreateGuardTest(unittest.TestCase):
    """B T40: repeated findings must prove the fix before a recreate.

    Canon: ``TESTUSER_DEDUP_SPEC`` §2.3 matrix and §4 TC1–TC16; UVA-4.
    ``resolved := closed and harness:done and verified_fix != ""``: a done
    label without a live artifact behaves as unresolved (block + escalate),
    never as a silent suppression.  GitHub is a fake, no network.
    """

    def classify(
        self,
        *issues: dict,
        comments_by_ref: dict | None = None,
        candidate: tur.RequestIdentity | None = None,
    ) -> tuple[tur.Witness | None, tur.Disposition]:
        view = recreate_view(*issues)
        return tur.select_witness_with_disposition(
            candidate or recreate_candidate(),
            view.comparable + view.retries,
            comments_by_ref=comments_by_ref,
        )

    def test_tc1_new_finding_allows_create(self) -> None:
        witness, disposition = self.classify()
        self.assertIsNone(witness)
        self.assertEqual(disposition.action, "allow")
        self.assertFalse(disposition.recreate_guard)
        self.assertFalse(disposition.escalation)

    def test_tc2_open_duplicate_suppresses_without_guard(self) -> None:
        issue = marked_issue(
            18, "[console] Existing", "same", key="console.create_repository"
        )
        witness, disposition = self.classify(issue)
        self.assertIsNotNone(witness)
        self.assertEqual(witness.witness_class, "open")
        self.assertEqual(disposition.action, "suppress")
        self.assertEqual(disposition.reason, "open_key")
        self.assertFalse(disposition.recreate_guard)
        self.assertFalse(disposition.escalation)

    def test_tc3_closed_unresolved_blocks_create(self) -> None:
        issue = marked_issue(
            244, "[console] Rejected", "old",
            key="console.create_repository", state="closed",
            state_reason="not_planned",
        )
        witness, disposition = self.classify(issue)
        self.assertEqual(witness.primary.issue, 244)
        self.assertEqual(disposition.action, "block")
        self.assertTrue(disposition.create_blocked)
        self.assertEqual(disposition.reason, tur.UNRESOLVED_CLOSED_REASON)
        self.assertTrue(disposition.recreate_guard)
        self.assertTrue(disposition.escalation)
        result = tur.DuplicateResult.from_witness(
            witness, key="console.create_repository", disposition=disposition
        )
        data = result.as_dict()
        self.assertTrue(data["recreate_guard"])
        self.assertTrue(data["escalation"])
        self.assertNotIn("verified_fix", data)

    def test_tc4_closed_resolved_with_merge_sha_allows_regression(self) -> None:
        issue = marked_issue(
            286, "[console] Done", "old",
            key="console.create_repository", state="closed",
            labels=["harness:done"], state_reason="completed",
        )
        witness, disposition = self.classify(
            issue, comments_by_ref={"o/core#286": [merged_comment()]}
        )
        self.assertEqual(disposition.action, "allow_regress")
        self.assertEqual(disposition.verified_fix, "o/core@abcdef123456")
        self.assertEqual(disposition.verified_kind, "merge_sha")
        self.assertFalse(disposition.recreate_guard)
        self.assertFalse(disposition.escalation)
        data = tur.DuplicateResult.from_witness(
            witness, key="console.create_repository", disposition=disposition
        ).as_dict()
        self.assertEqual(data["verified_fix"], "o/core@abcdef123456")
        self.assertEqual(data["verified_kind"], "merge_sha")
        self.assertNotIn("recreate_guard", data)

    def test_tc5_done_label_without_live_proof_blocks(self) -> None:
        issue = marked_issue(
            286, "[console] Done", "old",
            key="console.create_repository", state="closed",
            labels=["harness:done"], state_reason="completed",
        )
        _, disposition = self.classify(issue, comments_by_ref={"o/core#286": []})
        self.assertEqual(disposition.action, "block")
        self.assertEqual(disposition.verified_fix, "")
        self.assertTrue(disposition.recreate_guard)
        self.assertTrue(disposition.escalation)

    def test_tc6_done_label_with_only_user_comments_blocks(self) -> None:
        issue = marked_issue(
            286, "[console] Done", "old",
            key="console.create_repository", state="closed",
            labels=["harness:done"], state_reason="completed",
        )
        _, disposition = self.classify(
            issue, comments_by_ref={"o/core#286": [
                bot_comment(
                    "## Harness: готово\n- PR: https://github.com/o/core/pull/9 "
                    "(`abcdef123456`)",
                    login="bob",
                )
            ]}
        )
        self.assertEqual(disposition.action, "block")
        self.assertEqual(disposition.verified_fix, "")

    def test_tc7_spec_acceptance_allows_regression(self) -> None:
        issue = marked_issue(
            287, "[console] Done", "old",
            key="console.create_repository", state="closed",
            labels=["harness:done"], state_reason="completed",
        )
        _, disposition = self.classify(
            issue, comments_by_ref={"o/core#287": [spec_comment(42)]}
        )
        self.assertEqual(disposition.action, "allow_regress")
        self.assertEqual(disposition.verified_kind, "spec_accepted")
        self.assertEqual(disposition.verified_fix, "o/core#42 (spec merged)")

    def test_tc8_stale_or_unfetched_witness_fails_closed(self) -> None:
        issue = marked_issue(
            286, "[console] Done", "old",
            key="console.create_repository", state="closed",
            labels=["harness:done"], state_reason="completed",
        )
        # No entry at all (fetch never happened) and an explicit failed fetch.
        for comments_by_ref in ({}, {"o/core#286": None}):
            _, disposition = self.classify(
                issue, comments_by_ref=comments_by_ref
            )
            self.assertEqual(disposition.action, "block")
            self.assertTrue(disposition.recreate_guard)
            self.assertTrue(disposition.escalation)

    def test_tc9_conflicting_evidence_blocks_with_both_refs(self) -> None:
        done = marked_issue(
            286, "[console] Done", "old",
            key="console.create_repository", state="closed",
            labels=["harness:done"], state_reason="completed",
        )
        rejected = marked_issue(
            244, "[console] Rejected", "old",
            key="console.create_repository", state="closed",
            state_reason="not_planned",
        )
        witness, disposition = self.classify(
            done, rejected, comments_by_ref={"o/core#286": [merged_comment()]}
        )
        self.assertEqual(witness.primary.issue, 286)
        self.assertEqual([record.issue for record in witness.also], [244])
        self.assertEqual(disposition.action, "block")
        self.assertTrue(disposition.recreate_guard)
        self.assertTrue(disposition.escalation)
        data = tur.DuplicateResult.from_witness(
            witness, key="console.create_repository", disposition=disposition
        ).as_dict()
        refs = {data["duplicate_of"], *data["also"]}
        self.assertEqual(refs, {"o/core#286", "o/core#244"})

    def test_tc10_repeated_run_is_byte_identical(self) -> None:
        issue = marked_issue(
            244, "[console] Rejected", "old",
            key="console.create_repository", state="closed",
            state_reason="not_planned",
        )
        witness, disposition = self.classify(issue)
        result = tur.DuplicateResult.from_witness(
            witness, key="console.create_repository", disposition=disposition
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / tur.DEDUP_FILENAME
            payloads = []
            for _ in range(2):
                tur.write_duplicate_results(
                    path, [result],
                    repo="o/core", dry_run=True, reconciled=True,
                )
                payloads.append(path.read_bytes())
        self.assertEqual(payloads[0], payloads[1])
        payload = json.loads(payloads[0])
        self.assertEqual(payload["version"], 2)
        self.assertEqual(payload["recreate_guard"], {"blocked": 1, "escalated": 1})
        self.assertEqual(payload["verified_resolved"], 0)

    def test_tc11_cap_block_does_not_increment_recreate_guard(self) -> None:
        guard = tur.DuplicateResult(
            key="console.create_repository", reason="closed_rejected",
            duplicate_of="o/core#244", recreate_guard=True, escalation=True,
        )
        # A task dropped by the T37 cap is not a recreate-guard event: only
        # results carrying recreate_guard are counted, while the guard
        # classification of an over-cap task is still present in the artifact.
        cap_blocked = tur.DuplicateResult(
            key="console.other", reason="task cap reached",
            duplicate_of="o/core#245",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / tur.DEDUP_FILENAME
            tur.write_duplicate_results(
                path, [guard, cap_blocked],
                repo="o/core", dry_run=False, reconciled=True,
                counts={"tasks_created": 0, "create_blocked": 1},
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["recreate_guard"], {"blocked": 1, "escalated": 1})
        self.assertEqual(payload["counts"], {"tasks_created": 0, "create_blocked": 1})

    def test_tc12_guard_artifact_has_no_secret_or_body(self) -> None:
        issue = marked_issue(
            286, "[console] Done", "old",
            key="console.create_repository", state="closed",
            labels=["harness:done"], state_reason="completed",
        )
        comments = [
            merged_comment(extra="\nghp_SUPERSECRETTOKEN should never leak\n"),
            bot_comment("тело issue и transcript не копируются"),
        ]
        witness, disposition = self.classify(
            issue, comments_by_ref={"o/core#286": comments}
        )
        rendered = json.dumps(
            tur.DuplicateResult.from_witness(
                witness, key="console.create_repository", disposition=disposition
            ).as_dict(),
            ensure_ascii=False,
        )
        self.assertNotIn("ghp_SUPERSECRETTOKEN", rendered)
        self.assertNotIn("transcript", rendered)
        self.assertNotIn('"body"', rendered)
        self.assertEqual(disposition.evidence, ())

    def test_tc13_no_target_mutation_surface(self) -> None:
        import inspect

        params = list(
            inspect.signature(tur.select_witness_with_disposition).parameters
        )
        self.assertEqual(
            params, ["candidate", "records", "comments_by_ref", "bot_login"]
        )
        source = Path(tur.__file__).read_text(encoding="utf-8")
        for forbidden in (
            "import requests", "import urllib", "import subprocess",
            "import http.client",
        ):
            self.assertNotIn(forbidden, source)

    def test_tc14_retry_event_is_not_witness_nor_guard(self) -> None:
        retry = marked_issue(
            244, "[console] Rejected", "old",
            key="console.create_repository", state="closed",
            labels=["harness:retry"], state_reason="not_planned",
        )
        view = recreate_view(retry)
        self.assertEqual([record.issue for record in view.retries], [244])
        witness, disposition = tur.select_witness_with_disposition(
            recreate_candidate(), view.comparable + view.retries
        )
        self.assertIsNone(witness)
        self.assertEqual(disposition.action, "allow")
        self.assertFalse(disposition.recreate_guard)
        direct = tur.disposition_for(recreate_candidate(), view.retries[0])
        self.assertEqual(direct.action, "allow")
        self.assertEqual(direct.reason, "retry")

    def test_tc15_legacy_inferred_key_closed_unresolved_blocks(self) -> None:
        legacy = legacy_issue(
            64,
            "P6.2: кнопка «Создать репозиторий» через задачу харнесу",
            state="closed",
        )
        witness, disposition = self.classify(legacy)
        self.assertEqual(witness.reason, "legacy_key")
        self.assertEqual(witness.primary.issue, 64)
        self.assertEqual(disposition.action, "block")
        self.assertTrue(disposition.recreate_guard)
        self.assertTrue(disposition.escalation)

    def test_tc16_verified_fix_parser_accepts_only_live_bot_proof(self) -> None:
        # Merge SHA from the bot merge summary.
        self.assertEqual(
            tur.extract_verified_fix([merged_comment("deadbeef1234")]),
            ("o/core@deadbeef1234", "merge_sha"),
        )
        # SPEC acceptance from the real rendered note.
        self.assertEqual(
            tur.extract_verified_fix([spec_comment(42)], repo="o/core"),
            ("o/core#42 (spec merged)", "spec_accepted"),
        )
        # User comments, arbitrary bot comments, short fake SHAs and a
        # done-level note without a PR line are not proof.
        for comments in (
            [merged_comment(login="alice")],
            [bot_comment("- PR: https://github.com/o/core/pull/77 (`abcdef123456`)")],
            [merged_comment("abc123")],
            [bot_comment("## Harness: готово\n\nМаршрут: `coder`")],
            [spec_comment(42, merged=False)],
            [bot_comment("## SPEC: снимок требований передан в проект\n- PR: #42")],
        ):
            self.assertEqual(tur.extract_verified_fix(comments), ("", ""))

    def test_tc17_pr_url_number_is_not_merge_sha(self) -> None:
        # N1: the PR number in the URL can itself be a 7-char hex token; only
        # the backticked token on the merge line is a merge SHA.
        url = "https://github.com/o/core/pull/1234567"
        self.assertEqual(
            tur.extract_verified_fix([
                bot_comment(f"## Harness: готово\n\n- PR: {url}\n- Маршрут: `coder`")
            ]),
            ("", ""),
        )
        # With a real backticked SHA the URL number must not win.
        self.assertEqual(
            tur.extract_verified_fix([
                bot_comment(
                    f"## Harness: готово\n\n- PR: {url} (`abcdef123456`)\n"
                )
            ]),
            ("o/core@abcdef123456", "merge_sha"),
        )
        # A bare hex token outside backticks is never a merge SHA.
        self.assertEqual(
            tur.extract_verified_fix([
                bot_comment(
                    "## Harness: готово\n\n- PR: "
                    f"{url} commit deadbeef1234\n"
                )
            ]),
            ("", ""),
        )

    def test_tc18_disposition_reason_reaches_artifact(self) -> None:
        # N2: the guard reason is not the witness tier reason and must be
        # preserved in the artifact entry.
        rejected = marked_issue(
            244, "[console] Rejected", "old",
            key="console.create_repository", state="closed",
            state_reason="not_planned",
        )
        witness, disposition = self.classify(rejected)
        data = tur.DuplicateResult.from_witness(
            witness, key="console.create_repository", disposition=disposition
        ).as_dict()
        self.assertEqual(data["reason"], "closed_rejected")
        self.assertEqual(
            data["disposition_reason"], tur.UNRESOLVED_CLOSED_REASON
        )
        # A resolved witness keeps its own guard reason.
        done = marked_issue(
            286, "[console] Done", "old",
            key="console.create_repository", state="closed",
            labels=["harness:done"], state_reason="completed",
        )
        witness, disposition = self.classify(
            done, comments_by_ref={"o/core#286": [merged_comment()]}
        )
        data = tur.DuplicateResult.from_witness(
            witness, key="console.create_repository", disposition=disposition
        ).as_dict()
        self.assertEqual(data["disposition_reason"], "verified_fix")
        # The v3 suppress path adds nothing new.
        open_issue = marked_issue(
            18, "[console] Existing", "same", key="console.create_repository"
        )
        witness, disposition = self.classify(open_issue)
        data = tur.DuplicateResult.from_witness(
            witness, key="console.create_repository", disposition=disposition
        ).as_dict()
        self.assertNotIn("disposition_reason", data)

    def test_tc19_block_evidence_names_the_checks(self) -> None:
        # N3: evidence is filled only on the block path, briefly and without
        # any free text from GitHub.
        rejected = marked_issue(
            244, "[console] Rejected", "old",
            key="console.create_repository", state="closed",
            state_reason="not_planned",
        )
        _, disposition = self.classify(rejected)
        self.assertEqual(
            disposition.evidence,
            ({"ref": "o/core#244", "done": "no", "proof": "closed_without_done"},),
        )
        done = marked_issue(
            286, "[console] Done", "old",
            key="console.create_repository", state="closed",
            labels=["harness:done"], state_reason="completed",
        )
        # Comments fetched, but no live proof.
        _, disposition = self.classify(done, comments_by_ref={"o/core#286": []})
        self.assertEqual(
            disposition.evidence,
            ({"ref": "o/core#286", "done": "yes", "proof": "done_without_live_proof"},),
        )
        # Comments never fetched (fail-closed).
        for comments_by_ref in ({}, {"o/core#286": None}):
            _, disposition = self.classify(done, comments_by_ref=comments_by_ref)
            self.assertEqual(
                disposition.evidence,
                ({"ref": "o/core#286", "done": "yes", "proof": "comments_not_fetched"},),
            )
        # Conflicting group: only the witness that actually blocks is named,
        # and the evidence reaches the artifact through from_witness.
        witness, disposition = self.classify(
            done, rejected, comments_by_ref={"o/core#286": [merged_comment()]}
        )
        self.assertEqual(disposition.action, "block")
        self.assertEqual([item["ref"] for item in disposition.evidence], ["o/core#244"])
        data = tur.DuplicateResult.from_witness(
            witness, key="console.create_repository", disposition=disposition
        ).as_dict()
        self.assertEqual(data["evidence"], [disposition.evidence[0]])

    def test_tc20_closed_without_done_never_carries_verified_fix(self) -> None:
        # T56 п.2 / §2.3: closed without harness:done is unresolved even when
        # a bot merge comment with a backticked SHA sits right next to it.
        rejected = marked_issue(
            244, "[console] Rejected", "old",
            key="console.create_repository", state="closed",
            state_reason="not_planned",
        )
        witness, disposition = self.classify(
            rejected, comments_by_ref={"o/core#244": [merged_comment()]}
        )
        self.assertEqual(disposition.action, "block")
        self.assertEqual(disposition.reason, tur.UNRESOLVED_CLOSED_REASON)
        self.assertTrue(disposition.recreate_guard)
        self.assertTrue(disposition.escalation)
        self.assertEqual(disposition.verified_fix, "")
        self.assertEqual(disposition.verified_kind, "")
        data = tur.DuplicateResult.from_witness(
            witness, key="console.create_repository", disposition=disposition
        ).as_dict()
        self.assertNotIn("verified_fix", data)
        self.assertNotIn("verified_kind", data)
        self.assertEqual(
            data["evidence"],
            [{"ref": "o/core#244", "done": "no", "proof": "closed_without_done"}],
        )

    def test_tc21_open_retry_stays_v3_witness_without_guard(self) -> None:
        # §1.4/§2.3: only closed+harness:retry is a retry event. An open
        # record carrying the label (or reopened) stays a canonical witness:
        # v3 suppress, recreate-guard not engaged.
        for state_reason in ("reopened", ""):
            issue = marked_issue(
                18, "[console] Existing", "same",
                key="console.create_repository", labels=["harness:retry"],
                state_reason=state_reason,
            )
            view = recreate_view(issue)
            self.assertEqual(view.retries, [])
            witness, disposition = tur.select_witness_with_disposition(
                recreate_candidate(), view.comparable + view.retries
            )
            self.assertIsNotNone(witness)
            self.assertEqual(witness.witness_class, "open")
            self.assertEqual(disposition.action, "suppress")
            self.assertFalse(disposition.recreate_guard)
            self.assertFalse(disposition.escalation)
        # Closed+harness:retry is the retry event: not a witness, no guard.
        retry = marked_issue(
            244, "[console] Rejected", "old",
            key="console.create_repository", state="closed",
            labels=["harness:retry"], state_reason="not_planned",
        )
        view = recreate_view(retry)
        self.assertEqual([record.issue for record in view.retries], [244])
        witness, disposition = tur.select_witness_with_disposition(
            recreate_candidate(), view.comparable + view.retries
        )
        self.assertIsNone(witness)
        self.assertEqual(disposition.action, "allow")
        self.assertFalse(disposition.recreate_guard)

    def test_tc22_prose_hex_is_not_a_merge_sha(self) -> None:
        # T56 п.1: only the backticked token of the merge line counts; a
        # hex-like word in prose (no PR line) is never a merge SHA.
        self.assertEqual(
            tur.extract_verified_fix([
                bot_comment(
                    "## Harness: готово\n\nКоммит `deadbeef1234` влит в main."
                )
            ]),
            ("", ""),
        )


class GitHubPaginationTest(unittest.TestCase):
    def test_state_all_is_paginated(self) -> None:
        calls: list[str] = []

        class Response:
            def __init__(self, payload: object) -> None:
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *exc: object) -> bool:
                return False

            def read(self) -> bytes:
                return json.dumps(self.payload).encode("utf-8")

        def fake_urlopen(req, timeout=60):
            calls.append(req.full_url)
            page = 2 if "page=2" in req.full_url else 1
            payload = [{"number": index} for index in range(100)] if page == 1 else [{"number": 100}]
            return Response(payload)

        gh = tu.GitHub("t")
        with mock.patch.object(tu.urllib.request, "urlopen", fake_urlopen):
            issues = gh.get_issues("o/core", state="all")
        self.assertEqual(len(issues), 101)
        self.assertEqual(len(calls), 2)
        self.assertIn("state=all", calls[0])
        self.assertIn("per_page=100", calls[0])
        self.assertIn("page=1", calls[0])
        self.assertIn("page=2", calls[1])

    def test_non_list_issues_response_is_an_error(self) -> None:
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc: object) -> bool:
                return False

            def read(self) -> bytes:
                return b"{}"

        gh = tu.GitHub("t")
        with mock.patch.object(tu.urllib.request, "urlopen", lambda *a, **k: Response()):
            with self.assertRaises(RuntimeError):
                gh.get_issues("o/core", state="all")


class WorkflowContractTest(unittest.TestCase):
    def test_test_user_serializes_per_project_issue_without_cancel(self) -> None:
        # Per parent/project (issue_repo+issue), NOT per repository: runs for
        # the same parent cannot interleave ledger rebuild and create, while
        # different projects (console/fain/manual dispatches sharing one
        # issue_repo) run in parallel instead of one repo-wide slot silently
        # cancelling the pending run on a third dispatch.  Exact parsed
        # equality (not a substring check) so a repo-only group cannot creep
        # back as a prefix of the per-issue group.
        text = (ROOT / ".github/workflows/test-user.yml").read_text(encoding="utf-8")
        doc = yaml.safe_load(text)
        concurrency = doc["concurrency"]
        self.assertEqual(
            concurrency["group"],
            "work-test-user-${{ inputs.issue_repo || format('{0}/fah-core', github.repository_owner) }}-${{ inputs.issue }}",
        )
        self.assertIs(concurrency["cancel-in-progress"], False)
        self.assertIn("out/", text)
        self.assertIn("test-user-ledger.json", text)

    def test_test_user_issue_repo_default_is_fah_core(self) -> None:
        text = (ROOT / ".github/workflows/test-user.yml").read_text(encoding="utf-8")
        doc = yaml.safe_load(text)
        # PyYAML parses the unquoted `on:` key as boolean True (YAML 1.1).
        triggers = doc[True] if True in doc else doc["on"]
        default = triggers["workflow_dispatch"]["inputs"]["issue_repo"]["default"]
        # A-39: дефолт пустой, канонический core собирается из owner репо
        # в env-шагах (ISSUE_REPO fallback), литерала в workflow нет.
        self.assertEqual(default, "")
        self.assertFalse(
            triggers["workflow_dispatch"]["inputs"]["issue_repo"]["required"]
        )
        self.assertIn(
            "inputs.issue_repo || format('{0}/fah-core', github.repository_owner)",
            text,
        )
        self.assertNotIn("harness-core", text)

    def test_all_workflows_have_no_legacy_harness_repo_names(self) -> None:
        pattern = re.compile(r"harness-(?:core|work|console)")
        files = sorted((ROOT / ".github/workflows").glob("*.yml"))
        self.assertTrue(files)
        offenders = [
            path.name
            for path in files
            if pattern.search(path.read_text(encoding="utf-8"))
        ]
        self.assertEqual(offenders, [])


# ---------------------------------------------------------------------------
# Semantic ledger, phase 0 (U1-U23)
# ---------------------------------------------------------------------------


def _semantic_fp(
    title: str = "",
    details: str = "",
    body: str = "",
    alias: str = "",
    parent: int | None = None,
) -> tur.Fingerprint:
    value = tur.fingerprint(title, details, body, alias, parent)
    assert isinstance(value, tur.Fingerprint), value
    return value


def _semantic_witness(
    number: int,
    title: str = "",
    details: str = "",
    body: str = "",
    alias: str = "",
    closure: str = "open",
) -> tur.SemanticWitness:
    return tur.SemanticWitness(
        _semantic_fp(title, details, body, alias),
        closure=closure,
        number=number,
    )


class SemanticLedgerPhase0Test(unittest.TestCase):
    """U1-U21: pure semantic matcher from the phase-0 specification."""

    def test_u01_normalize_text_ru_en(self) -> None:
        self.assertEqual(tur.normalize_text("Ёлка, ПРИВЕТ!"), "елка привет")
        self.assertEqual(tur.normalize_text("Hello   WORLD"), "hello world")
        self.assertEqual(tur.normalize_text("Тест-Юзер: v2.0"), "тест юзер v2 0")
        self.assertEqual(tur.normalize_text(None), "")

    def test_u02_content_tokens(self) -> None:
        tokens = tur.content_tokens("Нужно добавить кнопку и кнопку в консоль")
        self.assertEqual(len(tokens), len(set(tokens)))
        self.assertIn("кнопку", tokens)
        self.assertNotIn("и", tokens)
        self.assertEqual(tur.content_tokens("the the and"), ())
        self.assertEqual(tur.content_tokens("x"), ())

    def test_u03_extract_areas_ru_en(self) -> None:
        self.assertEqual(
            tur.extract_areas("консоль"),
            tur.extract_areas("console dashboard"),
        )
        self.assertEqual(("keys",), tur.extract_areas("ключи"))
        self.assertIn("tests", tur.extract_areas("тесты"))
        self.assertIn("tests", tur.extract_areas("pytest coverage"))
        self.assertEqual((), tur.extract_areas("совершенно нейтральный текст"))

    def test_u04_extract_files(self) -> None:
        self.assertEqual(
            ("scripts/test_user.py",),
            tur.extract_files("скрипт `scripts/test_user.py`"),
        )
        self.assertEqual(
            ("a.py", "b/c.md"),
            tur.extract_files("b/c.md and a.py and a.py"),
        )
        self.assertEqual((), tur.extract_files("https://example.com/x.py"))

    def test_u05_extract_deps(self) -> None:
        self.assertEqual(
            ("playwright", "requests"),
            tur.extract_deps("pip install playwright; import requests"),
        )
        self.assertIn("fastapi", tur.extract_deps("fastapi==0.110.0"))
        self.assertIn("django", tur.extract_deps("from django.db import models"))

    def test_u06_extract_versions(self) -> None:
        pairs = dict(tur.extract_versions("python 3.12 и playwright==1.40.0"))
        self.assertEqual(pairs["python"], "3.12")
        self.assertEqual(pairs["playwright"], "1.40.0")
        self.assertIn(("", "2.1"), tur.extract_versions("релиз v2.1"))
        self.assertEqual(
            tur.extract_versions("python 3.12"),
            (("python", "3.12"),),
        )

    def test_u07_fingerprint_fields(self) -> None:
        fp = _semantic_fp(
            "[harness] P3.1: добавить Ledger",
            "детали",
            "тело scripts/x.py",
            "harness",
            7,
        )
        self.assertEqual(fp.title, "добавить ledger")
        self.assertEqual(fp.project, "harness")
        self.assertEqual(fp.parent, 7)
        self.assertIn("ledger", fp.areas)
        self.assertIn("scripts/x.py", fp.files)
        self.assertEqual(fp.tokens, tuple(dict.fromkeys(fp.tokens)))
        legacy = tur.fingerprint("same")
        self.assertTrue(isinstance(legacy, str) and legacy.startswith("sha256:"))

    def test_u08_veto_different_project(self) -> None:
        candidate = _semantic_fp("add ledger", "одинаковый текст", alias="harness-work")
        witness = _semantic_witness(1, "add ledger", "одинаковый текст", alias="fain")
        self.assertEqual(tur.score(candidate, witness).veto, "project")
        same = _semantic_witness(2, "add ledger", "одинаковый текст", alias="harness-work")
        self.assertEqual(tur.score(candidate, same).veto, "")

    def test_u09_veto_disjoint_areas_files_deps(self) -> None:
        self.assertEqual(
            tur.score(
                _semantic_fp("request", "console fix"),
                _semantic_witness(1, "request", "deploy fix"),
            ).veto,
            "areas",
        )
        self.assertEqual(
            tur.score(
                _semantic_fp("x", "scripts/a.py"),
                _semantic_witness(2, "x", "scripts/b.py"),
            ).veto,
            "files",
        )
        self.assertEqual(
            tur.score(
                _semantic_fp("x", "import requests"),
                _semantic_witness(3, "x", "import playwright"),
            ).veto,
            "deps",
        )
        self.assertEqual(
            tur.score(
                _semantic_fp("x", "console"),
                _semantic_witness(4, "x", "console dashboard"),
            ).veto,
            "",
        )

    def test_u10_veto_newer_candidate_version(self) -> None:
        witness = _semantic_witness(1, "bug", "python 3.12")
        self.assertEqual(tur.score(_semantic_fp("bug", "python 3.13"), witness).veto, "version")
        self.assertEqual(tur.score(_semantic_fp("bug", "python 3.11"), witness).veto, "")
        self.assertEqual(tur.score(_semantic_fp("bug", "python 3.12"), witness).veto, "")

    def test_version_similarity_groups_versions_by_component_name(self) -> None:
        # A flat name -> version dict keeps only the last version, so the
        # 3.11 mention disappears and this pair would wrongly score 1.0.
        match = tur.score(
            _semantic_fp("bug", "py 3.12 py 3.11"),
            _semantic_witness(1, "bug", "py 3.12"),
        )
        self.assertEqual(dict(match.components).get("versions"), 0.0)
        different = tur.score(
            _semantic_fp("bug", "py 3.12"),
            _semantic_witness(2, "bug", "py 3.11"),
        )
        self.assertEqual(dict(different.components).get("versions"), 0.0)
        same = tur.score(
            _semantic_fp("bug", "py 3.12"),
            _semantic_witness(3, "bug", "py 3.12"),
        )
        self.assertEqual(dict(same.components).get("versions"), 1.0)

    def test_u11_veto_regression_against_completed(self) -> None:
        candidate = _semantic_fp("снова не работает логин", "регресс")
        completed = _semantic_witness(5, "не работает логин", "фикс", closure="completed")
        still_open = _semantic_witness(6, "не работает логин", "фикс", closure="open")
        self.assertEqual(tur.score(candidate, completed).veto, "regression")
        self.assertEqual(tur.score(candidate, still_open).veto, "")

    def test_u12_veto_self_and_parent(self) -> None:
        self_issue = dataclasses.replace(_semantic_fp("ledger fix", "x"), number=10)
        self.assertEqual(
            tur.score(self_issue, _semantic_witness(10, "ledger fix", "x")).veto,
            "self",
        )
        child = _semantic_fp("ledger fix", "x", parent=20)
        self.assertEqual(
            tur.score(child, _semantic_witness(20, "ledger fix", "x")).veto,
            "parent",
        )

    def test_u13_closure_completed(self) -> None:
        closed = {"state": "closed"}
        self.assertEqual(
            tur.classify_closure(
                {**closed, "labels": [{"name": "Harness:Done"}]}, []
            ).kind,
            "completed",
        )
        self.assertEqual(
            tur.classify_closure(closed, [{"body": "## Harness: готово"}]).kind,
            "completed",
        )
        self.assertEqual(
            tur.classify_closure(
                {**closed, "pull_request": {"merged_at": "2026-01-01"}}, []
            ).kind,
            "completed",
        )
        self.assertEqual(
            tur.classify_closure(closed, [{"body": "merge ok"}]).kind,
            "completed",
        )
        self.assertEqual(
            tur.classify_closure(closed, [{"body": "PR #4 merged"}]).kind,
            "completed",
        )

    def test_u14_closure_not_planned_and_duplicate(self) -> None:
        self.assertEqual(
            tur.classify_closure({"state": "closed", "state_reason": "not_planned"}).kind,
            "not_planned",
        )
        self.assertEqual(
            tur.classify_closure(
                {"state": "closed", "labels": [{"name": "wontfix"}]}
            ).kind,
            "not_planned",
        )
        duplicate = tur.classify_closure(
            {"state": "closed"}, [{"body": "Duplicate of #12"}]
        )
        self.assertEqual(duplicate.kind, "not_planned")
        self.assertEqual(duplicate.canonical, 12)
        self.assertEqual(duplicate, "not_planned")
        self.assertEqual(
            tur.classify_closure(
                {"state": "closed"}, [{"body": "this is not a duplicate"}]
            ).kind,
            "unknown",
        )
        # completed has priority over not_planned
        self.assertEqual(
            tur.classify_closure(
                {
                    "state": "closed",
                    "state_reason": "not_planned",
                    "labels": ["harness:done"],
                }
            ).kind,
            "completed",
        )

    def test_labels_given_as_a_string_or_dict_are_not_iterated(self) -> None:
        self.assertEqual(
            tur.classify_closure({"state": "closed", "labels": "harness:done"}).kind,
            "completed",
        )
        self.assertEqual(
            tur.classify_closure(
                {"state": "closed", "labels": {"name": "Harness:Done"}}
            ).kind,
            "completed",
        )
        self.assertEqual(
            tur.classify_closure({"state": "closed", "labels": "wontfix"}).kind,
            "not_planned",
        )

    def test_u15_closure_weak_completed_unknown_open(self) -> None:
        self.assertEqual(
            tur.classify_closure({"state": "closed", "state_reason": "completed"}).kind,
            "weak_completed",
        )
        self.assertEqual(
            tur.classify_closure({"state": "closed"}, [{"body": "готово"}]).kind,
            "weak_completed",
        )
        self.assertEqual(tur.classify_closure({"state": "closed"}).kind, "unknown")
        self.assertEqual(tur.classify_closure({"state": "open"}).kind, "open")
        # «Done when» в теле задачи не является слабым признаком завершения.
        self.assertEqual(
            tur.classify_closure(
                {"state": "closed", "body": "## Done when\n\n- [ ] всё готово"}
            ).kind,
            "unknown",
        )
        self.assertEqual(
            tur.classify_closure(
                {"state": "closed", "state_reason": "completed"},
                [{"body": "не исправлено"}],
            ).kind,
            "unknown",
        )

    def test_u16_closure_comment_error_degrades(self) -> None:
        class Boom:
            def __str__(self) -> str:
                raise RuntimeError("boom")

        self.assertEqual(tur.classify_closure({"state": "closed"}, object()).kind, "unknown")
        self.assertEqual(tur.classify_closure({"state": "closed"}, 42).kind, "unknown")
        result = tur.classify_closure(
            {"state": "closed", "state_reason": "completed"}, [Boom()]
        )
        self.assertEqual(result.kind, "weak_completed")
        self.assertEqual(tur.classify_closure(None, None).kind, "unknown")

    def test_u17_threshold_boundaries(self) -> None:
        self.assertAlmostEqual(tur.threshold_for("open"), 0.72)
        self.assertAlmostEqual(tur.threshold_for("completed"), 0.80)
        self.assertAlmostEqual(tur.threshold_for("not_planned"), 0.78)
        self.assertAlmostEqual(tur.threshold_for("weak_completed"), 0.86)
        self.assertAlmostEqual(tur.threshold_for("unknown"), 0.90)
        self.assertAlmostEqual(tur.threshold_for("bogus"), 0.90)
        self.assertAlmostEqual(tur.threshold_for("open", 0.2), 0.14)

        candidate = _semantic_fp("совсем другой заголовок")
        witness = _semantic_witness(1, "add ledger")
        config = tur.DedupConfig(mode="enforce")
        with mock.patch.object(tur, "score", return_value=tur.MatchScore(total=0.72)):
            self.assertEqual(tur.decide(candidate, [witness], config).action, "skip")
        with mock.patch.object(tur, "score", return_value=tur.MatchScore(total=0.7199)):
            self.assertEqual(tur.decide(candidate, [witness], config).action, "create")

    def test_u18_weights_renormalization_specificity(self) -> None:
        with_areas = tur.score(
            _semantic_fp("console ledger", "dedup"),
            _semantic_witness(1, "console ledger", "dedup"),
        )
        self.assertIn("areas", [name for name, _ in with_areas.weights])
        self.assertAlmostEqual(sum(w for _, w in with_areas.weights), 1.0, places=3)

        without_areas = tur.score(
            _semantic_fp("alpha beta gamma", "delta epsilon"),
            _semantic_witness(2, "alpha beta gamma", "delta epsilon"),
        )
        self.assertNotIn("areas", [name for name, _ in without_areas.weights])
        self.assertAlmostEqual(sum(w for _, w in without_areas.weights), 1.0, places=3)
        self.assertAlmostEqual(without_areas.total, 1.0)

        generic = tur.score(
            _semantic_fp("не работает", "ошибка"),
            _semantic_witness(3, "полностью сломан экспорт отчётов в csv", "длинное описание"),
        )
        self.assertLessEqual(generic.total, 0.5)
        self.assertEqual(generic.note, "specificity")
        self.assertEqual(
            tur.score(
                _semantic_fp("экспорт отчётов"),
                _semantic_witness(4, "экспорт отчётов", "другое"),
            ).note,
            "",
        )

    def test_u19_margin_and_exact_title(self) -> None:
        candidate = _semantic_fp("add ledger")
        completed = _semantic_witness(1, "add ledger", closure="completed")
        not_planned = _semantic_witness(2, "add ledger", closure="not_planned")
        config = tur.DedupConfig(mode="enforce")

        scores = {1: 0.90, 2: 0.85}
        with mock.patch.object(
            tur, "score", side_effect=lambda c, w: tur.MatchScore(total=scores[w.number])
        ):
            ambiguous = tur.decide(candidate, [completed, not_planned], config)
        self.assertEqual(ambiguous.action, "create")
        self.assertIn("ambiguous_margin", ambiguous.reasons)

        scores = {1: 0.90, 2: 0.80}
        with mock.patch.object(
            tur, "score", side_effect=lambda c, w: tur.MatchScore(total=scores[w.number])
        ):
            clear = tur.decide(candidate, [completed, not_planned], config)
        self.assertEqual(clear.action, "link")
        self.assertEqual(clear.matched_number, 1)

        exact = _semantic_fp("уникальный заголовок про ledger")
        same_title = _semantic_witness(
            7, "уникальный заголовок про ledger", "совсем другие детали",
            closure="completed",
        )
        with mock.patch.object(tur, "score", return_value=tur.MatchScore(total=0.10)):
            bypass = tur.decide(exact, [same_title], config)
        self.assertEqual(bypass.action, "link")
        self.assertIn("exact_title", bypass.reasons)

        with mock.patch.object(
            tur, "score", return_value=tur.MatchScore(total=0.99, veto="project")
        ):
            vetoed = tur.decide(exact, [same_title], config)
        self.assertEqual(vetoed.action, "create")

    def test_u20_dedup_config_from_env(self) -> None:
        config = tur.DedupConfig.from_env({})
        self.assertEqual(
            (config.mode, config.threshold, config.lookback_days),
            ("shadow", 0.78, 365),
        )
        custom = tur.DedupConfig.from_env(
            {
                "HARNESS_TEST_USER_DEDUP": "ENFORCE",
                "HARNESS_TEST_USER_DEDUP_THRESHOLD": "0,9",
                "HARNESS_TEST_USER_DEDUP_LOOKBACK_DAYS": "30",
            }
        )
        self.assertEqual(
            (custom.mode, custom.threshold, custom.lookback_days),
            ("enforce", 0.9, 30),
        )
        with self.assertWarns(RuntimeWarning):
            bad_mode = tur.DedupConfig.from_env({"HARNESS_TEST_USER_DEDUP": "nope"})
        self.assertEqual(bad_mode.mode, "shadow")
        with self.assertWarns(RuntimeWarning):
            bad_threshold = tur.DedupConfig.from_env(
                {"HARNESS_TEST_USER_DEDUP_THRESHOLD": "2"}
            )
        self.assertEqual(bad_threshold.threshold, 0.78)
        with self.assertWarns(RuntimeWarning):
            bad_lookback = tur.DedupConfig.from_env(
                {"HARNESS_TEST_USER_DEDUP_LOOKBACK_DAYS": "-1"}
            )
        self.assertEqual(bad_lookback.lookback_days, 365)
        off = tur.DedupConfig.from_env({"HARNESS_TEST_USER_DEDUP": "off"})
        self.assertEqual(off.mode, "off")
        with self.assertRaises(TypeError):
            tur.DedupConfig.from_env(None)  # type: ignore[arg-type]

    def test_u21_determinism_no_mutation_and_limits(self) -> None:
        issue = {
            "state": "closed",
            "labels": [{"name": "harness:done"}],
            "body": "PR #1 merged",
        }
        comments = [{"body": "done"}]
        issue_before = copy.deepcopy(issue)
        comments_before = copy.deepcopy(comments)
        self.assertEqual(
            tur.classify_closure(issue, comments),
            tur.classify_closure(issue, comments),
        )
        self.assertEqual(issue, issue_before)
        self.assertEqual(comments, comments_before)

        candidate = _semantic_fp("add ledger", "console dedup")
        witnesses = [
            _semantic_witness(1, "add ledger", "console dedup", closure="open"),
            _semantic_witness(2, "add ledger", "console dedup", closure="completed"),
            _semantic_witness(3, "other", "deploy", closure="unknown"),
        ]
        witnesses_before = copy.deepcopy(witnesses)
        config = tur.DedupConfig(mode="enforce")
        first = tur.decide(candidate, witnesses, config)
        second = tur.decide(candidate, list(reversed(witnesses)), config)
        self.assertEqual(first, second)
        self.assertEqual(witnesses, witnesses_before)

        huge = "scripts/x.py " + ("очень длинное тело " * 5000)
        fp_huge = _semantic_fp("huge", huge, huge, "harness", 1)
        self.assertLessEqual(len(fp_huge.tokens), tur.MAX_TOKENS)
        self.assertLessEqual(len(fp_huge.files), tur.MAX_FILES)
        self.assertIn("scripts/x.py", fp_huge.files)
        self.assertLessEqual(
            len(tur.normalize_text(huge, limit=tur.MAX_TEXT_CHARS)),
            tur.MAX_TEXT_CHARS,
        )
        # Without an explicit limit the identity contract keeps the full text.
        self.assertGreater(len(tur.normalize_text(huge)), tur.MAX_TEXT_CHARS)

        log = tur.render_decision_log(candidate, first, limit=3)
        self.assertEqual(log, tur.render_decision_log(candidate, first, limit=3))
        self.assertLessEqual(len(log), tur.MAX_LOG_CHARS)
        self.assertIn("test-user ledger", log)

    def test_u22_dedup_env_contract_is_m1_and_not_mutated(self) -> None:
        environ = {
            "HARNESS_TEST_USER_DEDUP": "enforce",
            "HARNESS_TEST_USER_DEDUP_THRESHOLD": "0.9",
            "HARNESS_TEST_USER_DEDUP_LOOKBACK_DAYS": "30",
        }
        snapshot = dict(environ)
        config = tur.DedupConfig.from_env(environ)
        self.assertEqual(
            (config.mode, config.threshold, config.lookback_days, config.margin),
            ("enforce", 0.9, 30, tur.MARGIN),
        )
        self.assertEqual(environ, snapshot)
        # The m1 contract reads ``HARNESS_TEST_USER_DEDUP`` for the mode.
        self.assertEqual(
            tur.DedupConfig.from_env({"HARNESS_TEST_USER_DEDUP_MODE": "enforce"}).mode,
            "shadow",
        )

    def test_u23_render_decision_log_compact_and_private(self) -> None:
        candidate = _semantic_fp("alpha beta", "very secret details")
        witnesses = [
            _semantic_witness(1, "alpha beta", "other"),
            _semantic_witness(2, "alpha beta", "other", closure="completed"),
        ]
        decision = tur.decide(candidate, witnesses)
        text = tur.render_decision_log(candidate, decision)
        self.assertEqual(text, tur.render_decision_log(candidate, decision))
        self.assertIn("test-user ledger", text)
        self.assertIn(decision.action, text)
        self.assertNotIn("secret", text)
        self.assertLessEqual(len(text), tur.MAX_LOG_CHARS)
        no_alternatives = tur.render_decision_log(candidate, decision, limit=0)
        self.assertFalse(
            [line for line in no_alternatives.splitlines() if line.startswith("  #")]
        )
        with self.assertRaises(TypeError):
            tur.render_decision_log("not a fingerprint", decision)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
