from __future__ import annotations

import contextlib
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
        self.assertTrue(summary["queued"][0]["duplicate"])
        self.assertEqual(summary["queued"][0]["duplicate_reason"], "key")
        self.assertEqual(summary["queued"][0]["duplicate_of"], "o/core#244")
        self.assertTrue(summary["queued"][0]["resolved"])
        self.assertFalse(summary["queued"][0]["completed"])
        self.assertEqual(summary["queued"][0]["state"], "closed")
        self.assertEqual(summary["queued"][0]["state_reason"], "not_planned")
        # Key alone suppresses (different title/details): the v3 tier
        # reason in the artifact is closed_rejected, match stays "key".
        self.assertEqual(dedup["duplicates"], [{
            "key": "console.create_repository",
            "reason": "closed_rejected",
            "match": "key",
            "witness_class": "closed_rejected",
            "duplicate_of": "o/core#244",
            "also": [],
            "state": "closed",
            "state_reason": "not_planned",
            "completed": False,
            "url": "https://github.com/o/core/issues/244",
            "retry": False,
        }])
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
            "work-test-user-${{ inputs.issue_repo }}-${{ inputs.issue }}",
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
        self.assertEqual(default, "free-autonomy-harness/fah-core")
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


if __name__ == "__main__":
    unittest.main()
