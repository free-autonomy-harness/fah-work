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
        self.assertTrue(view.comparable[0].completed)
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
        self.assertEqual(dedup["duplicates"], [{
            "key": "console.create_repository",
            "reason": "key",
            "duplicate_of": "o/core#10",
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
        self.assertEqual(dedup["duplicates"], [{
            "key": "console.create_repository",
            "reason": "key",
            "duplicate_of": "o/core#18",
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

    def test_closed_not_planned_request_is_a_completed_witness(self) -> None:
        rejected = marked_issue(
            244, "[console] Rejected", "old details",
            key="console.create_repository", state="closed",
        )
        rejected["state_reason"] = "not_planned"
        view = tur.reconcile_request_ledger(
            [rejected], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual([record.issue for record in view.comparable], [244])
        self.assertTrue(view.comparable[0].completed)
        self.assertEqual(view.duplicates, [])

    def test_closed_not_planned_same_key_blocks_create(self) -> None:
        rejected = marked_issue(
            244, "[console] Rejected", "old details",
            key="console.create_repository", state="closed",
        )
        rejected["state_reason"] = "not_planned"
        gh = LedgerFakeGH([rejected])
        with tempfile.TemporaryDirectory() as tmp:
            rc, summary = self._run_main(gh, Path(tmp))
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 0)
        self.assertTrue(summary["queued"][0]["duplicate"])
        self.assertEqual(summary["queued"][0]["duplicate_reason"], "key")
        self.assertEqual(summary["queued"][0]["duplicate_of"], "o/core#244")
        self.assertTrue(summary["queued"][0]["completed"])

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
        )
        retry["state_reason"] = "not_planned"
        view = tur.reconcile_request_ledger(
            [retry], repo="o/core", alias="console", parent_issue=48, parent_repo="o/core"
        )
        self.assertEqual(view.unresolved, [])
        self.assertEqual(view.comparable, [])
        gh = LedgerFakeGH([retry])
        with tempfile.TemporaryDirectory() as tmp:
            rc, summary = self._run_main(gh, Path(tmp))
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 1)
        self.assertFalse(summary["queued"][0]["duplicate"])

    def test_reopened_request_is_unresolved_and_blocks_create(self) -> None:
        reopened = marked_issue(
            244, "[console] Rejected", "old details",
            key="console.create_repository", state="open",
        )
        gh = LedgerFakeGH([reopened])
        with tempfile.TemporaryDirectory() as tmp:
            rc, summary = self._run_main(gh, Path(tmp))
        self.assertEqual(rc, 0)
        self.assertEqual(gh.created, 0)
        self.assertTrue(summary["queued"][0]["duplicate"])
        self.assertEqual(summary["queued"][0]["duplicate_of"], "o/core#244")
        self.assertEqual(summary["ledger"]["unresolved"], 1)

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
        self.assertEqual(dedup["duplicates"], [
            {
                "key": "console.create_repository",
                "reason": "open_duplicate",
                "duplicate_of": "o/core#92",
            },
            {
                "key": "console.create_repository",
                "reason": "key",
                "duplicate_of": "o/core#92",
            },
        ])

    def test_live_shape_closed_244_and_open_286_share_a_key(self) -> None:
        open_286 = marked_issue(
            286, "[console] Fix lock", "new details",
            key="console.create_repository",
        )
        closed_244 = marked_issue(
            244, "[console] Resolve deps", "old details",
            key="console.create_repository", state="closed",
        )
        closed_244["state_reason"] = "not_planned"
        view = tur.reconcile_request_ledger(
            [open_286, closed_244], repo="o/core", alias="console",
            parent_issue=48, parent_repo="o/core",
        )
        # An already-open recreated issue stays visible; the closed original is
        # a witness.  Nothing is auto-closed or hidden.
        self.assertEqual([record.issue for record in view.unresolved], [286])
        self.assertEqual([record.issue for record in view.comparable], [286, 244])
        candidate = tur.request_identity(
            {"key": "console.create_repository", "title": "Another", "details": "other"},
            alias="console",
            title="[console] Another",
        )
        duplicate = tur.find_duplicate_request(candidate, view.comparable)
        self.assertIsNotNone(duplicate)
        self.assertEqual(duplicate[1], "key")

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
