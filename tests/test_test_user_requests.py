from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import os
import sys
import tempfile
import unittest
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
) -> dict:
    labels = [f"target:{alias}"] if alias else []
    if completed:
        labels.append("harness:done")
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


# ---------------------------------------------------------------------------
# Semantic ledger, phase 0 (U1-U21)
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
) -> tur.Witness:
    return tur.Witness(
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
            tur.extract_versions("python 3.12"),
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
        self.assertLessEqual(len(tur.normalize_text(huge)), tur.MAX_TEXT_CHARS)

        log = tur.render_decision_log(candidate, first, limit=3)
        self.assertEqual(log, tur.render_decision_log(candidate, first, limit=3))
        self.assertLessEqual(len(log), tur.MAX_LOG_CHARS)
        self.assertIn("test-user ledger", log)


if __name__ == "__main__":
    unittest.main()
