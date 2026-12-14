from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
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
                title_sha256=tur._ledger_fingerprint("different title"),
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


class SemanticDedupTest(unittest.TestCase):
    """U1-U21: pure semantic ledger (phase 0) plus config/log helpers."""

    def _witness(
        self,
        title: str,
        details: str = "",
        body: str = "",
        *,
        issue: int = 1,
        closure: str = tur.CLOSURE_COMPLETED,
        state: str = "closed",
        alias: str = "",
        repo: str = "o/core",
    ) -> tur.Witness:
        return tur.Witness(
            fingerprint=tur.fingerprint(title, details, body, alias=alias),
            repo=repo,
            issue=issue,
            state=state,
            closure=closure,
        )

    # U1: RU/EN normalization, ё→е and NFKC fold to the same tokens.
    def test_U01_normalize_ru_en_yo_and_nfkc(self) -> None:
        self.assertEqual(
            tur.normalize_text("Ёлка ＴＥＳＴ"), tur.normalize_text("елка test")
        )
        self.assertEqual(
            tur.normalize_text("Добавить кнопку на страницу"),
            tur.normalize_text("Add button to the page"),
        )
        self.assertEqual(
            tur.normalize_text("Add button to the page"), "create button page"
        )

    # U2: HTML comments, URLs, issue refs are noise; stop words are dropped.
    def test_U02_noise_and_stop_words(self) -> None:
        text = (
            'Fix <!-- harness-test-user-request v1 {"key": "x"} --> '
            "https://github.com/o/r/issues/12 issue #12 and o/r#9"
        )
        self.assertEqual(tur.normalize_text(text), "fix issue")
        self.assertEqual(tur.normalize_text("the button and the page"), "button page")

    # U3: content_tokens are sets; the light stemmer folds RU/EN forms.
    def test_U03_content_tokens_and_stemmer(self) -> None:
        self.assertEqual(
            tur.content_tokens("Создать репозиторий через OAuth"),
            frozenset({"create", "repo", "oauth"}),
        )
        self.assertEqual(tur.content_tokens("тесты"), tur.content_tokens("тест"))
        self.assertEqual(tur.content_tokens("testing"), tur.content_tokens("test"))
        self.assertEqual(tur.content_tokens("buttons"), tur.content_tokens("button"))

    # U4: area markers are recognized identically in Russian and English.
    def test_U04_areas_ru_en(self) -> None:
        cases = (
            ("Вход через OAuth", "Login with OAuth", ("oauth-login",)),
            (
                "Обновить requirements.txt",
                "Update the dependency lockfile",
                ("deps-lockfile",),
            ),
            (
                "Настройки конфигурации",
                "Settings configuration",
                ("settings-ui",),
            ),
            ("Сборка и деплой", "Build and deploy", ("build-deploy",)),
            ("API сервер", "API backend server", ("api-backend",)),
            ("Кнопка на странице", "Button on the page", ("ui-layout",)),
            ("Прогнать тесты в CI", "Run tests in CI", ("tests-ci",)),
            (
                "Обновить README документацию",
                "Update README documentation",
                ("docs",),
            ),
        )
        for ru, en, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(tur.extract_areas(ru), expected)
                self.assertEqual(tur.extract_areas(en), expected)

    # U5: file paths are extracted, normalized, sorted; URLs are ignored.
    def test_U05_extract_files(self) -> None:
        text = (
            "Править `scripts/test_user.py` и tests/test_x.py; "
            "см. https://example.com/remote/url.py"
        )
        self.assertEqual(
            tur.extract_files(text),
            (
                "scripts/test_user.py",
                "test_user.py",
                "test_x.py",
                "tests/test_x.py",
            ),
        )

    # U6: dependency names come from requirements, JSON and TOML lines.
    def test_U06_extract_deps(self) -> None:
        text = 'requests==2.31.0\n"lodash": "^4.17.21"\nflask = "3.0.1"\nrequests>=2.0'
        self.assertEqual(tur.extract_deps(text), ("flask", "lodash", "requests"))

    # U7: dotted versions only; issue refs and phase names are not versions.
    def test_U07_extract_versions(self) -> None:
        text = "Обновить до v1.2.3, старое 2.0, issue #123, P6.2"
        self.assertEqual(tur.extract_versions(text), ("1.2.3", "2.0"))

    # U8: fingerprint is RU/EN equivalent on the semantic parts, normalizes
    # parent and never mutates its input.
    def test_U08_fingerprint_equivalence_and_parent(self) -> None:
        parent = ["o/core", 48]
        ru = tur.fingerprint(
            "Добавить кнопку на страницу",
            "кнопка на странице настроек",
            alias="console",
            parent=parent,
        )
        en = tur.fingerprint(
            "Add button to the page",
            "button on the settings page",
            alias="console",
            parent="o/core#48",
        )
        self.assertEqual(parent, ["o/core", 48])
        self.assertEqual(ru.title, en.title)
        self.assertEqual(ru.title_tokens, en.title_tokens)
        self.assertEqual(ru.details_tokens, en.details_tokens)
        self.assertEqual(ru.areas, en.areas)
        self.assertEqual(ru.alias, en.alias)
        self.assertEqual(ru.parent, en.parent)
        self.assertEqual(ru.parent, "o/core#48")
        self.assertEqual(ru.parent_issue, 48)
        self.assertEqual(ru.parent_repo, "o/core")

    # U9: determinism and bounded work on a very large body.
    def test_U09_determinism_and_large_body(self) -> None:
        body = "scripts/big.py " + ("word " * 50_000) + ("tail " * 50_000)
        first = tur.fingerprint("Big body", "", body)
        second = tur.fingerprint("Big body", "", body)
        self.assertEqual(first, second)
        self.assertIn("scripts/big.py", first.files)
        self.assertLessEqual(len(first.body_tokens), tur.MAX_TOKENS)
        self.assertLessEqual(len(first.tokens), tur.MAX_TOKENS)
        witness = self._witness("Big body", "", body)
        self.assertEqual(
            tur.decide(first, [witness]), tur.decide(first, [witness])
        )

    # U10: every strong completion marker classifies as completed.
    def test_U10_closure_completed_markers(self) -> None:
        cases = (
            {"state": "closed", "labels": [{"name": "harness:done"}]},
            {"state": "closed", "labels": ["harness:done"]},
            {"state": "closed", "body": "## Harness: готово"},
            {
                "state": "closed",
                "pull_request": {"merged_at": "2026-12-01T00:00:00Z"},
            },
            {"state": "closed", "body": "merge ok"},
            {"state": "closed", "body": "Merged PR #12"},
            {"state": "closed", "body": "PR #12 merged"},
        )
        for index, case in enumerate(cases):
            with self.subTest(case=index):
                self.assertEqual(
                    tur.classify_closure(case), tur.CLOSURE_COMPLETED
                )

    # U11: not_planned is recognized, but completed has precedence.
    def test_U11_closure_not_planned_and_precedence(self) -> None:
        self.assertEqual(
            tur.classify_closure(
                {"state": "closed", "state_reason": "not_planned"}
            ),
            tur.CLOSURE_NOT_PLANNED,
        )
        self.assertEqual(
            tur.classify_closure({"state": "closed", "labels": ["wontfix"]}),
            tur.CLOSURE_NOT_PLANNED,
        )
        self.assertEqual(
            tur.classify_closure(
                {
                    "state": "closed",
                    "state_reason": "not_planned",
                    "labels": ["harness:done"],
                }
            ),
            tur.CLOSURE_COMPLETED,
        )

    # U12: bare state_reason=completed is weak; duplicates inherit the
    # canonical issue class.
    def test_U12_closure_weak_and_duplicate_canonical(self) -> None:
        classify = tur.classify_closure
        self.assertEqual(
            classify({"state": "closed", "state_reason": "completed"}),
            tur.CLOSURE_WEAK_COMPLETED,
        )
        self.assertEqual(
            classify(
                {
                    "state": "closed",
                    "state_reason": "completed",
                    "body": "not planned",
                }
            ),
            tur.CLOSURE_NOT_PLANNED,
        )
        duplicate = {"number": 20, "state": "closed", "body": "Duplicate of #5"}
        self.assertEqual(tur.duplicate_canonical(duplicate), 5)
        self.assertEqual(classify(duplicate), tur.CLOSURE_UNKNOWN)
        self.assertEqual(
            classify(
                duplicate,
                canonical={
                    "number": 5,
                    "state": "closed",
                    "labels": ["harness:done"],
                },
            ),
            tur.CLOSURE_COMPLETED,
        )
        self.assertEqual(
            classify(
                duplicate,
                canonical={
                    "number": 5,
                    "state": "closed",
                    "state_reason": "not_planned",
                },
            ),
            tur.CLOSURE_NOT_PLANNED,
        )
        self.assertEqual(
            classify(
                duplicate,
                canonical={
                    "number": 5,
                    "state": "closed",
                    "state_reason": "completed",
                },
            ),
            tur.CLOSURE_WEAK_COMPLETED,
        )

    # U13: open and unexplained closed issues are unknown.
    def test_U13_closure_unknown(self) -> None:
        self.assertEqual(
            tur.classify_closure({"state": "open", "body": "Harness: готово"}),
            tur.CLOSURE_UNKNOWN,
        )
        self.assertEqual(
            tur.classify_closure({"state": "closed"}), tur.CLOSURE_UNKNOWN
        )
        self.assertEqual(
            tur.classify_closure(
                {"state": "closed", "state_reason": "reopened"}
            ),
            tur.CLOSURE_UNKNOWN,
        )

    # U14: with areas the areas/title weights are .40/.25.
    def test_U14_score_weights_with_areas(self) -> None:
        base = tur.fingerprint("alpha")
        candidate = replace(base, areas=("oauth-login",))
        witness = replace(candidate, title_tokens=frozenset({"beta"}))
        result = tur.score(candidate, witness)
        self.assertTrue(result.area_weighted)
        self.assertEqual(result.components, 2)
        self.assertEqual(result.areas, 1.0)
        self.assertEqual(result.title, 0.0)
        self.assertEqual(result.total, round(0.40 / 0.65, 6))

    # U15: without areas the weights start .45/.25; missing signals are
    # dropped and the rest renormalized.
    def test_U15_score_weights_without_areas_and_renormalization(self) -> None:
        candidate = tur.fingerprint("alpha beta", "gamma")
        witness = replace(candidate, details_tokens=frozenset({"delta"}))
        result = tur.score(candidate, witness)
        self.assertFalse(result.area_weighted)
        self.assertEqual(result.total, round(0.45 / 0.70, 6))
        empty = tur.fingerprint("")
        self.assertEqual(tur.score(empty, empty).total, 0.0)
        self.assertEqual(tur.score(empty, empty).components, 0)
        only_files = replace(empty, files=("scripts/a.py",))
        self.assertEqual(tur.score(only_files, only_files).total, 1.0)
        self.assertEqual(tur.score(only_files, only_files).components, 1)

    # U16: another project or disjoint areas vetoes an otherwise exact match.
    def test_U16_veto_project_and_areas(self) -> None:
        candidate = tur.fingerprint("Update the thing", alias="console")
        witness = self._witness("Update the thing", alias="fain")
        decision = tur.decide(candidate, [witness])
        self.assertEqual(decision.action, "create")
        self.assertEqual(decision.reason, "veto")
        self.assertEqual(decision.veto, "project")
        candidate = tur.fingerprint("Update the thing", "OAuth login")
        witness = self._witness("Update the thing", "README documentation")
        self.assertEqual(tur.decide(candidate, [witness]).veto, "areas")

    # U17: disjoint files or dependencies veto too.
    def test_U17_veto_files_and_deps(self) -> None:
        candidate = tur.fingerprint("Update the thing", "Править scripts/a.py")
        witness = self._witness("Update the thing", "Править scripts/b.py")
        self.assertEqual(tur.decide(candidate, [witness]).veto, "files")
        candidate = tur.fingerprint("Update the thing", "requests==2.0")
        witness = self._witness("Update the thing", "flask==3.0")
        self.assertEqual(tur.decide(candidate, [witness]).veto, "deps")

    # U18: a newer requested version and a regression against completed work
    # both veto.
    def test_U18_veto_version_and_regression(self) -> None:
        candidate = tur.fingerprint("Update the thing", "upgrade to 2.0.0")
        witness = self._witness("Update the thing", "release 1.0.0")
        self.assertEqual(tur.decide(candidate, [witness]).veto, "version")
        candidate = tur.fingerprint("Кнопка не работает после релиза")
        witness = self._witness("Update the thing")
        decision = tur.decide(candidate, [witness])
        self.assertEqual(decision.veto, "regression")
        self.assertEqual(decision.action, "create")

    # U19: per-closure thresholds from 0.78 and the >= boundary.
    def test_U19_thresholds_and_boundary(self) -> None:
        candidate = tur.fingerprint("alpha beta")
        open_witness = self._witness(
            "alpha beta gamma",
            issue=1,
            closure=tur.CLOSURE_UNKNOWN,
            state="open",
        )
        self.assertEqual(
            tur.score(candidate, open_witness).total, round(2 / 3, 6)
        )
        config = tur.DedupConfig(threshold=0.70)
        self.assertTrue(tur.decide(candidate, [open_witness], config).suppressed)
        for closure in (
            tur.CLOSURE_COMPLETED,
            tur.CLOSURE_WEAK_COMPLETED,
            tur.CLOSURE_UNKNOWN,
        ):
            witness = replace(open_witness, state="closed", closure=closure)
            self.assertEqual(
                tur.decide(candidate, [witness], config).action,
                "create",
                closure,
            )
        not_planned = replace(
            open_witness, state="closed", closure=tur.CLOSURE_NOT_PLANNED
        )
        self.assertEqual(
            tur.decide(candidate, [not_planned], config).action, "create"
        )
        low = tur.DedupConfig(threshold=0.40)
        for closure in (
            tur.CLOSURE_COMPLETED,
            tur.CLOSURE_WEAK_COMPLETED,
            tur.CLOSURE_UNKNOWN,
        ):
            witness = replace(open_witness, state="closed", closure=closure)
            self.assertTrue(
                tur.decide(candidate, [witness], low).suppressed, closure
            )
        boundary = tur.DedupConfig(threshold=0.726667)
        self.assertTrue(
            tur.decide(candidate, [open_witness], boundary).suppressed
        )
        above = tur.DedupConfig(threshold=0.7267)
        self.assertEqual(
            tur.decide(candidate, [open_witness], above).action, "create"
        )

    # U20: two closed classes within the margin are ambiguous → create.
    def test_U20_margin_between_closed_classes(self) -> None:
        candidate = tur.fingerprint("alpha beta gamma")
        completed = self._witness("alpha beta", issue=1)
        ambiguous = self._witness(
            "alpha beta gamma epsilon zeta",
            issue=2,
            closure=tur.CLOSURE_UNKNOWN,
        )
        config = tur.DedupConfig(threshold=0.40)
        decision = tur.decide(candidate, [completed, ambiguous], config)
        self.assertEqual(decision.action, "create")
        self.assertEqual(decision.reason, "margin")
        self.assertLess(decision.margin, tur.DEDUP_MARGIN)
        clear = self._witness(
            "alpha beta gamma delta",
            issue=3,
            closure=tur.CLOSURE_UNKNOWN,
        )
        decision = tur.decide(candidate, [completed, clear], config)
        self.assertEqual(decision.action, "suppress")
        self.assertGreaterEqual(decision.margin, tur.DEDUP_MARGIN)

    # U21: exact title bypasses the threshold but not veto/not_planned; the
    # parent issue and the issue itself are vetoed, another parent is not.
    def test_U21_exact_title_not_planned_parent_and_self(self) -> None:
        candidate = tur.fingerprint("alpha beta", "one")
        witness = self._witness("alpha beta", "two")
        config = tur.DedupConfig(threshold=1.0)
        decision = tur.decide(candidate, [witness], config)
        self.assertTrue(decision.suppressed)
        self.assertEqual(decision.reason, "exact-title")
        self.assertTrue(decision.exact_title)
        self.assertEqual(decision.threshold, 1.0)
        self.assertLess(decision.score, decision.threshold)
        other = self._witness("alpha beta gamma", "two")
        self.assertEqual(tur.decide(candidate, [other], config).action, "create")
        not_planned = replace(witness, closure=tur.CLOSURE_NOT_PLANNED)
        self.assertEqual(
            tur.decide(candidate, [not_planned], config).action, "create"
        )
        parented = tur.fingerprint("alpha beta", "one", parent=("o/core", 7))
        parent_witness = self._witness("alpha beta", "two", issue=7)
        self.assertEqual(
            tur.decide(parented, [parent_witness], config).veto, "parent"
        )
        self.assertEqual(
            tur.decide(parented, [parent_witness], config, issue=7).veto,
            "self",
        )
        elsewhere = tur.fingerprint("alpha beta", "one", parent=("other/repo", 7))
        self.assertTrue(
            tur.decide(elsewhere, [parent_witness], config).suppressed
        )

    # U22: DedupConfig.from_env parses valid values, warns on garbage and
    # never mutates its mapping.
    def test_U22_dedup_config_from_env(self) -> None:
        warnings: list[str] = []
        config = tur.DedupConfig.from_env({}, warn=warnings.append)
        self.assertEqual(
            (config.mode, config.threshold, config.lookback_days),
            ("shadow", 0.78, 90),
        )
        self.assertEqual(warnings, [])
        env = {
            tur.ENV_DEDUP_MODE: "enforce",
            tur.ENV_DEDUP_THRESHOLD: "0.9",
            tur.ENV_DEDUP_LOOKBACK_DAYS: "30",
        }
        snapshot = dict(env)
        config = tur.DedupConfig.from_env(env, warn=warnings.append)
        self.assertEqual(
            (config.mode, config.threshold, config.lookback_days),
            ("enforce", 0.9, 30),
        )
        self.assertEqual(env, snapshot)
        self.assertEqual(warnings, [])
        bad = {
            tur.ENV_DEDUP_MODE: "bogus",
            tur.ENV_DEDUP_THRESHOLD: "nan",
            tur.ENV_DEDUP_LOOKBACK_DAYS: "0",
        }
        config = tur.DedupConfig.from_env(bad, warn=warnings.append)
        self.assertEqual(
            (config.mode, config.threshold, config.lookback_days),
            ("shadow", 0.78, 90),
        )
        self.assertEqual(len(warnings), 3)

    # U23: the decision log is compact, deterministic and leaks no details.
    def test_U23_render_decision_log(self) -> None:
        candidate = tur.fingerprint("alpha beta", "very secret details")
        witness = self._witness("alpha beta", "other")
        suppressed = tur.decide(candidate, [witness])
        created = tur.decide(candidate, [])
        text = tur.render_decision_log([suppressed, created])
        lines = text.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("action=suppress", lines[0])
        self.assertIn("action=create", lines[1])
        self.assertNotIn("secret", text)
        self.assertEqual(tur.render_decision_log(suppressed), lines[0])
        self.assertEqual(text, tur.render_decision_log([suppressed, created]))


if __name__ == "__main__":
    unittest.main()
