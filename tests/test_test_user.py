from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import test_user as tu  # noqa: E402
import test_user_requests as tur  # noqa: E402


def _open_request(
    number: int,
    title: str,
    body: str,
    *,
    state: str = "open",
    labels: list | None = None,
    state_reason: str = "",
) -> dict:
    """Фикстура issue для reconcile_request_ledger (как их отдаёт GitHub)."""
    return {
        "id": 9000 + number,
        "number": number,
        "title": title,
        "body": body,
        "state": state,
        "state_reason": state_reason,
        "labels": labels or [],
    }


def _make_ledger(
    issues: list[dict],
    *,
    alias: str = "",
    parent_repo: str = "o/core",
    parent_issue: int = 13,
):
    return tur.reconcile_request_ledger(
        issues,
        repo=parent_repo,
        alias=alias,
        parent_issue=parent_issue,
        parent_repo=parent_repo,
    )


class VerdictParseTest(unittest.TestCase):
    def test_plain_json(self) -> None:
        raw = json.dumps({
            "verdict": "new_tasks",
            "aligned_with_issue": True,
            "good": ["страница грузится"],
            "broken": [],
            "missing": ["rate limit"],
            "tasks": [{"title": "Добавить rate limit", "details": "429 на флуд",
                       "priority": "high", "from_issue": True}],
        })
        verdict = tu.parse_verdict(raw)
        self.assertEqual(verdict["verdict"], "new_tasks")
        self.assertEqual(len(verdict["tasks"]), 1)

    def test_markdown_wrapped_json(self) -> None:
        raw = "Вот моя оценка:\n```json\n{\"verdict\": \"done\", \"tasks\": []}\n```"
        self.assertEqual(tu.parse_verdict(raw)["verdict"], "done")

    def test_non_json_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            tu.parse_verdict("мне всё понравилось")

    def test_unknown_verdict_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            tu.parse_verdict('{"verdict": "вроде норм"}')

    def test_junk_tasks_dropped(self) -> None:
        raw = json.dumps({
            "verdict": "continue",
            "tasks": ["строка вместо объекта", {"details": "без title"}, None,
                      {"title": "нормальная", "details": "делать"}],
        })
        verdict = tu.parse_verdict(raw)
        self.assertEqual([t["title"] for t in verdict["tasks"]], ["нормальная"])


class CapTest(unittest.TestCase):
    """U1 (T37): контракт pick_queued_tasks изменён осознанно.

    Раньше cap обрезал сырой список задач ДО дедупа — дубли съедали
    MAX_TASKS_PER_RUN и следующая создаваемая задача терялась. Теперь
    pick_queued_tasks возвращает сырой список по приоритету без обрезки,
    а cap применяется в annotate_findings ПОСЛЕ дедупа (CountersCapTest).
    """

    def test_pick_queued_tasks_returns_all_sorted_by_priority(self) -> None:
        verdict = {"tasks": [
            {"title": "низкий", "priority": "low"},
            {"title": "высокий", "priority": "high"},
            {"title": "средний", "priority": "medium"},
        ]}
        old = tu.MAX_TASKS_PER_RUN
        try:
            tu.MAX_TASKS_PER_RUN = 1
            queued = tu.pick_queued_tasks(verdict)
        finally:
            tu.MAX_TASKS_PER_RUN = old
        # Кап больше не режет сырой список: все задачи доходят до annotate.
        self.assertEqual(
            [t["title"] for t in queued], ["высокий", "средний", "низкий"]
        )

    def test_cap_zero_does_not_truncate_raw_list(self) -> None:
        old = tu.MAX_TASKS_PER_RUN
        try:
            tu.MAX_TASKS_PER_RUN = 0
            self.assertEqual(
                [t["title"] for t in tu.pick_queued_tasks({"tasks": [{"title": "x"}]})],
                ["x"],
            )
        finally:
            tu.MAX_TASKS_PER_RUN = old


class FindingsAnnotationTest(unittest.TestCase):
    """T37 §2: Finding/badge_for/finding_counts/annotate_findings."""

    def test_badges_are_literal_from_spec(self) -> None:
        """U2: бейджи §2.5 дословно; рендер не расходится со status."""
        self.assertEqual(tu.badge_for("confirmed"), "[confirmed]")
        self.assertEqual(
            tu.badge_for("unverified", "URL unreachable"),
            "[unverified: URL unreachable]",
        )
        self.assertEqual(
            tu.badge_for("contradicted", "live 200"), "[contradicted by live 200]"
        )
        self.assertEqual(tu.badge_for("historical_url"), "[historical URL]")
        self.assertEqual(
            tu.badge_for("duplicate", witness="o/core#244"), "[duplicate of #244]"
        )
        self.assertEqual(tu.badge_for("created"), "[created]")
        self.assertEqual(tu.badge_for("would_create"), "[would create]")
        self.assertEqual(tu.badge_for("create_blocked"), "[create blocked]")
        # related_to_existing_repo — бейдж, не статус (§2.4)
        self.assertEqual(
            tu.badge_for("confirmed", "related_to_existing_repo"),
            "[related to existing repo]",
        )
        # closed+harness:retry: кандидат создаётся заново, но помечен [retry]
        self.assertEqual(
            tu.badge_for("created", "harness:retry", "o/core#77"), "[retry]"
        )
        self.assertEqual(tu.badge_for("duplicate_repeat"), "[duplicate repeat]")

    def test_finding_counts_derive_from_statuses(self) -> None:
        """TC12 (unit): единственная функция счётчиков — из статусов §1.2."""
        findings = [
            tu.Finding("broken-1", "broken", "a", "confirmed"),
            tu.Finding("missing-1", "missing", "c", "unverified", reason="URL unreachable"),
            tu.Finding("missing-2", "missing", "h", "contradicted", reason="live 200"),
            tu.Finding("missing-3", "missing", "u", "historical_url"),
            tu.Finding("task-1", "task", "A", "duplicate", witness="o/core#77"),
            tu.Finding("task-2", "task", "B", "created"),
            tu.Finding("task-3", "task", "C", "would_create"),
            tu.Finding("task-4", "task", "D", "create_blocked", reason="task cap reached"),
        ]
        self.assertEqual(tu.finding_counts(findings), {
            "mismatches": 1,
            "tasks_created": 1,
            "would_create": 1,
            "duplicates_suppressed": 1,
            "dropped": 2,
            "unverified": 1,
        })

    def test_broken_and_missing_never_get_duplicate_status(self) -> None:
        """T14/TC6: точный повтор broken -> duplicate_repeat, не duplicate."""
        verdict = {
            "verdict": "continue",
            "broken": ["кнопка сломана", "Кнопка СЛОМАНА!", "другое"],
            "missing": ["x", "x"],
            "tasks": [],
        }
        findings = tu.annotate_findings(verdict, None, dry_run=True)
        repeats = []
        for finding in findings:
            if finding.kind in ("broken", "missing"):
                self.assertNotEqual(finding.status, "duplicate")
            if finding.status == "duplicate_repeat":
                repeats.append(finding.text)
        self.assertEqual(repeats, ["Кнопка СЛОМАНА!", "x"])

    def test_exact_repeats_stay_in_list_and_are_not_counted(self) -> None:
        """T14/TC1/TC7: 2 одинаковые + 1 разная -> 3 строки, Расхождений: 2."""
        verdict = {
            "verdict": "continue",
            "broken": ["a", "a", "b"],
            "missing": [],
            "tasks": [],
        }
        findings = tu.annotate_findings(verdict, None, dry_run=True)
        self.assertEqual([f.id for f in findings], ["broken-1", "broken-2", "broken-3"])
        self.assertEqual(
            [f.status for f in findings], ["confirmed", "duplicate_repeat", "confirmed"]
        )
        counts = tu.finding_counts(findings)
        self.assertEqual(counts["mismatches"], 2)
        self.assertEqual(counts["duplicates_suppressed"], 0)

    def test_dispositions_annotate_status_reason_and_related_badge(self) -> None:
        """§2.2/§2.4: URL- и repo-дисклеймеры -> статусы; related — бейдж."""
        verdict = {
            "verdict": "continue",
            "broken": ["https://x.test/ лежит"],
            "missing": [
                "создать репозиторий",
                "кнопка создания репозитория",
                "новая фича",
            ],
            "tasks": [],
        }
        facts = {
            "live_url": "https://x.test/",
            "live_url_status": 200,
            "repo_exists": True,
        }
        dispositions = tu.finding_dispositions(verdict, facts)
        findings = tu.annotate_findings(
            verdict, None, dry_run=True, dispositions=dispositions
        )
        by_text = {finding.text: finding for finding in findings}
        self.assertEqual(by_text["https://x.test/ лежит"].status, "contradicted")
        self.assertEqual(
            by_text["https://x.test/ лежит"].badge, "[contradicted by live 200]"
        )
        self.assertEqual(by_text["создать репозиторий"].status, "contradicted")
        self.assertEqual(
            by_text["создать репозиторий"].badge, "[contradicted: existing repo]"
        )
        self.assertEqual(by_text["кнопка создания репозитория"].status, "confirmed")
        self.assertEqual(
            by_text["кнопка создания репозитория"].badge,
            "[related to existing repo]",
        )
        counts = tu.finding_counts(findings)
        self.assertEqual(counts["dropped"], 2)
        # related-находка остаётся confirmed (§2.4) и считается в Расхождений
        self.assertEqual(counts["mismatches"], 2)

    def test_tasks_annotated_witness_then_cap_after_dedup(self) -> None:
        """T15/TC4/TC8 (unit): дубль первым не съедает кап; overflow blocked."""
        ledger = _make_ledger([
            _open_request(77, "[test-user] Дубль", "Родитель: o/core#13\n\n## Что сделать\nуже есть"),
        ])
        verdict = {
            "verdict": "new_tasks",
            "tasks": [
                {"title": "Дубль", "details": "уже есть", "priority": "high"},
                {"title": "Задача B", "details": "сделать B", "priority": "medium"},
                {"title": "Задача C", "details": "сделать C", "priority": "low"},
            ],
        }
        results: dict[int, tur.DuplicateResult] = {}
        created: list[int] = []
        old = tu.MAX_TASKS_PER_RUN
        try:
            tu.MAX_TASKS_PER_RUN = 1
            findings = tu.annotate_findings(
                verdict,
                ledger,
                dry_run=False,
                create_issue_cb=lambda index, task, identity, title, labels:
                    created.append(index),
                results_by_index=results,
            )
        finally:
            tu.MAX_TASKS_PER_RUN = old
        task_statuses = [f.status for f in findings if f.kind == "task"]
        self.assertEqual(task_statuses, ["duplicate", "created", "create_blocked"])
        self.assertEqual(
            [f.reason for f in findings if f.kind == "task"][2], "task cap reached"
        )
        # cap=1 после дедупа: создан только B (индекс 1)
        self.assertEqual(created, [1])
        self.assertEqual(set(results), {0})
        self.assertEqual(results[0].duplicate_of, "o/core#77")

    def test_retry_candidate_gets_retry_badge_and_still_created(self) -> None:
        """TC14 (unit): closed+harness:retry — не witness; кандидат [retry]."""
        ledger = _make_ledger([
            _open_request(
                77, "[test-user] Дубль", "Родитель: o/core#13\n\n## Что сделать\nуже есть",
                state="closed", state_reason="completed",
                labels=[{"name": "harness:retry"}],
            ),
        ])
        self.assertEqual(len(ledger.retries), 1)
        self.assertEqual(len(ledger.comparable), 0)
        verdict = {
            "verdict": "new_tasks",
            "tasks": [{"title": "Дубль", "details": "заново", "priority": "high"}],
        }
        created: list[int] = []
        findings = tu.annotate_findings(
            verdict, ledger, dry_run=False,
            create_issue_cb=lambda index, *rest: created.append(index),
        )
        finding = findings[-1]
        self.assertEqual(finding.status, "created")
        self.assertEqual(finding.badge, "[retry]")
        self.assertEqual(finding.witness, "o/core#77")
        self.assertEqual(finding.reason, "harness:retry")
        self.assertEqual(created, [0])

    def test_reconcile_failure_blocks_all_tasks(self) -> None:
        """§2.7/TC8: ledger None -> create_blocked у всех, cb не зовётся."""
        verdict = {
            "verdict": "new_tasks",
            "tasks": [{"title": "x", "priority": "high"}, {"title": "y"}],
        }
        created: list[Any] = []
        findings = tu.annotate_findings(
            verdict, None, dry_run=False,
            create_issue_cb=lambda *args: created.append(args),
        )
        self.assertEqual([f.status for f in findings], ["create_blocked", "create_blocked"])
        self.assertTrue(all(f.reason for f in findings))
        self.assertEqual(created, [])

    def test_dry_run_would_create_and_no_cb_call(self) -> None:
        """TC3 (unit): dry-run -> would_create/overflow blocked, ноль записей."""
        ledger = _make_ledger([])
        verdict = {
            "verdict": "new_tasks",
            "tasks": [
                {"title": "B", "priority": "high"},
                {"title": "C", "priority": "low"},
            ],
        }
        old = tu.MAX_TASKS_PER_RUN
        try:
            tu.MAX_TASKS_PER_RUN = 1

            def no_create(*args: Any) -> None:
                raise AssertionError("cb must not run in dry-run")

            findings = tu.annotate_findings(
                verdict, ledger, dry_run=True, create_issue_cb=no_create
            )
        finally:
            tu.MAX_TASKS_PER_RUN = old
        task_findings = [f for f in findings if f.kind == "task"]
        self.assertEqual([f.status for f in task_findings], ["would_create", "create_blocked"])
        self.assertEqual([f.badge for f in task_findings], ["[would create]", "[create blocked]"])

    def test_live_without_create_cb_is_fail_closed(self) -> None:
        """Живой прогон без колбэка: создание запрещено, а не «created» вслепую."""
        ledger = _make_ledger([])
        verdict = {"verdict": "new_tasks", "tasks": [{"title": "B", "details": "d"}]}
        findings = tu.annotate_findings(verdict, ledger, dry_run=False)
        self.assertEqual(
            [(f.status, f.reason) for f in findings],
            [("create_blocked", "create unavailable")],
        )
        self.assertEqual(tu.finding_counts(findings)["tasks_created"], 0)

    def test_identical_task_in_one_run_is_not_created_twice(self) -> None:
        """Повтор внутри прогона: второй POST нет, слот капа не съедается."""
        ledger = _make_ledger([])
        verdict = {
            "verdict": "new_tasks",
            "tasks": [
                {"title": "B", "details": "d"},
                {"title": "B", "details": "d"},
                {"title": "C", "details": "other"},
            ],
        }
        created_titles: list[str] = []
        old = tu.MAX_TASKS_PER_RUN
        try:
            tu.MAX_TASKS_PER_RUN = 2
            findings = tu.annotate_findings(
                verdict, ledger, dry_run=False,
                create_issue_cb=lambda index, task, *rest:
                    created_titles.append(task["title"]),
            )
        finally:
            tu.MAX_TASKS_PER_RUN = old
        self.assertEqual(
            [f.status for f in findings],
            ["created", "duplicate_repeat", "created"],
        )
        self.assertEqual(created_titles, ["B", "C"])
        self.assertEqual(tu.finding_counts(findings)["tasks_created"], 2)

    def test_identical_duplicate_tasks_are_counted_once(self) -> None:
        """§2.5: точный повтор duplicate-задачи -> duplicate_repeat, не счётчик."""
        ledger = _make_ledger([
            _open_request(
                77, "[test-user] A", "Родитель: o/core#13\n\n## Что сделать\nd"
            ),
        ])
        verdict = {
            "verdict": "new_tasks",
            "tasks": [
                {"title": "A", "details": "d"},
                {"title": "A", "details": "d"},
            ],
        }
        findings = tu.annotate_findings(verdict, ledger, dry_run=True)
        self.assertEqual(
            [f.status for f in findings], ["duplicate", "duplicate_repeat"]
        )
        self.assertEqual(
            [f.badge for f in findings],
            ["[duplicate of #77]", "[duplicate repeat]"],
        )
        self.assertEqual(tu.finding_counts(findings)["duplicates_suppressed"], 1)

    def test_candidates_created_in_priority_order(self) -> None:
        """Создание — по приоритету (high раньше low), список — в исходном порядке."""
        ledger = _make_ledger([])
        verdict = {
            "verdict": "new_tasks",
            "tasks": [
                {"title": "low1", "details": "x", "priority": "low"},
                {"title": "high1", "details": "y", "priority": "high"},
            ],
        }
        created_titles: list[str] = []
        old = tu.MAX_TASKS_PER_RUN
        try:
            tu.MAX_TASKS_PER_RUN = 2
            findings = tu.annotate_findings(
                verdict, ledger, dry_run=False,
                create_issue_cb=lambda index, task, *rest:
                    created_titles.append(task["title"]),
            )
        finally:
            tu.MAX_TASKS_PER_RUN = old
        self.assertEqual(created_titles, ["high1", "low1"])
        self.assertEqual([f.text for f in findings], ["low1", "high1"])


class FindingsArtifactTest(unittest.TestCase):
    """T37 §5: test-user-findings.json — единственный writer, идемпотентность."""

    def test_dict_findings_are_coerced_with_badges(self) -> None:
        """Артефактная (dict) форма находок считается и рендерится без падений."""
        dicts = [
            {"id": "broken-1", "kind": "broken", "text": "a", "status": "confirmed"},
            {"id": "task-1", "kind": "task", "text": "B", "status": "created"},
        ]
        self.assertEqual(tu.finding_counts(dicts)["mismatches"], 1)
        self.assertEqual(tu.finding_counts(dicts)["tasks_created"], 1)
        verdict = tu.parse_verdict(json.dumps({
            "verdict": "new_tasks", "broken": ["a"], "tasks": [{"title": "B"}],
        }))
        text = tu.render_comment(
            verdict, live_url="https://x.test/", shots=[], findings=dicts,
        )
        self.assertIn("- a [confirmed]", text)
        self.assertIn("[created]", text)

    def test_single_writer_and_idempotent_bytes(self) -> None:
        """TC11: оба вызова (finally + конец main) байт-в-байт одинаковы."""
        findings = [
            tu.Finding("broken-1", "broken", "a", "confirmed", badge="[confirmed]"),
            tu.Finding(
                "task-1", "task", "A", "duplicate", reason="closed_done",
                witness="o/core#286", badge="[duplicate of #286]",
            ),
        ]
        counts = tu.finding_counts(findings)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            first = tu._write_run_artifacts(
                out, parent_repo="o/core", ledger_view=None, ledger_error="",
                duplicate_results=(), dry_run=False, findings=findings, counts=counts,
            )
            blob = {p.name: p.read_bytes() for p in sorted(out.glob("*.json"))}
            second = tu._write_run_artifacts(
                out, parent_repo="o/core", ledger_view=None, ledger_error="",
                duplicate_results=(), dry_run=False, findings=findings, counts=counts,
            )
            again = {p.name: p.read_bytes() for p in sorted(out.glob("*.json"))}
        self.assertEqual(blob, again)
        self.assertEqual(
            [p.name for p in first],
            ["test-user-ledger.json", "test-user-dedup.json", "test-user-findings.json"],
        )
        self.assertEqual([p.name for p in second], [p.name for p in first])
        data = json.loads(blob["test-user-findings.json"].decode("utf-8"))
        self.assertEqual(data["version"], 1)
        self.assertEqual(data["counts"], counts)
        self.assertEqual(data["findings"][1]["badge"], "[duplicate of #286]")
        self.assertEqual(data["findings"][1]["witness"], "o/core#286")

    def test_empty_findings_form_on_run_error(self) -> None:
        """U3/TC10: вердикта нет -> пустая форма с error, счётчики нули."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            tu._write_run_artifacts(
                out, parent_repo="o/core", ledger_view=None, ledger_error="",
                duplicate_results=(), dry_run=False, findings=(),
                run_error="RuntimeError: llm exploded",
            )
            data = json.loads(
                (out / "test-user-findings.json").read_text(encoding="utf-8")
            )
        self.assertEqual(data["findings"], [])
        self.assertIn("llm exploded", data["error"])
        self.assertEqual(data["counts"], {
            "mismatches": 0, "tasks_created": 0, "would_create": 0,
            "duplicates_suppressed": 0, "dropped": 0, "unverified": 0,
        })


class RenderTest(unittest.TestCase):
    def test_comment_sections_and_marker(self) -> None:
        verdict = tu.parse_verdict(json.dumps({
            "verdict": "continue",
            "aligned_with_issue": False,
            "good": ["страница открывается"],
            "broken": ["кнопка Retry ничего не делает"],
            "missing": ["обработка 429"],
            "tasks": [{"title": "починить Retry", "details": "клик -> retry",
                       "priority": "high"}],
        }))
        text = tu.render_comment(verdict, live_url="https://x.test/", shots=[])
        self.assertIn("остались пробелы", text)
        self.assertIn("нет — есть расхождения", text)
        self.assertIn("### Сломано/раздражает", text)
        self.assertIn("кнопка Retry ничего не делает", text)
        self.assertIn("<!-- harness-test-user v1 -->", text)

    def test_done_verdict_header(self) -> None:
        verdict = tu.parse_verdict('{"verdict": "done"}')
        text = tu.render_comment(verdict, live_url="https://x.test/", shots=[])
        self.assertIn("соответствует изначальному ишью", text)

    def test_findings_mode_badges_summary_and_suppression(self) -> None:
        """T37 §4.5: бейджи, witness-ссылка, строка подавления, сводка."""
        verdict = tu.parse_verdict(json.dumps({
            "verdict": "new_tasks",
            "good": ["ок"],
            "broken": ["кнопка сломана"],
            "missing": [],
            "tasks": [
                {"title": "Дубль", "details": "уже есть", "priority": "high"},
                {"title": "Задача B", "details": "сделать", "priority": "medium"},
            ],
        }))
        findings = [
            tu.Finding("broken-1", "broken", "кнопка сломана", "confirmed", badge="[confirmed]"),
            tu.Finding("task-1", "task", "Дубль", "duplicate", reason="open_key",
                       witness="o/core#77", badge="[duplicate of #77]"),
            tu.Finding("task-2", "task", "Задача B", "created", badge="[created]"),
        ]
        text = tu.render_comment(
            verdict, live_url="https://x.test/", shots=[], findings=findings,
            counts=tu.finding_counts(findings),
            duplicates=[{
                "duplicate_of": "o/core#77", "state": "open", "state_reason": "",
                "completed": False, "retry": False,
                "url": "https://github.com/o/core/issues/77",
            }],
        )
        self.assertIn("- кнопка сломана [confirmed]", text)
        self.assertIn("[duplicate of #77] → o/core#77", text)
        self.assertIn(
            "- Подавлено как дубль: **Дубль** → o/core#77 (state=open, "
            "state_reason=, completed=false, retry=false, "
            "https://github.com/o/core/issues/77)",
            text,
        )
        self.assertIn("- **Задача B** (medium): сделать [created]", text)
        self.assertIn("### Сводка прогона", text)
        self.assertIn("- Расхождений: 1", text)
        self.assertIn("- Новых задач: 1", text)
        self.assertIn("- Подавлено дублей: 1", text)
        self.assertIn("- Отброшено: 0", text)
        self.assertIn("- Не проверено: 0", text)
        self.assertIn("- Подавлено: o/core#77", text)
        self.assertIn("- URL: https://x.test/", text)
        self.assertNotIn("- Retry:", text)

    def test_findings_mode_prints_all_without_truncation(self) -> None:
        """TC13: 13+ находок — все напечатаны, без срезки [:12]."""
        verdict = tu.parse_verdict(json.dumps({
            "verdict": "continue",
            "broken": [f"поломка номер {i}" for i in range(13)],
            "tasks": [],
        }))
        findings = tu.annotate_findings(verdict, None, dry_run=True)
        text = tu.render_comment(
            verdict, live_url="https://x.test/", shots=[], findings=findings
        )
        for i in range(13):
            self.assertIn(f"- поломка номер {i} [confirmed]", text)
        self.assertEqual(tu.finding_counts(findings)["mismatches"], 13)

    def test_legacy_mode_without_findings_has_no_badges_or_summary(self) -> None:
        """Совместимый режим (findings не передан): без бейджей/сводки."""
        verdict = tu.parse_verdict(json.dumps({
            "verdict": "continue",
            "broken": [f"поломка {i}" for i in range(13)],
            "tasks": [],
        }))
        text = tu.render_comment(verdict, live_url="https://x.test/", shots=[])
        for i in range(13):
            self.assertIn(f"- поломка {i}", text)
        self.assertNotIn("### Сводка прогона", text)
        self.assertNotIn("[confirmed]", text)


class TaskBodyTest(unittest.TestCase):
    def test_body_links_parent(self) -> None:
        body = tu.task_body(
            {"title": "t", "details": "d", "priority": "high"},
            parent_issue=13, parent_repo="o/core",
        )
        self.assertIn("o/core#13", body)
        self.assertIn("Done when", body)
        self.assertIn("high", body)


class SpecTest(unittest.TestCase):
    def test_render_spec_captures_requirements(self) -> None:
        issue = {"title": "[sandbox] Fix whitescreen", "body": "Требования:\n- base path\n- /api/chat"}
        spec = tu.render_spec(issue, verdict={"good": ["страница грузится"]})
        self.assertIn("# SPEC: требования проекта", spec)
        self.assertIn("[sandbox] Fix whitescreen", spec)
        self.assertIn("- base path", spec)
        self.assertIn("Подтверждённо работает", spec)
        self.assertIn("страница грузится", spec)
        self.assertNotIn("```json", spec)

    def test_create_spec_pr_puts_file_on_branch(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        class FakeGH:
            def get_file(self, repo, path, ref="main"):
                return None

            def _request(self, method, path, data=None):
                calls.append((method, path, data))
                if method == "GET" and "/git/ref/heads/" in path:
                    return {"object": {"sha": "a" * 40}}
                if method == "POST" and path.endswith("/git/refs"):
                    return {"ref": data["ref"]}
                if method == "GET" and "/contents/SPEC.md" in path:
                    raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
                if method == "PUT" and "/contents/SPEC.md" in path:
                    return {"commit": {"sha": "c" * 40}}
                if method == "GET" and path.endswith("/pulls?state=open&head=o:harness/spec-13"):
                    return []
                if method == "POST" and path.endswith("/pulls"):
                    return {"number": 7}
                raise AssertionError(f"unexpected {method} {path}")

        result = tu.create_spec_pr(
            FakeGH(),  # type: ignore[arg-type]
            target_repo="o/sandbox",
            base_branch="main",
            spec_content="# SPEC",
            source_issue=13,
        )
        # Стабильная ветка: без метки времени — повторный вердикт обновляет её,
        # а не создаёт новую (иначе плодились дубли PR).
        self.assertEqual(result["branch"], "harness/spec-13")
        self.assertEqual(result["commit"], "c" * 40)
        self.assertEqual(result["pr"], 7)
        methods = [(m, p) for m, p, _ in calls]
        self.assertIn(("POST", "/repos/o/sandbox/git/refs"), methods)
        self.assertIn(("PUT", "/repos/o/sandbox/contents/SPEC.md"), methods)
        self.assertIn(("POST", "/repos/o/sandbox/pulls"), methods)
        # ветка создана от base main
        ref_call = next(c for c in calls if c[1].endswith("/git/refs"))
        self.assertEqual(ref_call[2]["sha"], "a" * 40)

    def test_create_spec_pr_skips_when_spec_already_matches(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        class FakeGH:
            def get_file(self, repo, path, ref="main"):
                return "# SPEC\n"

            def _request(self, method, path, data=None):
                calls.append((method, path, data))
                raise AssertionError(f"unexpected {method} {path}")

        result = tu.create_spec_pr(
            FakeGH(),  # type: ignore[arg-type]
            target_repo="o/sandbox",
            base_branch="main",
            spec_content="# SPEC\n",
            source_issue=13,
        )
        self.assertTrue(result["skipped"])
        self.assertIsNone(result["pr"])
        self.assertEqual(calls, [])

    def test_create_spec_pr_sends_sha_when_file_exists(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        class FakeGH:
            def get_file(self, repo, path, ref="main"):
                return "# SPEC old\n"

            def _request(self, method, path, data=None):
                calls.append((method, path, data))
                if method == "GET" and "/git/ref/heads/" in path:
                    return {"object": {"sha": "a" * 40}}
                if method == "POST" and path.endswith("/git/refs"):
                    return {"ref": data["ref"]}
                if method == "GET" and "/contents/SPEC.md" in path:
                    # файл уже есть в ветке -> нужен blob sha, иначе GitHub 422
                    return {"sha": "blob-sha-123"}
                if method == "PUT" and "/contents/SPEC.md" in path:
                    return {"commit": {"sha": "c" * 40}}
                if method == "GET" and "/pulls?state=open" in path:
                    return []
                if method == "POST" and path.endswith("/pulls"):
                    return {"number": 8}
                raise AssertionError(f"unexpected {method} {path}")

        result = tu.create_spec_pr(
            FakeGH(),  # type: ignore[arg-type]
            target_repo="o/sandbox",
            base_branch="main",
            spec_content="# SPEC new\n",
            source_issue=13,
        )
        put = next(c for c in calls if c[0] == "PUT")
        self.assertEqual(put[2]["sha"], "blob-sha-123")
        self.assertEqual(result["pr"], 8)

    def test_create_spec_pr_does_not_duplicate_open_pr(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        class FakeGH:
            def get_file(self, repo, path, ref="main"):
                return None

            def _request(self, method, path, data=None):
                calls.append((method, path, data))
                if method == "GET" and "/git/ref/heads/" in path:
                    return {"object": {"sha": "a" * 40}}
                if method == "POST" and path.endswith("/git/refs"):
                    raise urllib.error.HTTPError(path, 422, "already exists", None, None)
                if method == "GET" and "/contents/SPEC.md" in path:
                    raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
                if method == "PUT" and "/contents/SPEC.md" in path:
                    return {"commit": {"sha": "c" * 40}}
                if method == "GET" and "/pulls?state=open" in path:
                    return [{"number": 11}]
                if method == "POST" and path.endswith("/pulls"):
                    raise AssertionError("дубликат PR создавать нельзя")
                raise AssertionError(f"unexpected {method} {path}")

        result = tu.create_spec_pr(
            FakeGH(),  # type: ignore[arg-type]
            target_repo="o/sandbox",
            base_branch="main",
            spec_content="# SPEC\n",
            source_issue=13,
        )
        self.assertEqual(result["pr"], 11)
        self.assertTrue(result["updated"])
        self.assertFalse(
            any(m == "POST" and p.endswith("/pulls") for m, p, _ in calls)
        )

    def test_create_spec_pr_resets_stale_branch_to_base(self) -> None:
        """Ветка SPEC пересобирается от base — иначе PR конфликтует с main.

        Живой повод (2026-12-08): harness-sandbox#15 — ветка `harness/spec-13`
        осталась на старом base, снимок лёг поверх него, PR был `dirty`
        (mergeable_state=dirty) и снимок терялся. Теперь ветка сбрасывается на
        актуальный base, и PR снова одно-коммитный.
        """
        calls: list[tuple[str, str, dict | None]] = []

        class FakeGH:
            def get_file(self, repo, path, ref="main"):
                return "# SPEC old\n"

            def _request(self, method, path, data=None):
                calls.append((method, path, data))
                if method == "GET" and path.endswith("/git/ref/heads/main"):
                    return {"object": {"sha": "b" * 40}}
                if method == "POST" and path.endswith("/git/refs"):
                    raise urllib.error.HTTPError(path, 422, "already exists", None, None)
                if method == "GET" and path.endswith("/git/ref/heads/harness/spec-13"):
                    return {"object": {"sha": "s" * 40}}
                if method == "PATCH" and "/git/refs/heads/harness/spec-13" in path:
                    return {"object": {"sha": "b" * 40}}
                if method == "GET" and "/contents/SPEC.md" in path:
                    return {"sha": "blob-sha-123"}
                if method == "PUT" and "/contents/SPEC.md" in path:
                    return {"commit": {"sha": "c" * 40}}
                if method == "GET" and "/pulls?state=open" in path:
                    return []
                if method == "POST" and path.endswith("/pulls"):
                    return {"number": 12}
                raise AssertionError(f"unexpected {method} {path}")

        result = tu.create_spec_pr(
            FakeGH(),  # type: ignore[arg-type]
            target_repo="o/sandbox",
            base_branch="main",
            spec_content="# SPEC new\n",
            source_issue=13,
        )
        self.assertEqual(result["pr"], 12)
        methods = [(m, p) for m, p, _ in calls]
        self.assertIn(("PATCH", "/repos/o/sandbox/git/refs/heads/harness/spec-13"), methods)
        # сброс на актуальный base (sha main), force=True
        patch = next(c for c in calls if c[0] == "PATCH")
        self.assertEqual(patch[2], {"sha": "b" * 40, "force": True})
        # сброс ДО записи файла: иначе коммит лёг бы на старый base
        self.assertLess(methods.index(("PATCH", "/repos/o/sandbox/git/refs/heads/harness/spec-13")),
                        methods.index(("PUT", "/repos/o/sandbox/contents/SPEC.md")))

    def test_create_spec_pr_survives_forbidden_branch_reset(self) -> None:
        """Нет прав на force-update — шаг не роняет весь прогон."""
        calls: list[tuple[str, str, dict | None]] = []

        class FakeGH:
            def get_file(self, repo, path, ref="main"):
                return "# SPEC old\n"

            def _request(self, method, path, data=None):
                calls.append((method, path, data))
                if method == "GET" and path.endswith("/git/ref/heads/main"):
                    return {"object": {"sha": "b" * 40}}
                if method == "POST" and path.endswith("/git/refs"):
                    raise urllib.error.HTTPError(path, 422, "already exists", None, None)
                if method == "GET" and path.endswith("/git/ref/heads/harness/spec-13"):
                    return {"object": {"sha": "s" * 40}}
                if method == "PATCH":
                    raise urllib.error.HTTPError(path, 403, "Forbidden", None, None)
                if method == "GET" and "/contents/SPEC.md" in path:
                    return {"sha": "blob-sha-123"}
                if method == "PUT" and "/contents/SPEC.md" in path:
                    return {"commit": {"sha": "c" * 40}}
                if method == "GET" and "/pulls?state=open" in path:
                    return []
                if method == "POST" and path.endswith("/pulls"):
                    return {"number": 12}
                raise AssertionError(f"unexpected {method} {path}")

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            result = tu.create_spec_pr(
                FakeGH(),  # type: ignore[arg-type]
                target_repo="o/sandbox",
                base_branch="main",
                spec_content="# SPEC new\n",
                source_issue=13,
            )
        self.assertEqual(result["pr"], 12)
        self.assertIn("не удалось пересобрать", stderr.getvalue())


class SpecMergeNoteTest(unittest.TestCase):
    """Комментарий о судьбе SPEC PR должен совпадать с фактом."""

    def test_merged_snapshot_supervises_from_spec(self) -> None:
        note = tu.render_spec_merge_note(
            {"pr": 24, "merged": True, "branch": "harness/spec-13"}
        )
        self.assertIn("слит автоматически", note)
        self.assertIn("надзор живого проекта идёт от этого SPEC.md", note)

    def test_skipped_snapshot_supervises_from_spec(self) -> None:
        note = tu.render_spec_merge_note(
            {"skipped": True, "reason": "SPEC.md уже совпадает с требуемым снимком"}
        )
        self.assertIn("уже совпадает", note)
        self.assertIn("надзор живого проекта идёт от этого SPEC.md", note)

    def test_closed_pr_does_not_claim_spec_is_in_project(self) -> None:
        """Живой повод (2026-12-08): PR #15 закрыли без merge, а в issue было
        написано «надзор идёт от этого SPEC.md» — надзор шёл от старого файла.
        """
        note = tu.render_spec_merge_note(
            {"pr": 15, "merge_dispatched": True, "state": "closed",
             "branch": "harness/spec-13"}
        )
        self.assertIn("PR закрыт без merge", note)
        self.assertNotIn("надзор живого проекта идёт от этого SPEC.md", note)
        self.assertIn("Новый снимок в проекте пока не появился", note)

    def test_merge_error_does_not_claim_spec_is_in_project(self) -> None:
        note = tu.render_spec_merge_note(
            {"pr": 15, "merge_error": "403 Forbidden", "branch": "harness/spec-13"}
        )
        self.assertIn("merge не выполнен", note)
        self.assertNotIn("надзор живого проекта идёт от этого SPEC.md", note)

    def test_unconfirmed_merge_is_not_reported_as_merged(self) -> None:
        note = tu.render_spec_merge_note(
            {"pr": 15, "merge_dispatched": True, "state": "open",
             "branch": "harness/spec-13"}
        )
        self.assertIn("результат не подтверждён", note)
        self.assertNotIn("слит автоматически", note)
        self.assertIn("Новый снимок в проекте пока не появился", note)


class FallbackChainTest(unittest.TestCase):
    def setUp(self) -> None:
        self.calls: list[str] = []

    def fake_call(self, content_by_model: dict[str, str | Exception]):
        def _call(api_key, *, prompt, issue_text, screenshots, model, evidence="",
                  digest="", timeout=180, attach_images=True):
            self.calls.append(model)
            value = content_by_model[model]
            if isinstance(value, Exception):
                raise value
            return value
        return _call

    def test_empty_content_falls_to_next_model(self) -> None:
        content = {"vl": "", "text": '{"verdict": "done", "tasks": []}'}
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=self.fake_call(content)):
            raw, used, errors = tu.review_with_fallback(
                "key", prompt="p", issue_text="i", screenshots=[], html=b"<html></html>",
                models=["vl", "text"], is_valid=tu.verdict_is_parseable,
            )
        self.assertEqual(used, "text")
        self.assertEqual(errors, ["vl: empty content"])
        self.assertEqual(self.calls, ["vl", "text"])

    def test_unparseable_verdict_falls_to_next_model(self) -> None:
        content = {"a": "Мне всё понравилось", "b": '{"verdict": "continue"}'}
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=self.fake_call(content)):
            raw, used, errors = tu.review_with_fallback(
                "key", prompt="p", issue_text="i", screenshots=[], html=b"",
                models=["a", "b"], is_valid=tu.verdict_is_parseable,
            )
        self.assertEqual(used, "b")
        self.assertTrue(any("unparseable" in e for e in errors))

    def test_all_models_failed_raises_with_errors(self) -> None:
        content = {"a": "", "b": mock.sentinel.call}  # b кидает сетевую ошибку
        def fake(cmd, **kwargs):
            pass
        with mock.patch.object(
            tu, "nvidia_vision_call",
            side_effect=[
                "",  # a: пустой content
                __import__("urllib").error.URLError("boom"),  # b: сетевая ошибка
                __import__("urllib").error.URLError("boom"),  # b: retry (сеть retryable)
            ],
        ), mock.patch.object(tu, "_sleep"):
            with self.assertRaisesRegex(RuntimeError, "all review models failed"):
                tu.review_with_fallback(
                    "key", prompt="p", issue_text="i", screenshots=[], html=b"",
                    models=["a", "b"],
                )

    def test_vision_model_gets_images_text_model_gets_digest(self) -> None:
        seen: dict[str, list] = {}

        calls: list[str] = []

        def _call(api_key, *, prompt, issue_text, screenshots, model, evidence="",
                  digest="", timeout=180, attach_images=True):
            seen[model] = list(screenshots)
            calls.append(model)
            # Первая (vision) модель возвращает прозу (невалидный вердикт) ->
            # цепочка идёт дальше; вторая отвечает валидным JSON.
            return "мне всё понравилось" if len(calls) == 1 else '{"verdict": "done"}'

        with mock.patch.object(tu, "nvidia_vision_call", side_effect=_call):
            raw, used, errors = tu.review_with_fallback(
                "key", prompt="p", issue_text="i",
                screenshots=[Path("x.png")], html=b"",
                models=["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/moonshotai/kimi-k3.1-pro"],
                is_valid=tu.verdict_is_parseable,
            )
        self.assertEqual(used, "nvidia/moonshotai/kimi-k3.1-pro")
        self.assertEqual(list(seen), [
            "nvidia/nemotron-3-ultra-550b-a55b",
            "nvidia/moonshotai/kimi-k3.1-pro",
        ])
        self.assertEqual(seen, {
            "nvidia/nemotron-3-ultra-550b-a55b": [Path("x.png")],
            "nvidia/moonshotai/kimi-k3.1-pro": [Path("x.png")],
        })
        self.assertTrue(any("unparseable" in e for e in errors))


class HtmlDigestTest(unittest.TestCase):
    def test_digest_extracts_title_headings_and_text(self) -> None:
        html = (b"<html><head><title>AI Chat</title></head><body>"
                b"<h1>Welcome</h1><button>Retry</button>"
                b"<script>var secret='nope';</script><p>Hello world</p></body></html>")
        digest = tu.html_digest(html)
        self.assertIn("page title: AI Chat", digest)
        self.assertIn("h1: Welcome", digest)
        self.assertIn("button: Retry", digest)
        self.assertIn("Hello world", digest)
        self.assertNotIn("nope", digest)

    def test_digest_is_bounded(self) -> None:
        digest = tu.html_digest(b"<p>" + b"x" * 200000 + b"</p>")
        self.assertLessEqual(len(digest), 5000)


class ModelChainTest(unittest.TestCase):
    def test_default_chain_models_exist_in_harness_chain(self) -> None:
        """ID моделей должны совпадать с model_chain.json (без лишних префиксов).

        Регрессия: префикс 'nvidia/' от OpenCode попадал в ID для API NVIDIA
        (moonshotai/kimi-k3.1-pro превратился в nvidia/moonshotai/... -> 404).
        """
        chain = json.loads((SCRIPTS / "model_chain.json").read_text(encoding="utf-8"))
        known = {route["model"] for route in chain}
        # Test-user — отдельный контур со vision-моделью: nemotron-vl и kimi
        # сознательно остаются здесь и не обязаны входить в агентскую цепочку
        # (владелец убрал их из неё 2026-12-21). ID по-прежнему сверяем с
        # известными валидными id, чтобы поймать регрессию префикса `nvidia/`.
        vision_only = {
            "nvidia/nemotron-3-ultra-550b-a55b",
            "moonshotai/kimi-k3.1-pro",
        }
        for model in filter(None, tu.DEFAULT_MODEL_CHAIN.split(",")):
            model = model.strip()
            self.assertTrue(
                model in known or model in vision_only,
                f"model {model} not in agent chain nor in test-user vision allowlist",
            )

    def test_default_chain_skips_retired_models(self) -> None:
        """Снятая провайдером модель не должна оставаться в fallback-цепочке.

        Регрессия live run 50422936582: mistral-large-4 отвечал HTTP 410 Gone,
        тратя попытку цепочки впустую.
        """
        retired = {"mistralai/mistral-large-4-1t-a52b"}
        for model in filter(None, tu.DEFAULT_MODEL_CHAIN.split(",")):
            self.assertNotIn(model.strip(), retired, model)

    def test_review_budget_is_enough_for_reasoning_model(self) -> None:
        self.assertGreaterEqual(tu.REVIEW_MAX_TOKENS, 4096)


class RequirementsSourceTest(unittest.TestCase):
    """§2.8 / T18: founding-issue state решает, что authoritative."""

    def test_t18_closed_founding_issue_with_target_token_uses_spec(self) -> None:
        """T18-2: founding closed + TARGET_TOKEN + SPEC → source = SPEC.md."""

        class IssueGH:
            def get_file(self, repo, path, ref="main"):
                raise AssertionError("issue token must not read target SPEC.md")

            def get_issue(self, repo, number):
                assert repo == "o/core" and number == 13
                return {"state": "closed", "title": "t", "body": "b"}

        class SpecGH:
            def get_file(self, repo, path, ref="main"):
                assert repo == "o/sandbox" and path == "SPEC.md" and ref == "main"
                return "# SPEC: требования проекта\n- base path"

        text, source = tu.requirements_source(
            IssueGH(),  # type: ignore[arg-type]
            issue_repo="o/core",
            issue=13,
            spec_repo="o/sandbox",
            spec_gh=SpecGH(),  # type: ignore[arg-type]
        )
        self.assertEqual(text, "# SPEC: требования проекта\n- base path")
        self.assertEqual(source, "SPEC.md из o/sandbox@main (founding issue closed)")

    def test_t18_open_founding_issue_is_authoritative_spec_not_read(self) -> None:
        """T18-1: founding open + SPEC есть → source = issue, GET SPEC не идёт."""

        class GH:
            def get_file(self, repo, path, ref="main"):
                raise AssertionError(
                    "SPEC.md must not be read while founding issue is open"
                )

            def get_issue(self, repo, number):
                return {"state": "open", "title": "[sandbox] fix", "body": "требования"}

        text, source = tu.requirements_source(
            GH(),  # type: ignore[arg-type]
            issue_repo="o/core",
            issue=13,
            spec_repo="o/sandbox",
            spec_gh=GH(),  # type: ignore[arg-type]
        )
        self.assertEqual(text, "# [sandbox] fix\n\nтребования")
        self.assertEqual(source, "issue o/core#13 (open)")

    def test_t18_closed_founding_issue_without_target_token_skips_spec(self) -> None:
        """T18-3: founding closed без TARGET_TOKEN → issue + unavailable, без GET."""

        class GH:
            def get_file(self, repo, path, ref="main"):
                raise AssertionError("no TARGET_TOKEN: SPEC must not be requested")

            def get_issue(self, repo, number):
                return {"state": "closed", "title": "t", "body": "b"}

        text, source = tu.requirements_source(
            GH(),  # type: ignore[arg-type]
            issue_repo="o/core",
            issue=5,
            spec_repo="o/sandbox",
        )
        self.assertEqual(text, "# t\n\nb")
        self.assertEqual(
            source, "issue o/core#5 (SPEC.md unavailable: no TARGET_TOKEN)"
        )

    def test_missing_spec_falls_back_to_issue_through_issue_client(self) -> None:
        """target-клиент без SPEC.md не мешает fallback на issue-репо."""

        class SpecGH:
            def get_file(self, repo, path, ref="main"):
                return None

        class IssueGH:
            def get_file(self, repo, path, ref="main"):
                raise AssertionError("spec client is the one to ask for SPEC")

            def get_issue(self, repo, number):
                return {"state": "closed", "title": "t", "body": "b"}

        text, source = tu.requirements_source(
            IssueGH(),  # type: ignore[arg-type]
            issue_repo="o/core",
            issue=5,
            spec_repo="o/sandbox",
            spec_gh=SpecGH(),  # type: ignore[arg-type]
        )
        self.assertEqual(text, "# t\n\nb")
        self.assertEqual(source, "issue o/core#5 (SPEC.md unavailable: error)")

    def test_spec_read_error_falls_back_to_issue(self) -> None:
        """Ошибка чтения SPEC.md fail-soft: ревью от issue, прогон не падает."""

        class SpecGH:
            def get_file(self, repo, path, ref="main"):
                raise RuntimeError("api down")

        class IssueGH:
            def get_issue(self, repo, number):
                return {"state": "closed", "title": "t", "body": "b"}

        text, source = tu.requirements_source(
            IssueGH(),  # type: ignore[arg-type]
            issue_repo="o/core",
            issue=5,
            spec_repo="o/sandbox",
            spec_gh=SpecGH(),  # type: ignore[arg-type]
        )
        self.assertEqual(text, "# t\n\nb")
        self.assertEqual(source, "issue o/core#5 (SPEC.md unavailable: error)")

    def test_no_spec_repo_means_issue(self) -> None:
        class GH:
            def get_file(self, repo, path, ref="main"):
                raise AssertionError("must not be called")
            def get_issue(self, repo, number):
                return {"title": "t", "body": "b"}

        text, source = tu.requirements_source(GH(), issue_repo="o/core", issue=5)
        self.assertEqual(text, "# t\n\nb")
        self.assertEqual(source, "issue o/core#5")


class ImageTest(unittest.TestCase):
    def test_image_data_url_roundtrip(self) -> None:
        import base64
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shot.png"
            path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            url = tu.image_data_url(path)
        self.assertTrue(url.startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(url.split(",", 1)[1]), b"\x89PNG\r\n\x1a\nfake")

    def test_oversized_image_is_skipped(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "big.png"
            path.write_bytes(b"x" * (tu.MAX_IMAGE_BYTES + 10))
            self.assertIsNone(tu.image_data_url(path))


class EvidenceTest(unittest.TestCase):
    """collect_evidence: доказательства из комментариев бота попадают в промпт."""

    BOT = "free-autonomy-harness-bot[bot]"

    def gh(self, comments: list[dict]) -> tuple[object, list[tuple[str, int]]]:
        calls: list[tuple[str, int]] = []

        class FakeGH:
            def get_comments(self, repo: str, number: int) -> list[dict]:
                calls.append((repo, number))
                return comments

        return FakeGH(), calls

    def test_progress_and_done_comments_become_evidence(self) -> None:
        comments = [
            {"user": {"login": self.BOT}, "id": 1, "created_at": "2026-12-01T10:00:00Z",
             "body": "<!-- harness-progress v1 -->\n### verify\n"
                     "- typecheck: ok\n- build: ok\n- verify-live: ok"},
            {"user": {"login": self.BOT}, "id": 2, "created_at": "2026-12-02T10:00:00Z",
             "body": "## Harness: готово\n\nМаршрут: planner → coder → reviewer\n"
                     "Файлы: app.py\nPR #42 смержен"},
        ]
        gh, calls = self.gh(comments)
        evidence = tu.collect_evidence(gh, "o/core", 13)
        self.assertEqual(calls, [("o/core", 13)])
        self.assertTrue(evidence.startswith("## Доказательства из пайплайна"))
        self.assertIn("typecheck: ok", evidence)
        self.assertIn("verify-live: ok", evidence)
        self.assertIn("PR #42 смержен", evidence)
        # свежие первыми: итог прогона раньше отчёта о стадиях
        self.assertLess(evidence.index("Harness: готово"), evidence.index("typecheck: ok"))
        # машинный маркер не дублируется в выводе (секция его заменяет)
        self.assertNotIn("<!-- harness-progress v1 -->", evidence)

    def test_other_users_and_unmarked_bot_comments_ignored(self) -> None:
        comments = [
            {"user": {"login": "alice"}, "id": 3, "created_at": "2026-12-03T10:00:00Z",
             "body": "<!-- harness-progress v1 -->\nподделка от чужого логина"},
            {"user": {"login": self.BOT}, "id": 1, "created_at": "2026-12-01T10:00:00Z",
             "body": "обычный комментарий бота без маркеров"},
            {"user": {"login": self.BOT}, "id": 2, "created_at": "2026-12-02T10:00:00Z",
             "body": "<!-- harness-progress v1 -->\n### external\n- deploy: ok"},
        ]
        evidence = tu.collect_evidence(self.gh(comments)[0], "o/core", 13)
        self.assertIn("deploy: ok", evidence)
        self.assertNotIn("подделка", evidence)
        self.assertNotIn("обычный комментарий", evidence)

    def test_no_matching_comments_returns_empty(self) -> None:
        comments = [
            {"user": {"login": self.BOT}, "id": 1, "body": "без маркеров"},
            {"user": {"login": "bob"}, "id": 2, "body": "## Harness: готово"},
        ]
        self.assertEqual(tu.collect_evidence(self.gh(comments)[0], "o/core", 13), "")

    def test_gh_failure_returns_empty(self) -> None:
        class BrokenGH:
            def get_comments(self, repo: str, number: int) -> list[dict]:
                raise RuntimeError("api down")

        self.assertEqual(tu.collect_evidence(BrokenGH(), "o/core", 13), "")

    def test_evidence_capped_at_6000_chars(self) -> None:
        comments = [
            {"user": {"login": self.BOT}, "id": i, "created_at": f"2026-12-0{i}T00:00:00Z",
             "body": "<!-- harness-progress v1 -->\n" + "x" * 4000}
            for i in (1, 2, 3)
        ]
        evidence = tu.collect_evidence(self.gh(comments)[0], "o/core", 13)
        self.assertLessEqual(len(evidence), tu.EVIDENCE_MAX_CHARS)
        self.assertIn("Доказательства", evidence)

    def _captured_prompt_text(self, *, evidence: str) -> str:
        """Реальный nvidia_vision_call с перехватом HTTP: что ушло в text-части."""
        captured: list[dict] = []

        class FakeResp:
            def __enter__(self) -> "FakeResp":
                return self

            def __exit__(self, *exc: object) -> bool:
                return False

            def read(self) -> bytes:
                return json.dumps(
                    {"choices": [{"message": {"content": '{"verdict": "done"}'},
                                  "finish_reason": "stop"}]}
                ).encode("utf-8")

        def fake_urlopen(req, timeout=180):
            captured.append(json.loads(req.data.decode("utf-8")))
            return FakeResp()

        with mock.patch.object(tu.urllib.request, "urlopen", fake_urlopen):
            tu.nvidia_vision_call(
                "key", prompt="РУБРИКА", issue_text="Текст ишью",
                screenshots=[], evidence=evidence, model="plain-text-model",
            )
        return captured[0]["messages"][0]["content"][0]["text"]

    def test_empty_evidence_omits_section_in_prompt(self) -> None:
        text = self._captured_prompt_text(evidence="")
        self.assertIn("## Изначальное ишью", text)
        self.assertNotIn("Доказательства", text)

    def test_evidence_added_after_issue_section(self) -> None:
        text = self._captured_prompt_text(
            evidence="## Доказательства из пайплайна\n### Прогресс\n- verify-live: ok"
        )
        self.assertIn("verify-live: ok", text)
        self.assertLess(
            text.index("## Изначальное ишью"),
            text.index("Доказательства из пайплайна"),
        )

    def test_review_chain_passes_evidence_through(self) -> None:
        seen: dict[str, str] = {}

        def _call(api_key, *, prompt, issue_text, screenshots, evidence="", digest="",
                  model=None, timeout=180, attach_images=True):
            seen[model] = evidence
            return '{"verdict": "done"}'

        with mock.patch.object(tu, "nvidia_vision_call", side_effect=_call):
            tu.review_with_fallback(
                "key", prompt="p", issue_text="i", screenshots=[], html=b"",
                models=["m"], evidence="доказательство",
            )
        self.assertEqual(seen["m"], "доказательство")


class FakeGH:
    """Замена tu.GitHub внутри main(): журнал вызовов + настраиваемые ответы."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.comments: list[dict] = []
        self.comments_by_issue: dict[tuple[str, int], list[dict]] = {}
        self.comment_bodies: list[str] = []
        self.open_issues: list[dict] = []
        self.create_issue_responses: list[dict] = [{"number": 101, "id": 5001}]
        self.add_sub_issue_results: list = [{"id": 1}]
        self.request_error: Exception | None = None

    def get_file(self, repo: str, path: str, ref: str = "main") -> str | None:
        return None

    def get_issue(self, repo: str, number: int) -> dict:
        return {"title": "t", "body": "b"}

    def get_comments(self, repo: str, number: int) -> list[dict]:
        key = (repo, number)
        if key in self.comments_by_issue:
            return list(self.comments_by_issue[key])
        return list(self.comments)

    def get_open_issues(self, repo: str) -> list[dict]:
        return list(self.open_issues)

    def get_issues(self, repo: str, *, state: str = "all") -> list[dict]:
        self.calls.append(("get_issues", repo, state))
        return list(self.open_issues)

    def comment(self, repo: str, number: int, body: str) -> dict:
        self.calls.append(("comment", repo, number))
        self.comment_bodies.append(body)
        return {}

    def _request(self, method: str, path: str, data: dict | None = None):
        self.calls.append((method.lower(), path))
        if self.request_error is not None:
            raise self.request_error
        return {}

    def create_issue(self, repo: str, title: str, body: str = "",
                     labels: list[str] | None = None) -> dict:
        self.calls.append(("create_issue", repo, title, tuple(labels or ())))
        if self.create_issue_responses:
            response = self.create_issue_responses.pop(0)
        else:
            response = {"number": 101, "id": 5001}
        result = dict(response)
        # Эмулируем GitHub source of truth: следующий reconciliation видит
        # только что созданный issue.
        self.open_issues.append({
            **result,
            "title": title,
            "body": body,
            "labels": list(labels or ()),
            "state": "open",
        })
        return result

    def add_sub_issue(self, repo: str, parent_number: int, child_issue_id: int):
        self.calls.append(("add_sub_issue", repo, parent_number, child_issue_id))
        result = (self.add_sub_issue_results.pop(0)
                  if self.add_sub_issue_results else {"id": 1})
        if isinstance(result, Exception):
            raise result
        return result

    def reopen_issue(self, repo: str, number: int):
        self.calls.append(("reopen_issue", repo, number))
        return {}

    def remove_label(self, repo: str, number: int, name: str):
        self.calls.append(("remove_label", repo, number, name))
        return {}


class SubIssueLinkTest(unittest.TestCase):
    """A4: созданные задачи тестирующего юзера становятся саб-ишью родителя."""

    VERDICT_RAW = json.dumps({
        "verdict": "new_tasks",
        "aligned_with_issue": True,
        "good": ["открывается"],
        "broken": [],
        "missing": [],
        "tasks": [{"title": "Добавить rate limit", "details": "429 на флуд",
                   "priority": "high", "from_issue": True}],
    })

    def _run_main(self, gh: FakeGH, verdict_raw: str | None = None,
                  extra_args: list[str] | None = None) -> tuple[int, dict]:
        """main() с подменённым GitHub/скриншотами/ревью; stdout → JSON-сводка."""
        raw = self.VERDICT_RAW if verdict_raw is None else verdict_raw
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tu, "GitHub", lambda token: gh))
            stack.enter_context(mock.patch.object(tu, "collect_screenshots",
                                                  return_value=[]))
            stack.enter_context(mock.patch.object(
                tu, "fetch_url", return_value=(200, b"<html></html>")))
            stack.enter_context(mock.patch.object(
                tu, "review_with_fallback", return_value=(raw, "model", [])))
            stack.enter_context(mock.patch.object(tu, "MAX_TASKS_PER_RUN", 1))
            stack.enter_context(mock.patch.dict(
                os.environ, {"NVIDIA_API_KEY": "k", "GH_TOKEN": "t"}))
            out = io.StringIO()
            stack.enter_context(contextlib.redirect_stdout(out))
            rc = tu.main([
                "--live-url", "https://x.test/",
                "--issue-repo", "o/core",
                "--issue", "13",
                "--out-dir", str(Path(tmp)),
                *(extra_args or []),
            ])
        return rc, json.loads(out.getvalue())

    def test_main_links_created_task_to_parent(self) -> None:
        gh = FakeGH()
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        link_calls = [c for c in gh.calls if c[0] == "add_sub_issue"]
        self.assertEqual(link_calls, [("add_sub_issue", "o/core", 13, 5001)])
        # линкуется внутренний числовой id issue, а не его номер (101)
        self.assertIsInstance(link_calls[0][3], int)
        self.assertEqual(summary["queued"][0]["sub_issue_linked"], True)

    def test_main_survives_api_refusal_marks_unlinked(self) -> None:
        gh = FakeGH()
        gh.add_sub_issue_results = [None]  # API отказал
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual(summary["queued"][0]["number"], 101)
        self.assertEqual(summary["queued"][0]["sub_issue_linked"], False)

    def test_main_without_child_id_skips_linking(self) -> None:
        gh = FakeGH()
        gh.create_issue_responses = [{"number": 101}]  # без поля id
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertNotIn("add_sub_issue", [c[0] for c in gh.calls])
        self.assertEqual(summary["queued"][0]["sub_issue_linked"], False)


class TaskDedupTest(unittest.TestCase):
    """Дедупликация создания задач: не плодить дубли уже открытых задач
    того же родителя с тем же заголовком."""

    VERDICT_RAW = json.dumps({
        "verdict": "new_tasks",
        "aligned_with_issue": True,
        "good": ["открывается"],
        "broken": [],
        "missing": [],
        "tasks": [{"title": "Добавить rate limit", "details": "429 на флуд",
                   "priority": "high", "from_issue": True}],
    })

    def _run_main(self, gh: FakeGH,
                  extra_args: list[str] | None = None) -> tuple[int, dict]:
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tu, "GitHub", lambda token: gh))
            stack.enter_context(mock.patch.object(tu, "collect_screenshots",
                                                  return_value=[]))
            stack.enter_context(mock.patch.object(
                tu, "fetch_url", return_value=(200, b"<html></html>")))
            stack.enter_context(mock.patch.object(
                tu, "review_with_fallback", return_value=(self.VERDICT_RAW, "model", [])))
            stack.enter_context(mock.patch.object(tu, "MAX_TASKS_PER_RUN", 1))
            stack.enter_context(mock.patch.dict(
                os.environ, {"NVIDIA_API_KEY": "k", "GH_TOKEN": "t"}))
            out = io.StringIO()
            stack.enter_context(contextlib.redirect_stdout(out))
            rc = tu.main([
                "--live-url", "https://x.test/",
                "--issue-repo", "o/core",
                "--issue", "13",
                "--out-dir", str(Path(tmp)),
                *(extra_args or []),
            ])
        return rc, json.loads(out.getvalue())

    def _existing_issue(self, number: int, title: str, body: str) -> dict:
        return {
            "id": 9000 + number,
            "number": number,
            "title": title,
            "body": body,
            "state": "open",
        }

    def test_existing_backlog_not_duplicated(self) -> None:
        """Уже открытая задача того же родителя с таким же заголовком —
        переиспользуем, create_issue не вызываем, но sub_issue линкуем."""
        gh = FakeGH()
        gh.open_issues = [self._existing_issue(
            77,
            "[test-user] Добавить rate limit",
            "Задача от тестирующего юзера (автономное ревью проекта).\n\n"
            "Родитель: o/core#13\n\n## Что сделать\n...",
        )]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        # create_issue не вызывался — дубль не создан
        create_calls = [c for c in gh.calls if c[0] == "create_issue"]
        self.assertEqual(create_calls, [])
        # но sub_issue линкуется (внутренний id существующего issue)
        link_calls = [c for c in gh.calls if c[0] == "add_sub_issue"]
        self.assertEqual(link_calls, [("add_sub_issue", "o/core", 13, 9077)])
        # номер возвращён существующий
        self.assertEqual(summary["queued"][0]["number"], 77)
        self.assertEqual(summary["queued"][0]["sub_issue_linked"], True)

    def test_parent_issue_matches_exact_line(self) -> None:
        """Parent #13 не совпадает с #135, но совпадает с реальной строкой #13.

        Дочерний witness — #14 с «Родитель: o/core#13»: сам parent issue #13
        никогда не является запросом (см. ledger parent exclusion).
        """
        gh = FakeGH()
        gh.open_issues = [
            self._existing_issue(
                135,
                "[test-user] Добавить rate limit",
                "Родитель: o/core#135\n\n## Что сделать\n...",
            ),
            self._existing_issue(
                14,
                "[test-user] Добавить rate limit",
                "Родитель: o/core#13\n\n## Что сделать\n...",
            ),
        ]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual(
            [c for c in gh.calls if c[0] == "create_issue"],
            [],
        )
        self.assertEqual(summary["queued"][0]["number"], 14)

    def test_new_task_created_when_no_existing(self) -> None:
        """Нет подходящего открытого задания — создаём как раньше."""
        gh = FakeGH()
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        create_calls = [c for c in gh.calls if c[0] == "create_issue"]
        self.assertEqual(len(create_calls), 1)
        self.assertEqual(summary["queued"][0]["number"], 101)

    def test_different_title_not_duplicate(self) -> None:
        """Другой заголовок — не дубль, создаём новую задачу."""
        gh = FakeGH()
        gh.open_issues = [self._existing_issue(
            77,
            "[test-user] Изменить верстку",
            "Родитель: o/core#13\n\n## Что сделать\n...",
        )]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        create_calls = [c for c in gh.calls if c[0] == "create_issue"]
        self.assertEqual(len(create_calls), 1)
        self.assertEqual(summary["queued"][0]["number"], 101)

    def test_different_parent_not_duplicate(self) -> None:
        """Другой родитель — не дубль, создаём новую задачу."""
        gh = FakeGH()
        gh.open_issues = [self._existing_issue(
            77,
            "[test-user] Добавить rate limit",
            "Родитель: o/other#99\n\n## Что сделать\n...",
        )]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        create_calls = [c for c in gh.calls if c[0] == "create_issue"]
        self.assertEqual(len(create_calls), 1)
        self.assertEqual(summary["queued"][0]["number"], 101)

    def test_closed_without_done_is_blocked_by_recreate_guard(self) -> None:
        """Closed без harness:done и без proof: guard блокирует, не подавляет.

        Владелец может отклонить запрос (state_reason=not_planned); повторный
        прогон не должен ни молча пересоздавать его, ни молча подавлять:
        создание блокируется ``unresolved closed duplicate`` и эскалируется
        witness-комментарием на родителя. Retry остаётся явным: reopen issue
        или label harness:retry. Witness не линкуется и не переоткрывается.
        """
        gh = FakeGH()
        existing = self._existing_issue(
            77,
            "[test-user] Добавить rate limit",
            "Родитель: o/core#13\n\n## Что сделать\n...",
        )
        existing["state"] = "closed"
        existing["state_reason"] = "not_planned"
        gh.open_issues = [existing]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual([c for c in gh.calls if c[0] == "create_issue"], [])
        entry = summary["queued"][0]
        self.assertIsNone(entry["number"])
        self.assertTrue(entry["create_blocked"])
        self.assertEqual(entry["create_blocked_reason"], tur.UNRESOLVED_CLOSED_REASON)
        self.assertTrue(entry["recreate_guard"])
        self.assertFalse(entry["duplicate"])
        self.assertTrue(entry["resolved"])
        self.assertFalse(entry["completed"])
        self.assertEqual(entry["state"], "closed")
        self.assertEqual(entry["state_reason"], "not_planned")
        self.assertEqual([c for c in gh.calls if c[0] == "add_sub_issue"], [])
        self.assertEqual([c for c in gh.calls if c[0] == "reopen_issue"], [])
        self.assertEqual([c for c in gh.calls if c[0] == "remove_label"], [])
        guard_comments = [
            body for body in gh.comment_bodies
            if tu.RECREATE_GUARD_MARKER in body
        ]
        self.assertEqual(len(guard_comments), 1)
        self.assertIn("o/core#77", guard_comments[0])

    def test_closed_done_without_proof_blocks_duplicate(self) -> None:
        """Closed+harness:done без живого proof: block, не «уже решено»."""
        gh = FakeGH()
        existing = self._existing_issue(
            77,
            "[test-user] Добавить rate limit",
            "Родитель: o/core#13\n\n## Что сделать\n...",
        )
        existing["state"] = "closed"
        existing["labels"] = [{"name": "harness:done"}]
        gh.open_issues = [existing]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual([c for c in gh.calls if c[0] == "create_issue"], [])
        entry = summary["queued"][0]
        self.assertIsNone(entry["number"])
        self.assertTrue(entry["create_blocked"])
        self.assertEqual(entry["create_blocked_reason"], tur.UNRESOLVED_CLOSED_REASON)
        self.assertTrue(entry["recreate_guard"])
        self.assertEqual(entry["verified_fix"], "")
        self.assertTrue(entry["resolved"])
        self.assertTrue(entry["completed"])
        self.assertEqual([c for c in gh.calls if c[0] == "add_sub_issue"], [])

    def test_closed_done_with_merge_proof_allows_regression(self) -> None:
        """Closed+done с merge SHA: повтор разрешён как регрессия с proof."""
        gh = FakeGH()
        existing = self._existing_issue(
            77,
            "[test-user] Добавить rate limit",
            "Родитель: o/core#13\n\n## Что сделать\n...",
        )
        existing["state"] = "closed"
        existing["labels"] = [{"name": "harness:done"}]
        gh.open_issues = [existing]
        gh.comments = [{
            "user": {"login": tu.DEFAULT_BOT_LOGIN},
            "body": (
                "## Harness: готово\n\n"
                "- PR: https://github.com/o/core/pull/77 (`abcdef123456`)\n"
            ),
        }]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        create_calls = [c for c in gh.calls if c[0] == "create_issue"]
        self.assertEqual(len(create_calls), 1)
        entry = summary["queued"][0]
        self.assertEqual(entry["number"], 101)
        self.assertFalse(entry["create_blocked"])
        self.assertFalse(entry["recreate_guard"])
        self.assertEqual(entry["verified_fix"], "o/core@abcdef123456")
        self.assertEqual(entry["verified_kind"], "merge_sha")
        self.assertEqual(
            [body for body in gh.comment_bodies
             if tu.RECREATE_GUARD_MARKER in body],
            [],
        )

    def test_api_error_fail_closed_disables_create(self) -> None:
        """Ошибка reconciliation запрещает create, но не роняет review."""
        gh = FakeGH()

        def failing_get_issues(repo: str, *, state: str = "all") -> list[dict]:
            raise RuntimeError("api down")

        gh.get_issues = failing_get_issues
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual([c for c in gh.calls if c[0] == "create_issue"], [])
        self.assertIsNone(summary["queued"][0]["number"])
        self.assertTrue(summary["queued"][0]["create_blocked"])
        self.assertFalse(summary["ledger"]["reconciled"])

    def test_dry_run_marks_would_create(self) -> None:
        """L8: в dry-run would_create = duplicate is None."""
        gh = FakeGH()
        rc, summary = self._run_main(gh, ["--dry-run"])
        self.assertEqual(rc, 0)
        self.assertTrue(summary["queued"][0]["would_create"])
        self.assertFalse(summary["queued"][0]["duplicate"])
        # dry-run ничего не создаёт
        self.assertEqual([c for c in gh.calls if c[0] == "create_issue"], [])

    def test_dry_run_duplicate_is_not_would_create(self) -> None:
        gh = FakeGH()
        gh.open_issues = [self._existing_issue(
            77,
            "[test-user] Добавить rate limit",
            "Родитель: o/core#13\n\n## Что сделать\n...",
        )]
        rc, summary = self._run_main(gh, ["--dry-run"])
        self.assertEqual(rc, 0)
        self.assertFalse(summary["queued"][0]["would_create"])
        self.assertTrue(summary["queued"][0]["duplicate"])

    def test_diary_counts_only_created_tasks(self) -> None:
        """M12: «Новых задач» считает реально созданные, а не все queued."""
        gh = FakeGH()
        rc, _ = self._run_main(gh, ["--diary-issue", "15"])
        self.assertEqual(rc, 0)
        diary = next(b for b in gh.comment_bodies if tu.DIARY_MARKER in b)
        self.assertIn("- Новых задач: 1", diary)

    def test_diary_does_not_count_duplicate(self) -> None:
        gh = FakeGH()
        gh.open_issues = [self._existing_issue(
            77,
            "[test-user] Добавить rate limit",
            "Родитель: o/core#13\n\n## Что сделать\n...",
        )]
        rc, _ = self._run_main(gh, ["--diary-issue", "15"])
        self.assertEqual(rc, 0)
        diary = next(b for b in gh.comment_bodies if tu.DIARY_MARKER in b)
        self.assertIn("- Новых задач: 0", diary)


class RecreateGuardWiringTest(unittest.TestCase):
    """T40-b/T74: recreate-guard подключён к create-пути test_user.py.

    Закрытый witness без живого proof блокирует создание (и эскалируется
    witness-комментарием на родителя), с proof — разрешает регрессию.
    GitHub — FakeGH, сети нет.
    """

    VERDICT_RAW = json.dumps({
        "verdict": "new_tasks",
        "aligned_with_issue": True,
        "good": ["открывается"],
        "broken": [],
        "missing": [],
        "tasks": [{"title": "Добавить rate limit", "details": "429 на флуд",
                   "priority": "high", "from_issue": True}],
    })

    def _run_main(self, gh: FakeGH,
                  extra_args: list[str] | None = None) -> tuple[int, dict]:
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tu, "GitHub", lambda token: gh))
            stack.enter_context(mock.patch.object(tu, "collect_screenshots",
                                                  return_value=[]))
            stack.enter_context(mock.patch.object(
                tu, "fetch_url", return_value=(200, b"<html></html>")))
            stack.enter_context(mock.patch.object(
                tu, "review_with_fallback",
                return_value=(self.VERDICT_RAW, "model", [])))
            stack.enter_context(mock.patch.object(tu, "MAX_TASKS_PER_RUN", 1))
            stack.enter_context(mock.patch.dict(
                os.environ, {"NVIDIA_API_KEY": "k", "GH_TOKEN": "t"}))
            out = io.StringIO()
            stack.enter_context(contextlib.redirect_stdout(out))
            rc = tu.main([
                "--live-url", "https://x.test/",
                "--issue-repo", "o/core",
                "--issue", "13",
                "--out-dir", str(Path(tmp)),
                *(extra_args or []),
            ])
        return rc, json.loads(out.getvalue())

    def _existing_issue(
        self,
        number: int,
        *,
        state: str = "open",
        state_reason: str = "",
        labels: list[str] | None = None,
    ) -> dict:
        return {
            "id": 9000 + number,
            "number": number,
            "title": "[test-user] Добавить rate limit",
            "body": "Родитель: o/core#13\n\n## Что сделать\n...",
            "state": state,
            "state_reason": state_reason,
            "labels": [{"name": name} for name in (labels or [])],
        }

    @staticmethod
    def _bot_comment(body: str, *, login: str | None = None) -> dict:
        return {"user": {"login": login or tu.DEFAULT_BOT_LOGIN}, "body": body}

    def test_no_existing_issue_creates(self) -> None:
        gh = FakeGH()
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual(len([c for c in gh.calls if c[0] == "create_issue"]), 1)
        self.assertEqual(summary["queued"][0]["number"], 101)
        self.assertEqual(summary["dedup"]["recreate_guard"],
                         {"blocked": 0, "escalated": 0})
        self.assertEqual(summary["dedup"]["verified_resolved"], 0)

    def test_closed_unresolved_blocks_and_escalates_once(self) -> None:
        gh = FakeGH()
        gh.open_issues = [self._existing_issue(77, state="closed")]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual([c for c in gh.calls if c[0] == "create_issue"], [])
        entry = summary["queued"][0]
        self.assertTrue(entry["create_blocked"])
        self.assertTrue(entry["recreate_guard"])
        self.assertEqual(entry["create_blocked_reason"],
                         tur.UNRESOLVED_CLOSED_REASON)
        self.assertEqual(summary["dedup"]["recreate_guard"],
                         {"blocked": 1, "escalated": 1})
        guard = [b for b in gh.comment_bodies if tu.RECREATE_GUARD_MARKER in b]
        self.assertEqual(len(guard), 1)
        self.assertIn("o/core#77", guard[0])
        # Эскалация идёт на родительский review-issue, не на witness.
        self.assertIn(("comment", "o/core", 13), gh.calls)

    def test_closed_done_with_only_sha_like_comment_stays_blocked(self) -> None:
        """SHA-подобный текст без бот-маркера/логина — не proof."""
        gh = FakeGH()
        gh.open_issues = [
            self._existing_issue(77, state="closed", labels=["harness:done"])
        ]
        gh.comments_by_issue[("o/core", 77)] = [
            # Пользовательский комментарий с маркером и SHA.
            self._bot_comment(
                "## Harness: готово\n- PR: https://github.com/o/core/pull/7 "
                "(`deadbeef1234`)",
                login="alice",
            ),
            # Бот без маркера.
            self._bot_comment(
                "- PR: https://github.com/o/core/pull/7 (`deadbeef1234`)"
            ),
        ]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual([c for c in gh.calls if c[0] == "create_issue"], [])
        entry = summary["queued"][0]
        self.assertTrue(entry["create_blocked"])
        self.assertTrue(entry["recreate_guard"])
        self.assertEqual(entry["verified_fix"], "")

    def test_spec_acceptance_allows_regression(self) -> None:
        gh = FakeGH()
        gh.open_issues = [
            self._existing_issue(77, state="closed", labels=["harness:done"])
        ]
        gh.comments_by_issue[("o/core", 77)] = [
            self._bot_comment(tu.render_spec_merge_note({"pr": 42, "merged": True}))
        ]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual(len([c for c in gh.calls if c[0] == "create_issue"]), 1)
        entry = summary["queued"][0]
        self.assertEqual(entry["number"], 101)
        self.assertFalse(entry["recreate_guard"])
        self.assertEqual(entry["verified_kind"], "spec_accepted")
        self.assertIn("o/core#42", entry["verified_fix"])
        self.assertEqual(summary["dedup"]["verified_resolved"], 1)
        self.assertEqual(
            [b for b in gh.comment_bodies if tu.RECREATE_GUARD_MARKER in b], []
        )

    def test_open_retry_witness_suppresses_without_guard(self) -> None:
        gh = FakeGH()
        gh.open_issues = [
            self._existing_issue(77, labels=["harness:retry"])
        ]
        rc, summary = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual([c for c in gh.calls if c[0] == "create_issue"], [])
        entry = summary["queued"][0]
        self.assertTrue(entry["duplicate"])
        self.assertFalse(entry["recreate_guard"])
        self.assertFalse(entry["create_blocked"])
        self.assertEqual(
            [b for b in gh.comment_bodies if tu.RECREATE_GUARD_MARKER in b], []
        )

    def test_dry_run_records_guard_without_github_writes(self) -> None:
        gh = FakeGH()
        gh.open_issues = [self._existing_issue(77, state="closed")]
        rc, summary = self._run_main(gh, ["--dry-run"])
        self.assertEqual(rc, 0)
        self.assertEqual(gh.comment_bodies, [])
        self.assertEqual([c for c in gh.calls if c[0] == "create_issue"], [])
        entry = summary["queued"][0]
        self.assertTrue(entry["create_blocked"])
        self.assertTrue(entry["recreate_guard"])
        self.assertEqual(entry["create_blocked_reason"],
                         tur.UNRESOLVED_CLOSED_REASON)
        self.assertEqual(summary["dedup"]["recreate_guard"],
                         {"blocked": 1, "escalated": 1})

    def test_dry_run_allow_regress_carries_verified_fix(self) -> None:
        """Dry-run (would_create) несёт verified_fix/kind как в живом прогоне."""
        gh = FakeGH()
        gh.open_issues = [
            self._existing_issue(77, state="closed", labels=["harness:done"])
        ]
        gh.comments_by_issue[("o/core", 77)] = [
            self._bot_comment(tu.render_spec_merge_note({"pr": 42, "merged": True}))
        ]
        rc, summary = self._run_main(gh, ["--dry-run"])
        self.assertEqual(rc, 0)
        self.assertEqual([c for c in gh.calls if c[0] == "create_issue"], [])
        entry = summary["queued"][0]
        self.assertIs(entry["would_create"], True)
        self.assertEqual(entry["verified_kind"], "spec_accepted")
        self.assertIn("o/core#42", entry["verified_fix"])

    def test_repeated_run_does_not_duplicate_guard_comment(self) -> None:
        gh = FakeGH()
        gh.open_issues = [self._existing_issue(77, state="closed")]
        rc, _ = self._run_main(gh)
        self.assertEqual(rc, 0)
        first = [b for b in gh.comment_bodies if tu.RECREATE_GUARD_MARKER in b]
        self.assertEqual(len(first), 1)
        # Следующий прогон видит уже опубликованные комментарии.
        gh.comments_by_issue[("o/core", 13)] = [
            {"body": body} for body in gh.comment_bodies
        ]
        gh.comment_bodies = []
        rc, _ = self._run_main(gh)
        self.assertEqual(rc, 0)
        self.assertEqual(
            [b for b in gh.comment_bodies if tu.RECREATE_GUARD_MARKER in b], []
        )

    @staticmethod
    def _closed_record(number: int) -> tur.RequestRecord:
        return tur.RequestRecord(
            repo="o/core",
            issue=number,
            parent=13,
            identity=tur.RequestIdentity(
                key=f"k{number}", title=f"t{number}",
                title_sha256="", details_sha256="",
            ),
            state="closed",
            resolved=True,
        )

    def test_witness_comment_fetch_is_bounded_and_cached(self) -> None:
        fetcher = tu.WitnessCommentFetcher(FakeGH(), limit=2)
        records = [self._closed_record(number) for number in range(1, 5)]
        results = [fetcher.comments_for(record) for record in records]
        self.assertEqual(fetcher.fetches, 2)
        self.assertIsNotNone(results[0])
        self.assertIsNotNone(results[1])
        # Бюджет исчерпан: не фетчим (guard потом fail-closed), без кэша.
        self.assertIsNone(results[2])
        self.assertIsNone(results[3])
        # Кэш: повтор той же записи бюджет не тратит.
        fetcher.comments_for(records[0])
        self.assertEqual(fetcher.fetches, 2)

    def test_witness_comment_fetch_error_is_fail_closed(self) -> None:
        gh = FakeGH()

        def boom(repo: str, number: int) -> list[dict]:
            raise RuntimeError("api down")

        gh.get_comments = boom  # type: ignore[method-assign]
        fetcher = tu.WitnessCommentFetcher(gh)
        self.assertIsNone(fetcher.comments_for(self._closed_record(77)))
        # Ошибка кэшируется: повторно не дёргаем API.
        self.assertIsNone(fetcher.comments_for(self._closed_record(77)))
        self.assertEqual(fetcher.fetches, 1)


class ReconcileBeforeLlmTest(unittest.TestCase):
    """T16 (§2.7): reconcile до LLM; при падении LLM артефакты уже написаны."""

    def test_reconcile_before_llm_and_artifacts_on_llm_failure(self) -> None:
        gh = FakeGH()
        order: list[str] = []

        def failing_review(*args: object, **kwargs: object) -> str:
            order.append("llm")
            raise RuntimeError("llm exploded")

        def screenshots(out_dir: Path, live_url: str) -> list[Path]:
            order.append("screenshots")
            return []

        real_get_issues = gh.get_issues

        def get_issues(repo: str, *, state: str = "all") -> list[dict]:
            order.append("reconcile")
            return real_get_issues(repo, state=state)

        gh.get_issues = get_issues  # type: ignore[method-assign]
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tu, "GitHub", lambda token: gh))
            stack.enter_context(mock.patch.object(
                tu, "collect_screenshots", side_effect=screenshots))
            stack.enter_context(mock.patch.object(
                tu, "fetch_url", return_value=(200, b"<html></html>")))
            stack.enter_context(mock.patch.object(
                tu, "review_with_fallback", side_effect=failing_review))
            stack.enter_context(mock.patch.dict(
                os.environ, {"NVIDIA_API_KEY": "k", "GH_TOKEN": "t"}))
            with self.assertRaises(RuntimeError) as ctx:
                tu.main([
                    "--live-url", "https://x.test/",
                    "--issue-repo", "o/core",
                    "--issue", "13",
                    "--out-dir", str(Path(tmp)),
                ])
            ledger = json.loads(
                (Path(tmp) / "test-user-ledger.json").read_text(encoding="utf-8"))
            dedup = json.loads(
                (Path(tmp) / "test-user-dedup.json").read_text(encoding="utf-8"))
            findings_artifact = json.loads(
                (Path(tmp) / "test-user-findings.json").read_text(encoding="utf-8"))
            errors_text = (Path(tmp) / "review-errors.txt").read_text(
                encoding="utf-8")
        self.assertIn("llm exploded", str(ctx.exception))
        # Reconcile (get_issues) раньше скриншотов и LLM-вызова.
        self.assertEqual(order, ["reconcile", "screenshots", "llm"])
        # Оба артефакта написаны в finally; reconcile уже прошёл успешно.
        self.assertTrue(ledger["reconciled"])
        self.assertEqual(ledger["repo"], "o/core")
        self.assertEqual(ledger["requests"], [])
        self.assertTrue(dedup["reconciled"])
        self.assertEqual(dedup["duplicates"], [])
        # T37/TC10: findings-артефакт тоже записан в finally — пустая форма
        # с error (U3), create_issue не вызван.
        self.assertTrue(findings_artifact["reconciled"])
        self.assertEqual(findings_artifact["findings"], [])
        self.assertIn("llm exploded", findings_artifact["error"])
        self.assertEqual(findings_artifact["counts"]["tasks_created"], 0)
        self.assertIn("llm exploded", errors_text)
        self.assertEqual([c for c in gh.calls if c[0] == "create_issue"], [])


class TargetAliasTest(unittest.TestCase):
    """Задача тест-юзера должна называть проект, иначе dispatch её не берёт.

    Живой баг: заголовок «[test-user] ...» -> dispatch парсил alias
    «test-user» -> «Неизвестный target» -> задача падала с harness:failed.
    """

    VERDICT_RAW = json.dumps({
        "verdict": "new_tasks",
        "aligned_with_issue": True,
        "good": [],
        "broken": [],
        "missing": [],
        "tasks": [{"title": "Добавить base path", "details": "vite.config",
                   "priority": "high", "from_issue": True}],
    })

    def _run(self, extra_args: list[str]) -> FakeGH:
        gh = FakeGH()
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tu, "GitHub", lambda token: gh))
            stack.enter_context(mock.patch.object(tu, "collect_screenshots",
                                                  return_value=[]))
            stack.enter_context(mock.patch.object(
                tu, "fetch_url", return_value=(200, b"<html></html>")))
            stack.enter_context(mock.patch.object(
                tu, "review_with_fallback",
                return_value=(self.VERDICT_RAW, "model", [])))
            stack.enter_context(mock.patch.dict(
                os.environ, {"NVIDIA_API_KEY": "k", "GH_TOKEN": "t"}))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            tu.main([
                "--live-url", "https://x.test/",
                "--issue-repo", "o/core",
                "--issue", "13",
                "--out-dir", str(Path(tmp)),
                *extra_args,
            ])
        return gh

    def test_task_gets_alias_in_title_and_label(self) -> None:
        gh = self._run(["--target-alias", "sandbox"])
        created = [c for c in gh.calls if c[0] == "create_issue"]
        self.assertEqual(len(created), 1)
        _, repo, title, labels = created[0]
        self.assertEqual(repo, "o/core")
        self.assertTrue(title.startswith("[sandbox] "), title)
        self.assertIn("target:sandbox", labels)
        self.assertIn("harness:backlog", labels)

    def test_without_alias_keeps_legacy_prefix(self) -> None:
        gh = self._run([])
        created = [c for c in gh.calls if c[0] == "create_issue"]
        self.assertTrue(created[0][2].startswith("[test-user] "))
        self.assertNotIn("target:sandbox", created[0][3])


class AddSubIssueApiTest(unittest.TestCase):
    """Реальный GitHub.add_sub_issue: путь, payload, глотание ошибок API."""

    class _FakeResp:
        def __enter__(self) -> "AddSubIssueApiTest._FakeResp":
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

        def read(self) -> bytes:
            return b"{}"

    def test_posts_to_sub_issues_endpoint_with_payload(self) -> None:
        captured: list[tuple[str, str, bytes | None]] = []

        def fake_urlopen(req, timeout=60):
            captured.append((req.get_method(), req.full_url, req.data))
            return self._FakeResp()

        gh = tu.GitHub("t")
        with mock.patch.object(tu.urllib.request, "urlopen", fake_urlopen):
            gh.add_sub_issue("o/core", 13, 5001)
        method, url, data = captured[0]
        self.assertEqual(method, "POST")
        self.assertTrue(url.endswith("/repos/o/core/issues/13/sub_issues"), url)
        self.assertEqual(json.loads(data), {"sub_issue_id": 5001})

    def test_http_errors_are_swallowed_with_stderr_log(self) -> None:
        for code in (403, 404, 422):
            with self.subTest(code=code):
                def fake_urlopen(req, timeout=60, code=code):
                    raise tu.urllib.error.HTTPError(
                        req.full_url, code, "err", None, None)

                gh = tu.GitHub("t")
                with mock.patch.object(tu.urllib.request, "urlopen", fake_urlopen):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        result = gh.add_sub_issue("o/core", 13, 5001)
                self.assertIsNone(result)
                self.assertIn("add_sub_issue", err.getvalue())

    def test_unexpected_error_is_swallowed_too(self) -> None:
        def fake_urlopen(req, timeout=60):
            raise RuntimeError("connection reset")

        gh = tu.GitHub("t")
        with mock.patch.object(tu.urllib.request, "urlopen", fake_urlopen):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                result = gh.add_sub_issue("o/core", 13, 5001)
        self.assertIsNone(result)
        self.assertIn("RuntimeError", err.getvalue())


class SpecMergeTest(unittest.TestCase):
    """Авто-merge SPEC PR: доверенный шаг, без ручного merge человеком."""

    def test_dispatch_spec_merge_calls_workflow_dispatch(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        class GH:
            def _request(self, method, path, data=None):
                calls.append((method, path, data))
                return {}

        result = tu.dispatch_spec_merge(
            GH(),  # type: ignore[arg-type]
            manage_repo="o/manage",
            target_repo="o/sandbox",
            pr_number=42,
            head_sha="a" * 40,
        )
        self.assertTrue(result["dispatched"])
        method, path, data = calls[0]
        self.assertEqual(method, "POST")
        self.assertEqual(
            path,
            "/repos/o/manage/actions/workflows/spec-merge.yml/dispatches",
        )
        self.assertEqual(
            data["inputs"],
            {"repo": "o/sandbox", "pr": "42", "head_sha": "a" * 40},
        )

    def test_dispatch_spec_merge_rejects_bad_head_sha(self) -> None:
        calls: list[tuple[str, str, dict | None]] = []

        class GH:
            def _request(self, method, path, data=None):
                calls.append((method, path, data))
                return {}

        for bad in ("", "abc", "A" * 40, "g" * 40, "a" * 39, "a" * 41):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    tu.dispatch_spec_merge(
                        GH(),  # type: ignore[arg-type]
                        manage_repo="o/manage",
                        target_repo="o/sandbox",
                        pr_number=42,
                        head_sha=bad,
                    )
        self.assertEqual(calls, [])

    def test_wait_pr_merged_returns_merged_state(self) -> None:
        class GH:
            def _request(self, method, path, data=None):
                return {"state": "closed", "merged": True}

        state = tu.wait_pr_merged(GH(), "o/sandbox", 42, timeout_s=1, interval_s=0)
        self.assertTrue(state["merged"])

    def test_wait_pr_merged_times_out_without_merge(self) -> None:
        class GH:
            def _request(self, method, path, data=None):
                return {"state": "open", "merged": False}

        state = tu.wait_pr_merged(GH(), "o/sandbox", 42, timeout_s=0, interval_s=0)
        self.assertFalse(state["merged"])
        self.assertTrue(state.get("timeout"))

    def test_render_note_reports_merged(self) -> None:
        note = tu.render_spec_merge_note({"pr": 42, "merged": True})
        self.assertIn("слит автоматически", note)
        self.assertIn("#42", note)

    def test_render_note_reports_error(self) -> None:
        note = tu.render_spec_merge_note({"pr": 42, "merge_error": "403 forbidden"})
        self.assertIn("403 forbidden", note)
        self.assertIn("merge не выполнен", note)


class ReopenParentTest(unittest.TestCase):
    """A4 (FSM): родитель живёт, пока есть открытые саб-ишью."""

    def test_closed_parent_is_reopened_and_done_label_removed(self) -> None:
        calls: list[tuple] = []

        class GH:
            def get_issue(self, repo, number):
                return {"number": number, "state": "closed"}

            def reopen_issue(self, repo, number):
                calls.append(("reopen", repo, number))

            def remove_label(self, repo, number, name):
                calls.append(("remove_label", repo, number, name))

            def comment(self, repo, number, body):
                calls.append(("comment", repo, number))
                return {}

        reopened = tu.reopen_parent_for_child(GH(), "o/core", 13)  # type: ignore[arg-type]
        self.assertTrue(reopened)
        self.assertIn(("reopen", "o/core", 13), calls)
        self.assertIn(("remove_label", "o/core", 13, "harness:done"), calls)
        self.assertTrue(any(c[0] == "comment" for c in calls))

    def test_open_parent_is_not_touched(self) -> None:
        calls: list[tuple] = []

        class GH:
            def get_issue(self, repo, number):
                return {"number": number, "state": "open"}

            def reopen_issue(self, repo, number):
                calls.append(("reopen", repo, number))

            def remove_label(self, repo, number, name):
                calls.append(("remove_label", repo, number, name))

        reopened = tu.reopen_parent_for_child(GH(), "o/core", 13)  # type: ignore[arg-type]
        self.assertFalse(reopened)
        self.assertEqual(calls, [])

    def test_api_error_does_not_raise(self) -> None:
        class GH:
            def get_issue(self, repo, number):
                raise RuntimeError("boom")

        self.assertFalse(tu.reopen_parent_for_child(GH(), "o/core", 13))  # type: ignore[arg-type]


class DiaryNoteTest(unittest.TestCase):
    """A3: сводка вердикта уходит в дневник, дедуп по «проект + дата»."""

    VERDICT = {"verdict": "done", "good": ["ок"], "broken": [], "missing": [], "tasks": []}

    def test_note_has_marker_and_fields(self) -> None:
        note = tu.render_diary_note(
            self.VERDICT,
            live_url="https://example.test/",
            alias="sandbox",
            issue_repo="o/core",
            issue=13,
            queued_count=2,
            date_iso="2026-12-04",
        )
        self.assertIn(tu.DIARY_MARKER, note)
        self.assertIn("- Проект: sandbox", note)
        self.assertIn("- Вердикт: done ✅", note)
        self.assertIn("- Дата: 2026-12-04", note)
        self.assertIn("- Расхождений: 0", note)
        self.assertIn("- Новых задач: 2", note)
        self.assertIn("- Ишью: https://github.com/o/core/issues/13", note)

    def test_note_counts_broken_and_missing_as_mismatches(self) -> None:
        verdict = {"verdict": "continue", "broken": ["a"], "missing": ["b", "c"]}
        note = tu.render_diary_note(
            verdict,
            live_url="https://example.test/",
            alias="sandbox",
            issue_repo="o/core",
            issue=13,
            queued_count=0,
            date_iso="2026-12-04",
        )
        self.assertIn("- Расхождений: 3", note)
        self.assertIn("- Вердикт: continue ⚠️", note)

    def test_dedup_detects_existing_note(self) -> None:
        class GH:
            def get_comments(self, repo, number):
                return [{"body": tu.DIARY_MARKER + "\n- Проект: sandbox\n- Дата: 2026-12-04\n"}]

        self.assertTrue(
            tu.diary_note_exists(GH(), "o/core", 15, alias="sandbox", date_iso="2026-12-04")
        )

    def test_dedup_allows_other_project_or_date(self) -> None:
        class GH:
            def get_comments(self, repo, number):
                return [{"body": tu.DIARY_MARKER + "\n- Проект: demo\n- Дата: 2026-12-04\n"}]

        self.assertFalse(
            tu.diary_note_exists(GH(), "o/core", 15, alias="sandbox", date_iso="2026-12-04")
        )
        self.assertFalse(
            tu.diary_note_exists(GH(), "o/core", 15, alias="demo", date_iso="2026-12-05")
        )

    def test_dedup_matches_project_exactly_not_by_substring(self) -> None:
        """M11: alias `sand` не должен совпадать с проектом `sandbox`."""

        class GH:
            def get_comments(self, repo, number):
                return [{"body": tu.DIARY_MARKER
                         + "\n- Проект: sandbox\n- Дата: 2026-12-04\n"}]

        self.assertFalse(
            tu.diary_note_exists(GH(), "o/core", 15, alias="sand", date_iso="2026-12-04")
        )
        self.assertFalse(
            tu.diary_note_exists(GH(), "o/core", 15, alias="sandbox2", date_iso="2026-12-04")
        )
        self.assertTrue(
            tu.diary_note_exists(GH(), "o/core", 15, alias="sandbox", date_iso="2026-12-04")
        )

    def test_dedup_matches_date_exactly(self) -> None:
        class GH:
            def get_comments(self, repo, number):
                return [{"body": tu.DIARY_MARKER
                         + "\n- Проект: sandbox\n- Дата: 2026-12-04\n"}]

        self.assertFalse(
            tu.diary_note_exists(GH(), "o/core", 15, alias="sandbox", date_iso="2026-12-04x")
        )
        self.assertTrue(
            tu.diary_note_exists(GH(), "o/core", 15, alias="sandbox", date_iso="2026-12-04")
        )

    def test_diary_new_counter_lines_after_tasks(self) -> None:
        """T37 §4.4: Подавлено дублей/Отброшено/Не проверено после «Новых задач»."""
        verdict = {"verdict": "continue", "broken": ["a"], "missing": ["b", "c"], "tasks": []}
        counts = {
            "mismatches": 2, "tasks_created": 1, "would_create": 0,
            "duplicates_suppressed": 1, "dropped": 1, "unverified": 1,
        }
        note = tu.render_diary_note(
            verdict, live_url="https://example.test/", alias="sandbox",
            issue_repo="o/core", issue=13, queued_count=0,
            date_iso="2026-12-17", counts=counts, retries=["o/core#77"],
        )
        self.assertIn("- Расхождений: 2", note)  # confirmed, не сырое 3
        self.assertIn("- Новых задач: 1", note)
        self.assertIn("- Подавлено дублей: 1", note)
        self.assertIn("- Отброшено: 1", note)
        self.assertIn("- Не проверено: 1", note)
        self.assertIn("- Retry: o/core#77 (harness:retry)", note)
        # порядок §4.4: новые строки после «Новых задач»
        self.assertLess(note.index("- Новых задач: 1"), note.index("- Подавлено дублей: 1"))
        self.assertLess(note.index("- Подавлено дублей: 1"), note.index("- Отброшено: 1"))
        self.assertLess(note.index("- Отброшено: 1"), note.index("- Не проверено: 1"))
        self.assertLess(note.index("- Не проверено: 1"), note.index("- Retry: o/core#77"))
        # без retries строки Retry нет
        note_no_retry = tu.render_diary_note(
            verdict, live_url="https://example.test/", alias="sandbox",
            issue_repo="o/core", issue=13, queued_count=0,
            date_iso="2026-12-17", counts=counts,
        )
        self.assertNotIn("- Retry:", note_no_retry)

    def test_diary_dry_run_zero_created_tasks(self) -> None:
        """§2.6: dry-run -> Новых задач: 0 при would_create-находках."""
        verdict = {"verdict": "new_tasks", "broken": [], "missing": [], "tasks": [{"title": "B"}]}
        note = tu.render_diary_note(
            verdict, live_url="https://example.test/", alias="sandbox",
            issue_repo="o/core", issue=13, queued_count=0,
            date_iso="2026-12-17",
            counts={"mismatches": 0, "tasks_created": 0, "would_create": 1,
                    "duplicates_suppressed": 0, "dropped": 0, "unverified": 0},
        )
        self.assertIn("- Новых задач: 0", note)

    def test_parse_diary_fields_is_exact(self) -> None:
        fields = tu.parse_diary_fields(
            "- Проект: sandbox\n- Дата: 2026-12-04\n- Новых задач: 2\n"
        )
        self.assertEqual(fields["Проект"], "sandbox")
        self.assertEqual(fields["Дата"], "2026-12-04")
        self.assertEqual(fields["Новых задач"], "2")

    def test_dedup_api_error_does_not_raise(self) -> None:
        class GH:
            def get_comments(self, repo, number):
                raise RuntimeError("boom")

        self.assertFalse(
            tu.diary_note_exists(GH(), "o/core", 15, alias="sandbox", date_iso="2026-12-04")
        )


class VerdictCommentDedupTest(unittest.TestCase):
    """Полный вердикт не должен дублироваться при повторном test-user run."""

    RAW = json.dumps({
        "verdict": "done",
        "aligned_with_issue": True,
        "good": ["страница работает"],
        "broken": [],
        "missing": [],
        "tasks": [],
    })

    def _comment(self, raw: str | None = None) -> str:
        # T37: main рендерит вердикт в аннотированном режиме (findings +
        # счётчики), поэтому дедуп-эталон строится тем же путём.
        verdict = tu.parse_verdict(raw or self.RAW)
        findings = tu.annotate_findings(verdict, None, dry_run=True)
        return tu.render_comment(
            verdict,
            live_url="https://x.test/",
            shots=[],
            findings=findings,
            counts=tu.finding_counts(findings),
        )

    def _run_main(self, gh: FakeGH, raw: str | None = None) -> None:
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tu, "GitHub", lambda token: gh))
            stack.enter_context(mock.patch.object(tu, "collect_screenshots", return_value=[]))
            stack.enter_context(mock.patch.object(tu, "fetch_url", return_value=(200, b"<html></html>")))
            stack.enter_context(mock.patch.object(
                tu, "review_with_fallback", return_value=(raw or self.RAW, "model", [])))
            stack.enter_context(mock.patch.dict(
                os.environ, {"NVIDIA_API_KEY": "k", "GH_TOKEN": "t"}))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            tu.main([
                "--live-url", "https://x.test/",
                "--issue-repo", "o/core",
                "--issue", "13",
                "--out-dir", str(Path(tmp)),
            ])

    def test_same_old_comment_is_detected_without_new_hash_marker(self) -> None:
        gh = FakeGH()
        gh.comments = [{"body": self._comment()}]
        self.assertTrue(tu.verdict_comment_exists(gh, "o/core", 13, self._comment()))

    def test_changed_verdict_is_not_a_duplicate(self) -> None:
        gh = FakeGH()
        gh.comments = [{"body": self._comment()}]
        changed = json.dumps({"verdict": "continue", "broken": ["не работает"]})
        self.assertFalse(tu.verdict_comment_exists(gh, "o/core", 13, self._comment(changed)))

    def test_api_failure_does_not_suppress_new_verdict(self) -> None:
        class GH:
            def get_comments(self, repo, number):
                raise RuntimeError("boom")

        self.assertFalse(tu.verdict_comment_exists(GH(), "o/core", 13, self._comment()))

    def test_main_existing_verdict_is_not_reposted(self) -> None:
        # Полный вердикт уже есть в issue: повторный прогон не плодит
        # комментарии (дедуп вердикта), карточкой проекта владеет core.
        gh = FakeGH()
        gh.comments = [{"body": self._comment()}]
        self._run_main(gh)
        self.assertEqual([c for c in gh.calls if c[0] == "comment"], [])

    def test_main_posts_changed_full_report(self) -> None:
        gh = FakeGH()
        gh.comments = [{"body": self._comment()}]
        changed = json.dumps({"verdict": "continue", "broken": ["регрессия"]})
        self._run_main(gh, changed)
        # изменённый вердикт публикуется (плюс карточка проекта)
        verdicts = [b for b in gh.comment_bodies if tu.VERDICT_COMMENT_MARKER in b]
        self.assertEqual(len(verdicts), 1)
        self.assertIn("регрессия", verdicts[0])


class MainRobustnessTest(unittest.TestCase):
    """C2/L10/M13/M14: main не падает на сетевых сбоях и опциональных шагах."""

    RAW = json.dumps({"verdict": "continue", "tasks": []})
    TASK_RAW = json.dumps({
        "verdict": "new_tasks",
        "tasks": [{"title": "Добавить rate limit", "details": "429",
                   "priority": "high"}],
    })

    def _run(
        self,
        gh: FakeGH,
        *,
        extra_args: list[str] | None = None,
        env: dict[str, str] | None = None,
        github: Any = None,
        raw: str | None = None,
        patches: dict[str, dict] | None = None,
    ) -> tuple[int, dict, str]:
        captured: dict = {}
        stderr = io.StringIO()

        def fake_review(api_key, **kwargs):
            captured.update(kwargs)
            return raw or self.RAW, "model", []

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(
                tu, "GitHub", github or (lambda token: gh)))
            stack.enter_context(mock.patch.object(
                tu, "collect_screenshots", return_value=[]))
            stack.enter_context(mock.patch.object(
                tu, "fetch_url", return_value=(200, b"<html></html>")))
            stack.enter_context(mock.patch.object(
                tu, "review_with_fallback", side_effect=fake_review))
            for name, kwargs in (patches or {}).items():
                stack.enter_context(mock.patch.object(tu, name, **kwargs))
            stack.enter_context(mock.patch.dict(
                os.environ,
                {"NVIDIA_API_KEY": "k", "GH_TOKEN": "t", **(env or {})},
            ))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            rc = tu.main([
                "--live-url", "https://x.test/",
                "--issue-repo", "o/core",
                "--issue", "13",
                "--out-dir", str(Path(tmp)),
                *(extra_args or []),
            ])
        return rc, captured, stderr.getvalue()

    def test_spec_read_uses_target_token(self) -> None:
        """C2: SPEC.md читается target-клиентом, issue-клиент его не трогает."""
        issue_gh, target_gh = FakeGH(), FakeGH()

        def target_get_file(repo, path, ref="main"):
            assert repo == "o/sandbox" and path == "SPEC.md"
            return "# SPEC из target\n- требование"

        def issue_get_file(repo, path, ref="main"):
            raise AssertionError("SPEC must be read with target token")

        target_gh.get_file = target_get_file
        issue_gh.get_file = issue_get_file
        # §2.8: SPEC.md читается только когда учредительное issue закрыто (done).
        issue_gh.get_issue = lambda repo, number: {
            "state": "closed", "title": "t", "body": "b"
        }
        clients = {"issue": issue_gh, "target": target_gh}
        rc, captured, _ = self._run(
            issue_gh,
            github=lambda token: clients[token],
            env={"GH_TOKEN": "issue", "TARGET_TOKEN": "target"},
            extra_args=["--spec-repo", "o/sandbox"],
        )
        self.assertEqual(rc, 0)
        self.assertIn("SPEC из target", captured["issue_text"])

    def test_evidence_uses_harness_bot_login(self) -> None:
        """L10: evidence ищет комментарии настроенного бота, а не только default."""
        gh = FakeGH()
        gh.comments = [{
            "user": {"login": "custom-bot[bot]"},
            "id": 1,
            "created_at": "2026-12-01T00:00:00Z",
            "body": "<!-- harness-progress v1 -->\n- verify-live: ok",
        }]
        rc, captured, _ = self._run(gh, env={"HARNESS_BOT_LOGIN": "custom-bot[bot]"})
        self.assertEqual(rc, 0)
        self.assertIn("verify-live: ok", captured["evidence"])

    def test_network_failures_do_not_fail_run(self) -> None:
        """M14: URLError/TimeoutExpired live-страницы и скриншотов не роняют main."""
        gh = FakeGH()
        rc, _, stderr = self._run(
            gh,
            patches={
                "collect_screenshots": {
                    "side_effect": subprocess.TimeoutExpired("shoot", 240)
                },
                "fetch_url": {"side_effect": urllib.error.URLError("dns")},
            },
        )
        self.assertEqual(rc, 0)
        self.assertIn("screenshots failed", stderr)
        self.assertIn("live page failed", stderr)


class FetchRobustnessTest(unittest.TestCase):
    """M14: сетевые сбои live-страницы/скриншотов не проглатываются молча."""

    def test_fetch_url_urlerror_returns_empty(self) -> None:
        with mock.patch.object(
            tu.urllib.request, "urlopen", side_effect=urllib.error.URLError("dns")
        ):
            self.assertEqual(tu.fetch_url("https://x.test/"), (0, b""))

    def test_fetch_url_timeout_returns_empty(self) -> None:
        with mock.patch.object(
            tu.urllib.request, "urlopen", side_effect=TimeoutError("timed out")
        ):
            self.assertEqual(tu.fetch_url("https://x.test/"), (0, b""))

    def test_collect_screenshots_timeout_returns_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "shot-desktop.png").write_bytes(b"png")
            with mock.patch.object(
                tu.subprocess, "run",
                side_effect=subprocess.TimeoutExpired("shoot", 240),
            ):
                shots = tu.collect_screenshots(out, "https://x.test/")
        self.assertEqual([p.name for p in shots], ["shot-desktop.png"])


class GetCommentsPaginationTest(unittest.TestCase):
    """get_comments обязан тянуть все страницы, а не только первую (30 шт.).

    Долгоживущий founding issue копит сотни комментариев; без пагинации
    ревьюер терял самые свежие evidence/вердикты из конца списка.
    """

    def test_get_comments_walks_pages(self) -> None:
        gh = tu.GitHub("t")
        calls: list[str] = []

        def fake_request(method, path, data=None):
            calls.append(path)
            if path.endswith("page=1"):
                return [{"id": i, "body": f"c{i}"} for i in range(100)]
            if path.endswith("page=2"):
                return [{"id": 100 + i, "body": f"c{100 + i}"} for i in range(7)]
            raise AssertionError(f"unexpected path {path}")

        with mock.patch.object(gh, "_request", side_effect=fake_request):
            comments = gh.get_comments("o/core", 13)

        self.assertEqual(len(comments), 107)
        self.assertEqual(calls, [
            "/repos/o/core/issues/13/comments?per_page=100&page=1",
            "/repos/o/core/issues/13/comments?per_page=100&page=2",
        ])


class UrlFactsTest(unittest.TestCase):
    """TESTUSER_ACCURACY v3 §2.2/§2.4/§1.3/§3: T3, T4, T5, T12, T13."""

    LIVE = "https://free-autonomy-harness.github.io/fah-console/"
    OLD = "https://free-autonomy-harness.github.io/harness-console/"

    def _run_main(
        self,
        *,
        verdict_raw: str,
        live_url: str | None = None,
        extra_args: list[str] | None = None,
        env_extra: dict[str, str] | None = None,
        use_real_fetch_url: bool = False,
        urlopen_error: Exception | None = None,
    ) -> tuple[int, dict, FakeGH, list[str], list[str], list[str], str, list[str]]:
        gh = FakeGH()
        tokens: list[str] = []
        fetch_calls: list[str] = []
        urlopen_calls: list[str] = []
        prompts: list[str] = []

        def factory(token: str) -> FakeGH:
            tokens.append(token)
            return gh

        def fake_fetch(url: str, timeout: int = 45) -> tuple[int, bytes]:
            fetch_calls.append(url)
            return 200, b"<html></html>"

        def fake_urlopen(req, timeout=45):  # noqa: ANN001 - fake for urllib
            urlopen_calls.append(req.full_url)
            raise urlopen_error or AssertionError("unexpected urlopen")

        def fake_review(*_args, **kwargs):  # noqa: ANN001
            prompts.append(str(kwargs.get("prompt") or ""))
            return verdict_raw, "model", []

        live = live_url or self.LIVE
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tu, "GitHub", factory))
            stack.enter_context(
                mock.patch.object(tu, "collect_screenshots", return_value=[])
            )
            if use_real_fetch_url:
                stack.enter_context(
                    mock.patch.object(tu.urllib.request, "urlopen", fake_urlopen)
                )
            else:
                stack.enter_context(mock.patch.object(tu, "fetch_url", fake_fetch))
            stack.enter_context(
                mock.patch.object(tu, "review_with_fallback", side_effect=fake_review)
            )
            stack.enter_context(mock.patch.object(tu, "MAX_TASKS_PER_RUN", 1))
            env = {
                "NVIDIA_API_KEY": "k",
                "GH_TOKEN": "gh-token",
                "TARGET_TOKEN": "",
            }
            env.update(env_extra or {})
            stack.enter_context(mock.patch.dict(os.environ, env))
            out = io.StringIO()
            err = io.StringIO()
            stack.enter_context(contextlib.redirect_stdout(out))
            stack.enter_context(contextlib.redirect_stderr(err))
            rc = tu.main(
                [
                    "--live-url",
                    live,
                    "--issue-repo",
                    "o/core",
                    "--issue",
                    "13",
                    "--out-dir",
                    str(Path(tmp)),
                    *(extra_args or []),
                ]
            )
        return rc, json.loads(out.getvalue()), gh, tokens, fetch_calls, prompts, err.getvalue(), urlopen_calls

    def test_url_facts_are_normalized_current_vs_historical(self) -> None:
        """T3: нормализация, пары из реального config, old не фетчится."""
        self.assertEqual(
            tu.normalize_url("http://EXAMPLE.com:80/Path/?b=2&a=1#frag"),
            "https://example.com/Path?a=1&b=2",
        )
        self.assertEqual(
            tu.normalize_url("https://EXAMPLE.com:443"), "https://example.com/"
        )
        self.assertEqual(
            tu.normalize_url("https://example.com:8443/x/"),
            "https://example.com:8443/x",
        )
        # Пары — из реального config/test-user-rename-pairs.yml (не из core).
        pairs = tu.load_rename_pairs()
        self.assertIn({"old": self.OLD, "new": self.LIVE}, pairs)
        config_text = tu.RENAME_PAIRS_PATH.read_text(encoding="utf-8")
        self.assertEqual(tu._parse_rename_pairs_text(config_text), pairs)
        # Runtime workflow без PyYAML: тот же результат даёт stdlib-парсер.
        with mock.patch.dict(sys.modules, {"yaml": None}):
            self.assertEqual(tu.load_rename_pairs(), pairs)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(tu.load_rename_pairs(Path(tmp) / "missing.yml"), [])
            broken = Path(tmp) / "broken.yml"
            broken.write_text(
                "version: 1\npairs:\n  - old: https://x.test/\n", encoding="utf-8"
            )
            self.assertEqual(tu.load_rename_pairs(broken), [])
        self.assertEqual(
            tu.classify_url(
                "http://FREE-AUTONOMY-HARNESS.GITHUB.IO:80/fah-console",
                live_url=self.LIVE,
                rename_pairs=pairs,
            ),
            "current",
        )
        self.assertEqual(
            tu.classify_url(self.OLD, live_url=self.LIVE, rename_pairs=pairs),
            "renamed",
        )
        self.assertEqual(
            tu.classify_url(
                "https://other.example/x", live_url=self.LIVE, rename_pairs=pairs
            ),
            "historical",
        )
        # Факты всегда содержат ключевые поля; лимиты §1.3 соблюдены.
        empty = tu.build_run_facts(
            live_url=self.LIVE,
            live_url_status=200,
            target_repo="",
            repo_exists=None,
        )
        self.assertEqual(empty["target_repo"], "")
        self.assertIs(empty["repo_exists"], False)
        many_urls = [f"https://x{i}.test/{'p' * 40}" for i in range(15)]
        capped = tu.build_run_facts(
            live_url=self.LIVE,
            live_url_status=200,
            target_repo="o/target",
            repo_exists=True,
            findings=many_urls,
            witnesses=[
                {
                    "ref": f"o/target#{i}-" + "x" * 500,
                    "class": "open",
                    "retry": False,
                }
                for i in range(10)
            ],
        )
        self.assertLessEqual(len(capped["urls"]), tu.FACTS_MAX_ITEMS)
        self.assertLessEqual(
            len(json.dumps(capped, ensure_ascii=False)), tu.FACTS_MAX_CHARS
        )
        # Main: old URL из находки только классифицируется, fetch == [live].
        verdict_raw = json.dumps(
            {
                "verdict": "continue",
                "broken": [f"Старый адрес {self.OLD} лежит (404)"],
                "missing": [],
                "tasks": [],
            }
        )
        rc, summary, _gh, _tokens, fetch_calls, prompts, _err, _url = self._run_main(
            verdict_raw=verdict_raw
        )
        self.assertEqual(rc, 0)
        self.assertEqual(fetch_calls, [self.LIVE])
        self.assertEqual(summary["facts"]["live_url"], self.LIVE)
        self.assertEqual(summary["facts"]["target_repo"], "")
        self.assertIs(summary["facts"]["repo_exists"], False)
        by_url = {entry["url"]: entry for entry in summary["facts"]["urls"]}
        self.assertEqual(by_url[self.OLD]["role"], "renamed")
        self.assertEqual(by_url[self.OLD]["current"], self.LIVE)
        self.assertEqual(len(prompts), 1)
        self.assertIn("## Факты прогона", prompts[0])

    def test_fetch_url_unreachable_is_fail_soft(self) -> None:
        """T4: URLError/timeout -> (0, b""), main=0, находка unverified."""
        for exc in (urllib.error.URLError("boom"), TimeoutError("slow")):
            with self.subTest(exc=type(exc).__name__):
                def fake_urlopen(req, timeout=45, exc=exc):  # noqa: ANN001
                    raise exc

                err = io.StringIO()
                with mock.patch.object(
                    tu.urllib.request, "urlopen", fake_urlopen
                ), contextlib.redirect_stderr(err):
                    self.assertEqual(tu.fetch_url(self.LIVE), (0, b""))
                self.assertIn("live URL unreachable", err.getvalue())

        def http_error_urlopen(req, timeout=45):  # noqa: ANN001
            raise tu.urllib.error.HTTPError(
                req.full_url, 404, "Not Found", None, io.BytesIO(b"nope")
            )

        with mock.patch.object(tu.urllib.request, "urlopen", http_error_urlopen):
            self.assertEqual(tu.fetch_url(self.LIVE), (404, b"nope"))

        verdict_raw = json.dumps(
            {
                "verdict": "continue",
                "broken": [f"{self.LIVE} не открывается: сайт лежит"],
                "missing": [],
                "tasks": [],
            }
        )
        rc, summary, _gh, _tokens, _fetch, prompts, err_text, urlopen_calls = (
            self._run_main(
                verdict_raw=verdict_raw,
                use_real_fetch_url=True,
                urlopen_error=urllib.error.URLError("boom"),
            )
        )
        self.assertEqual(rc, 0)
        self.assertEqual(urlopen_calls, [self.LIVE])
        self.assertEqual(len(prompts), 1)  # LLM вызван несмотря на unreachable
        self.assertIn("live URL unreachable", err_text)
        self.assertEqual(summary["facts"]["live_url_status"], 0)
        dispositions = {
            item["disposition"] for item in summary["finding_dispositions"]
        }
        self.assertEqual(dispositions, {"unverified"})

    def test_contradicted_only_for_current_url_with_2xx(self) -> None:
        """T5: contradicted только current+2xx; RUBRIC содержит правило URL."""
        pairs = tu.load_rename_pairs()

        def facts(status: int) -> dict:
            return tu.build_run_facts(
                live_url=self.LIVE,
                live_url_status=status,
                target_repo="o/target",
                repo_exists=True,
                rename_pairs=pairs,
            )

        down_current = f"{self.LIVE} лежит"
        self.assertEqual(
            tu.live_url_finding_disposition(
                down_current, facts(200), rename_pairs=pairs
            ),
            "contradicted",
        )
        self.assertEqual(
            tu.live_url_finding_disposition(
                down_current, facts(404), rename_pairs=pairs
            ),
            "",
        )
        self.assertEqual(
            tu.live_url_finding_disposition(
                f"{self.OLD} лежит (404)", facts(200), rename_pairs=pairs
            ),
            "historical_url",
        )
        # 2xx не опровергает содержательные претензии (missing feature).
        self.assertEqual(
            tu.live_url_finding_disposition(
                f"{self.LIVE} нет кнопки оплаты", facts(200), rename_pairs=pairs
            ),
            "",
        )
        rendered = tu.rubric_with_facts(facts(200))
        self.assertTrue(rendered.startswith(tu.RUBRIC.rstrip()))
        self.assertIn(
            f"Правило URL: Текущий живой URL проекта: {self.LIVE}.", rendered
        )
        self.assertIn("Правило репозитория:", rendered)
        self.assertNotIn("Правило URL", tu.RUBRIC)
        self.assertNotIn("Правило репозитория", tu.RUBRIC)

    def test_repo_existence_uses_target_token_only_and_404_is_unknown(
        self,
    ) -> None:
        """T12: только TARGET_TOKEN; 403/404/URLError -> None; "" -> False."""
        calls: list[tuple[str, str, str]] = []
        tokens: list[str] = []

        def make_factory(behavior: object):
            def factory(token: str):
                tokens.append(token)

                class Fake:
                    def _request(self, method: str, path: str, data=None):  # noqa: ANN001
                        calls.append((token, method, path))
                        if behavior == "ok":
                            return {"full_name": "o/target"}
                        if isinstance(behavior, int):
                            raise tu.urllib.error.HTTPError(
                                path, behavior, "err", None, None
                            )
                        raise behavior  # type: ignore[misc]

                return Fake()

            return factory

        with mock.patch.dict(os.environ, {"GH_TOKEN": "gh-token"}):
            tokens.clear()
            calls.clear()
            with mock.patch.object(tu, "GitHub", make_factory("ok")):
                self.assertTrue(tu.repo_exists("o/target", "target-token"))
            self.assertEqual(tokens, ["target-token"])
            self.assertNotIn("gh-token", tokens)
            self.assertEqual(calls, [("target-token", "GET", "/repos/o/target")])

            for code in (403, 404):
                with self.subTest(code=code), mock.patch.object(
                    tu, "GitHub", make_factory(code)
                ):
                    self.assertIsNone(tu.repo_exists("o/target", "target-token"))

            for exc in (urllib.error.URLError("boom"), TimeoutError("slow")):
                with self.subTest(exc=type(exc).__name__), mock.patch.object(
                    tu, "GitHub", make_factory(exc)
                ):
                    self.assertIsNone(tu.repo_exists("o/target", "target-token"))

            # Нет токена -> None без GitHub; нет repo -> False без API.
            for repo, token, expected in (
                ("o/target", "", None),
                ("o/target", "  ", None),
                ("", "target-token", False),
                ("  ", "target-token", False),
            ):
                tokens.clear()
                calls.clear()
                with mock.patch.object(tu, "GitHub", make_factory("ok")):
                    self.assertIs(tu.repo_exists(repo, token), expected)
                self.assertEqual(tokens, [])
                self.assertEqual(calls, [])

        # Main читает TARGET_TOKEN один раз и переиспользует для repo_exists.
        source = Path(tu.__file__).read_text(encoding="utf-8")
        self.assertEqual(source.count('os.environ.get("TARGET_TOKEN"'), 1)
        verdict_raw = json.dumps(
            {"verdict": "continue", "broken": [], "missing": [], "tasks": []}
        )
        rc, summary, _gh, main_tokens, _fetch, _prompts, _err, _url = self._run_main(
            verdict_raw=verdict_raw,
            extra_args=["--spec-repo", "o/target"],
            env_extra={"TARGET_TOKEN": "target-token"},
        )
        self.assertEqual(rc, 0)
        self.assertEqual(main_tokens, ["gh-token", "target-token", "target-token"])
        self.assertEqual(summary["facts"]["target_repo"], "o/target")
        self.assertIs(summary["facts"]["repo_exists"], True)

    def test_existing_repo_contradicts_only_pure_create_request(self) -> None:
        """T13: чистое «создать репо» -> contradicted; UI -> related-видимая."""
        for text in (
            "Создать репозиторий для проекта",
            "Нужен новый репозиторий",
            "репозитория нет",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    tu.repo_finding_disposition(text, True), "contradicted"
                )
        for text in (
            "Добавить кнопку создания репозитория",
            "Форма создания репозитория не работает",
            "Нужна страница создания репозитория",
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    tu.repo_finding_disposition(text, True),
                    "related_to_existing_repo",
                )
        self.assertEqual(
            tu.repo_finding_disposition("Создать репозиторий", None), "unverified"
        )
        self.assertEqual(tu.repo_finding_disposition("Создать репозиторий", False), "")
        self.assertEqual(
            tu.repo_finding_disposition("Добавить кнопку оплаты", True), ""
        )
        rendered = tu.rubric_with_facts(
            {"live_url": self.LIVE, "repo_exists": True}
        )
        self.assertIn("только если в нём нет UI/кнопки/формы", rendered)

        for text, expected in (
            ("Создать репозиторий для проекта", "contradicted"),
            (
                "Добавить кнопку создания репозитория",
                "related_to_existing_repo",
            ),
        ):
            verdict_raw = json.dumps(
                {
                    "verdict": "continue",
                    "broken": [],
                    "missing": [text],
                    "tasks": [],
                }
            )
            rc, summary, *_rest, _err, _url = self._run_main(
                verdict_raw=verdict_raw,
                extra_args=["--spec-repo", "o/target"],
                env_extra={"TARGET_TOKEN": "target-token"},
            )
            self.assertEqual(rc, 0)
            self.assertIs(summary["facts"]["repo_exists"], True)
            self.assertEqual(len(summary["finding_dispositions"]), 1)
            self.assertEqual(
                summary["finding_dispositions"][0]["disposition"], expected
            )
            self.assertEqual(summary["finding_dispositions"][0]["text"], text)


class CountersCapTest(unittest.TestCase):
    """T14/T15 end-to-end (§2.5/§2.6): cap после дедупа, счётчики из одного
    аннотированного списка, подавление видимо, findings-артефакт без секретов."""

    T15_VERDICT = json.dumps({
        "verdict": "new_tasks",
        "aligned_with_issue": True,
        "good": ["ок"],
        "broken": ["a", "a", "b"],
        "missing": ["c", "https://x.test/ не открывается"],
        "tasks": [
            {"title": "Дубль", "details": "уже есть", "priority": "high"},
            {"title": "Задача B", "details": "сделать B", "priority": "high"},
            {"title": "Задача C", "details": "сделать C", "priority": "medium"},
        ],
    })

    DUP_ISSUE = {
        "id": 9077,
        "number": 77,
        "title": "[test-user] Дубль",
        "body": "Родитель: o/core#13\n\n## Что сделать\nуже есть",
        "state": "open",
    }

    def _run_main(
        self,
        gh: FakeGH,
        verdict_raw: str,
        *,
        dry_run: bool = False,
        max_tasks: int = 1,
        extra_args: list[str] | None = None,
        env_extra: dict[str, str] | None = None,
    ) -> tuple[int, dict, dict]:
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(tu, "GitHub", lambda token: gh))
            stack.enter_context(mock.patch.object(
                tu, "collect_screenshots", return_value=[]))
            # live_url_status=0: находка d с текущим URL -> unverified (§2.2)
            stack.enter_context(mock.patch.object(
                tu, "fetch_url", return_value=(0, b"")))
            stack.enter_context(mock.patch.object(
                tu, "review_with_fallback", return_value=(verdict_raw, "model", [])))
            stack.enter_context(mock.patch.object(tu, "MAX_TASKS_PER_RUN", max_tasks))
            stack.enter_context(mock.patch.dict(os.environ, {
                "NVIDIA_API_KEY": "k", "GH_TOKEN": "t", **(env_extra or {}),
            }))
            out = io.StringIO()
            stack.enter_context(contextlib.redirect_stdout(out))
            rc = tu.main([
                "--live-url", "https://x.test/",
                "--issue-repo", "o/core",
                "--issue", "13",
                "--out-dir", str(Path(tmp)),
                *(["--dry-run"] if dry_run else []),
                *(extra_args or []),
            ])
            summary = json.loads(out.getvalue())
            artifacts: dict[str, Any] = {}
            for name in ("test-user-findings.json", "test-user-dedup.json",
                         "test-user-ledger.json"):
                path = Path(tmp) / name
                artifacts[name] = (
                    json.loads(path.read_text(encoding="utf-8"))
                    if path.exists() else None
                )
        return rc, summary, artifacts

    def _comment(self, gh: FakeGH) -> str:
        return next(
            body for body in gh.comment_bodies if tu.VERDICT_COMMENT_MARKER in body
        )

    def _diary(self, gh: FakeGH) -> str:
        return next(body for body in gh.comment_bodies if tu.DIARY_MARKER in body)

    def test_t14_three_findings_two_identical_three_lines(self) -> None:
        """TC1/T14: 3 находки (2 одинаковые) -> 3 строки, Расхождений: 2."""
        gh = FakeGH()
        verdict = json.dumps({
            "verdict": "continue", "broken": ["a", "a", "b"], "missing": [], "tasks": [],
        })
        rc, summary, artifacts = self._run_main(gh, verdict)
        self.assertEqual(rc, 0)
        broken = [f for f in summary["findings"] if f["kind"] == "broken"]
        self.assertEqual(len(broken), 3)
        self.assertEqual(
            [f["status"] for f in broken], ["confirmed", "duplicate_repeat", "confirmed"]
        )
        self.assertEqual(summary["counts"]["mismatches"], 2)
        comment = self._comment(gh)
        section = comment.split("### Сломано/раздражает", 1)[1].split("###", 1)[0]
        items = [line for line in section.splitlines() if line.startswith("- ")]
        self.assertEqual(len(items), 3)  # ничего не удалено
        self.assertIn("- Расхождений: 2", comment)

    def test_t15_live_cap_after_dedup_full_matrix(self) -> None:
        """TC2/T15: MAX_TASKS_PER_RUN=1, dup(A)+create(B)+create(C)."""
        gh = FakeGH()
        gh.open_issues = [dict(self.DUP_ISSUE)]
        rc, summary, artifacts = self._run_main(
            gh, self.T15_VERDICT, max_tasks=1, extra_args=["--diary-issue", "15"],
        )
        self.assertEqual(rc, 0)
        findings = summary["findings"]
        self.assertEqual(len(findings), 8)  # 3 broken + 2 missing + 3 tasks
        task_by_id = {f["id"]: f for f in findings if f["kind"] == "task"}
        self.assertEqual(task_by_id["task-1"]["status"], "duplicate")
        self.assertEqual(task_by_id["task-1"]["witness"], "o/core#77")
        self.assertEqual(task_by_id["task-2"]["status"], "created")
        self.assertEqual(task_by_id["task-3"]["status"], "create_blocked")
        self.assertEqual(task_by_id["task-3"]["reason"], "task cap reached")
        missing_by_id = {f["id"]: f for f in findings if f["kind"] == "missing"}
        self.assertEqual(missing_by_id["missing-2"]["status"], "unverified")
        # Счётчики (§4.2/§4.3): один источник
        self.assertEqual(summary["counts"], {
            "mismatches": 3, "tasks_created": 1, "would_create": 0,
            "duplicates_suppressed": 1, "dropped": 0, "unverified": 1,
        })
        self.assertEqual(
            artifacts["test-user-findings.json"]["counts"], summary["counts"]
        )
        # T15 diary-поля точно такие, parse_diary_fields читает
        fields = tu.parse_diary_fields(self._diary(gh))
        self.assertEqual(fields["Расхождений"], "3")
        self.assertEqual(fields["Новых задач"], "1")
        self.assertEqual(fields["Подавлено дублей"], "1")
        self.assertEqual(fields["Не проверено"], "1")
        # queued: would_create только у B; C create_blocked с причиной
        queued = summary["queued"]
        self.assertEqual([q["would_create"] for q in queued], [False, True, False])
        self.assertTrue(queued[2]["create_blocked"])
        self.assertEqual(queued[2]["create_blocked_reason"], "task cap reached")
        # Подавление видно человеку (§2.3-visibility)
        comment = self._comment(gh)
        self.assertIn("- Подавлено как дубль: **Дубль** → o/core#77", comment)
        self.assertIn("(state=open, state_reason=, completed=false, retry=false, ", comment)
        self.assertIn("### Сводка прогона", comment)
        self.assertIn("- Подавлено дублей: 1", comment)

    def test_t15_dry_run_would_create_vs_create_blocked(self) -> None:
        """TC3: dry-run — B=would_create, C=create_blocked, ноль записей."""
        gh = FakeGH()
        gh.open_issues = [dict(self.DUP_ISSUE)]
        rc, summary, artifacts = self._run_main(gh, self.T15_VERDICT, dry_run=True)
        self.assertEqual(rc, 0)
        task_by_id = {f["id"]: f for f in summary["findings"] if f["kind"] == "task"}
        self.assertEqual(task_by_id["task-2"]["status"], "would_create")
        self.assertEqual(task_by_id["task-2"]["badge"], "[would create]")
        self.assertEqual(task_by_id["task-3"]["status"], "create_blocked")
        self.assertEqual(task_by_id["task-3"]["reason"], "task cap reached")
        self.assertEqual(summary["counts"]["tasks_created"], 0)
        self.assertEqual(summary["counts"]["would_create"], 1)
        # queued[].would_create истинно только у B
        self.assertEqual(
            [q["would_create"] for q in summary["queued"]], [False, True, False]
        )
        # «Новых задач: 0» в дневниковой форме из тех же счётчиков
        note = tu.render_diary_note(
            tu.parse_verdict(self.T15_VERDICT), live_url="https://x.test/",
            alias="", issue_repo="o/core", issue=13, queued_count=0,
            date_iso="2026-12-17", counts=summary["counts"],
        )
        self.assertIn("- Новых задач: 0", note)
        # ноль GitHub-записей
        self.assertEqual(
            [c for c in gh.calls if c[0] in ("create_issue", "comment", "add_sub_issue")],
            [],
        )

    def test_duplicate_first_does_not_eat_cap(self) -> None:
        """TC4: дубликат первым — cap=1 всё равно уходит следующей задаче."""
        gh = FakeGH()
        gh.open_issues = [dict(self.DUP_ISSUE)]
        verdict = json.dumps({
            "verdict": "new_tasks",
            "tasks": [
                {"title": "Дубль", "details": "уже есть", "priority": "high"},
                {"title": "Задача B", "details": "сделать B", "priority": "medium"},
                {"title": "Задача C", "details": "сделать C", "priority": "low"},
            ],
        })
        rc, summary, artifacts = self._run_main(gh, verdict, max_tasks=1)
        self.assertEqual(rc, 0)
        self.assertEqual([q["number"] for q in summary["queued"]], [77, 101, None])
        self.assertEqual(
            [c for c in gh.calls if c[0] == "create_issue"],
            [("create_issue", "o/core", "[test-user] Задача B", ("harness:backlog",))],
        )
        self.assertEqual(summary["queued"][2]["create_blocked_reason"], "task cap reached")

    def test_open_duplicate_is_not_suppression(self) -> None:
        """TC5: collapsed open_duplicate — не подавление, счётчик не растёт."""
        gh = FakeGH()
        gh.open_issues = [dict(self.DUP_ISSUE), {**dict(self.DUP_ISSUE), "id": 9078, "number": 78}]
        verdict = json.dumps({
            "verdict": "new_tasks",
            "tasks": [{"title": "Дубль", "details": "уже есть", "priority": "high"}],
        })
        rc, summary, artifacts = self._run_main(gh, verdict, max_tasks=1)
        self.assertEqual(rc, 0)
        dedup = artifacts["test-user-dedup.json"]
        open_dups = [d for d in dedup["duplicates"] if d["reason"] == "open_duplicate"]
        self.assertEqual([d["duplicate_of"] for d in open_dups], ["o/core#77"])
        # кандидат подавлен open-canonical #77 — witness-подавление, счётчик 1
        self.assertEqual(summary["counts"]["duplicates_suppressed"], 1)
        # facts.witnesses не содержит open_duplicate (правило уже в данных)
        self.assertEqual(
            [w["ref"] for w in summary["facts"]["witnesses"]], ["o/core#77"]
        )

    def test_alias_scope_out_of_scope_records_do_not_suppress(self) -> None:
        """TC9: вне-scope записи не подавляют; счётчики только по in-scope."""
        verdict = json.dumps({
            "verdict": "new_tasks",
            "tasks": [{"key": "thing", "title": "Thing", "details": "d", "priority": "high"}],
        })

        def marked(key: str) -> dict:
            marker = json.dumps(
                {"key": key, "title": "thing", "title_sha256": "s", "details_sha256": "d"},
                sort_keys=True,
            )
            return {
                "id": 9020, "number": 20, "title": "[console] Thing",
                "body": f"<!-- harness-test-user-request v1 {marker} -->\n\nРодитель: o/core#13",
                "state": "open",
            }

        gh = FakeGH()
        gh.open_issues = [marked("other.thing")]
        rc, summary, artifacts = self._run_main(
            gh, verdict, max_tasks=1, extra_args=["--target-alias", "console"],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(
            [c for c in gh.calls if c[0] == "create_issue"],
            [("create_issue", "o/core", "[console] Thing",
              ("harness:backlog", "target:console"))],
        )
        self.assertEqual(summary["counts"]["duplicates_suppressed"], 0)
        # in-scope запись с тем же key подавляет
        gh2 = FakeGH()
        gh2.open_issues = [marked("console.thing")]
        rc2, summary2, artifacts2 = self._run_main(
            gh2, verdict, max_tasks=1, extra_args=["--target-alias", "console"],
        )
        self.assertEqual(rc2, 0)
        self.assertEqual([c for c in gh2.calls if c[0] == "create_issue"], [])
        self.assertEqual(summary2["counts"]["duplicates_suppressed"], 1)

    def test_retry_lines_only_for_closed_harness_retry(self) -> None:
        """TC14: Retry-строка/[] — только closed+label; open/reopened — нет."""
        verdict = json.dumps({
            "verdict": "new_tasks",
            "tasks": [{"title": "Дубль", "details": "уже есть", "priority": "high"}],
        })
        # closed + harness:retry: witness пропущен, задача создана заново
        gh = FakeGH()
        gh.open_issues = [
            {**dict(self.DUP_ISSUE), "state": "closed", "state_reason": "completed",
             "labels": [{"name": "harness:retry"}]},
        ]
        rc, summary, artifacts = self._run_main(
            gh, verdict, max_tasks=1, extra_args=["--diary-issue", "15"],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(summary["counts"]["tasks_created"], 1)
        self.assertEqual(len(summary["dedup"]["retries"]), 1)
        self.assertEqual(summary["dedup"]["retries"][0]["issue"], 77)
        self.assertEqual(summary["dedup"]["retries"][0]["reason"], "harness:retry")
        self.assertIn("- Retry: o/core#77 (harness:retry)", self._comment(gh))
        self.assertIn("- Retry: o/core#77 (harness:retry)", self._diary(gh))
        # open + harness:retry / reopened: retry=true в данных, Retry-строк нет
        for extra in (
            {"labels": [{"name": "harness:retry"}]},
            {"state_reason": "reopened"},
        ):
            with self.subTest(open_variant=extra):
                gh2 = FakeGH()
                gh2.open_issues = [{**dict(self.DUP_ISSUE), **extra}]
                rc2, summary2, artifacts2 = self._run_main(
                    gh2, verdict, max_tasks=1, extra_args=["--diary-issue", "15"],
                )
                self.assertEqual(rc2, 0)
                self.assertEqual(summary2["counts"]["duplicates_suppressed"], 1)
                self.assertTrue(summary2["queued"][0]["retry"])
                self.assertEqual(summary2["dedup"]["retries"], [])
                self.assertNotIn("- Retry:", self._comment(gh2))
                self.assertNotIn("- Retry:", self._diary(gh2))

    def test_counts_single_source_artifact_summary_diary(self) -> None:
        """TC12: counts в findings.json == сводке == diary-полям."""
        gh = FakeGH()
        gh.open_issues = [dict(self.DUP_ISSUE)]
        rc, summary, artifacts = self._run_main(
            gh, self.T15_VERDICT, max_tasks=1, extra_args=["--diary-issue", "15"],
        )
        artifact_counts = artifacts["test-user-findings.json"]["counts"]
        self.assertEqual(artifact_counts, summary["counts"])
        comment = self._comment(gh)
        summary_block = comment.split("### Сводка прогона", 1)[1]
        summary_block = summary_block.split("<!-- harness-test-user v1 -->", 1)[0]
        rendered = tu.parse_diary_fields(summary_block)
        expected = {
            "Расхождений": artifact_counts["mismatches"],
            "Новых задач": artifact_counts["tasks_created"],
            "Подавлено дублей": artifact_counts["duplicates_suppressed"],
            "Отброшено": artifact_counts["dropped"],
            "Не проверено": artifact_counts["unverified"],
        }
        for key, value in expected.items():
            self.assertEqual(rendered[key], str(value), key)
        diary_rendered = tu.parse_diary_fields(self._diary(gh))
        for key, value in expected.items():
            self.assertEqual(diary_rendered[key], str(value), key)

    def test_thirteen_broken_all_printed_with_summary(self) -> None:
        """TC13: 13 broken — все напечатаны; подавление и сводка на месте."""
        gh = FakeGH()
        texts = [f"поломка номер {i}" for i in range(13)]
        verdict = json.dumps({
            "verdict": "continue", "broken": texts, "missing": [], "tasks": [],
        })
        rc, summary, artifacts = self._run_main(
            gh, verdict, max_tasks=1, extra_args=["--diary-issue", "15"],
        )
        self.assertEqual(rc, 0)
        comment = self._comment(gh)
        for text in texts:
            self.assertIn(f"- {text} [confirmed]", comment)
        self.assertEqual(len(artifacts["test-user-findings.json"]["findings"]), 13)
        self.assertIn("### Сводка прогона", comment)

    def test_findings_artifact_matches_comment_and_has_no_secrets(self) -> None:
        """TC15: без токенов; тексты находок = то, что в публичном комментарии."""
        gh = FakeGH()
        gh.open_issues = [dict(self.DUP_ISSUE)]
        rc, summary, artifacts = self._run_main(
            gh, self.T15_VERDICT, max_tasks=1, extra_args=["--diary-issue", "15"],
            env_extra={"NVIDIA_API_KEY": "sk-nvidia-secret-token-123",
                       "GH_TOKEN": "gh-token-secret-value-456"},
        )
        self.assertEqual(rc, 0)
        findings_payload = artifacts["test-user-findings.json"]
        raw = json.dumps(findings_payload, ensure_ascii=False)
        self.assertNotIn("sk-nvidia-secret-token-123", raw)
        self.assertNotIn("gh-token-secret-value-456", raw)
        comment = self._comment(gh)
        for finding in findings_payload["findings"]:
            self.assertIn(finding["text"], comment)
        # никаких тел issue/транскриптов в findings-артефакте
        self.assertNotIn("## Что сделать", raw)

    def test_open_witness_without_source_id_is_not_linked(self) -> None:
        """Гард линка: у witness без внутреннего id add_sub_issue не зовётся."""
        gh = FakeGH()
        issue = dict(self.DUP_ISSUE)
        del issue["id"]
        gh.open_issues = [issue]
        verdict = json.dumps({
            "verdict": "new_tasks",
            "tasks": [{"title": "Дубль", "details": "уже есть", "priority": "high"}],
        })
        rc, summary, artifacts = self._run_main(gh, verdict, max_tasks=1)
        self.assertEqual(rc, 0)
        self.assertEqual([c for c in gh.calls if c[0] == "add_sub_issue"], [])
        self.assertTrue(summary["queued"][0]["duplicate"])
        self.assertFalse(summary["queued"][0]["sub_issue_linked"])

    def test_queued_compat_fields_preserved(self) -> None:
        """TC16: duplicate_reason = match-kind; v3-поля на месте; счётчики из статусов."""
        gh = FakeGH()
        gh.open_issues = [dict(self.DUP_ISSUE)]
        rc, summary, artifacts = self._run_main(gh, self.T15_VERDICT, max_tasks=1)
        self.assertEqual(rc, 0)
        queued = summary["queued"]
        # match-kind: legacy-запись с key-совпадением -> legacy_key
        # (queued_duplicate_reason), v3-tier reason живёт в findings/dedup.
        self.assertEqual(queued[0]["duplicate_reason"], "legacy_key")
        self.assertEqual(queued[0]["state"], "open")
        self.assertEqual(queued[0]["duplicate_of"], "o/core#77")
        self.assertTrue(queued[0]["duplicate"])
        self.assertFalse(queued[0]["resolved"])
        self.assertEqual(queued[1]["state"], "open")
        self.assertEqual(queued[1]["key"], queued[1]["key"])
        self.assertTrue(queued[1]["sub_issue_linked"])
        self.assertTrue(queued[2]["create_blocked"])
        # счётчики из статусов, не из queued (queued[].would_create у созданных истинно)
        self.assertEqual([q["would_create"] for q in queued], [False, True, False])
        self.assertEqual(summary["counts"]["tasks_created"], 1)
        self.assertEqual(summary["counts"]["duplicates_suppressed"], 1)


if __name__ == "__main__":
    unittest.main()
