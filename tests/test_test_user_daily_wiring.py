"""Wiring Harness² browser-схемы в test-user workflow/вердикт (daily-ready).

Покрывает:
- scripts/test_user_task.py: out/task.txt + out/issue.json из title+body
  issue (run-сводка вырезана), fail-soft при недоступном issue/пустом
  токене/битом номере (шаг не падает, файлов нет);
- test_user_scheme.run_scheme(task_optional=True): пустое задание не валит
  схему — A explore + C verify без цели, goal-кандидат B пропущен и виден в
  skipped_candidates; по умолчанию (без флага) пустое задание fail-closed;
- test_user.py: confirmed browser-findings вливаются в вердикт (kind=browser,
  status=confirmed, тот же счётчик mismatches), unconfirmed игнорируются,
  битый/отсутствующий файл — прежний путь без падений, дубли не считаются
  дважды; CLI --ingest-browser-only идемпотентен, а вне --dry-run при
  confirmed-находках публикует полный вердикт-комментарий с секцией
  «Подтверждено браузером» (дедуп по каноническому тексту, без LLM);
- workflow test-user.yml: шаг задачи стоит до browser-probe, probe получает
  TEST_USER_TASK_OPTIONAL, после — ingest шаг, публикующий вердикт при
  dry_run != true (dry-run остаётся read-only); browser_steps default true
  (daily-dispatch передаёт browser_steps=true из core/daily.yml, opt-out —
  browser_steps: false).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import test_user as tu  # noqa: E402
import test_user_browser as tub  # noqa: E402
import test_user_scheme as tus  # noqa: E402
import test_user_task as tut  # noqa: E402

WF = ROOT / ".github" / "workflows" / "test-user.yml"
FAIN_URL = "https://free-autonomy-harness.github.io/fain/"
SUMMARY_START = "<!-- harness-summary v1 -->"
SUMMARY_END = "<!-- /harness-summary -->"


def _issue(title: str = "Проект X", body: str = "Сделать кнопку") -> dict:
    return {"title": title, "body": body}


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class TaskWriterTest(unittest.TestCase):
    """out/task.txt + out/issue.json из issue title+body; fail-soft."""

    def test_writes_task_txt_and_issue_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            ok = tut.write_issue_task(
                out, _issue("  Заголовок  ", f"{SUMMARY_START}\nrun state\n{SUMMARY_END}\nТело задачи\n")
            )
            self.assertTrue(ok)
            task_txt = (out / "task.txt").read_text(encoding="utf-8")
            self.assertEqual(task_txt, "# Заголовок\n\nТело задачи\n")
            issue_json = json.loads((out / "issue.json").read_text(encoding="utf-8"))
            self.assertEqual(issue_json, {"title": "Заголовок", "body": "Тело задачи"})

    def test_empty_issue_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            self.assertFalse(tut.write_issue_task(out, {"title": " ", "body": ""}))
            self.assertFalse((out / "task.txt").exists())
            self.assertFalse((out / "issue.json").exists())

    def test_body_only(self) -> None:
        self.assertEqual(tut.issue_task_text({"title": "", "body": "Только тело"}), "Только тело")

    def test_cli_fetches_issue_and_writes_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with mock.patch.object(
                tut, "fetch_issue", return_value=_issue("T", "B")
            ) as fetch, mock.patch.dict(os.environ, {"GH_TOKEN": "ghp_test_token_1234567890"}):
                rc = tut.main(["--repo", "o/core", "--issue", "13", "--out-dir", str(out)])
            self.assertEqual(rc, 0)
            fetch.assert_called_once_with("o/core", 13, "ghp_test_token_1234567890")
            self.assertEqual((out / "task.txt").read_text(encoding="utf-8"), "# T\n\nB\n")
            self.assertEqual(
                json.loads((out / "issue.json").read_text(encoding="utf-8")),
                {"title": "T", "body": "B"},
            )

    def test_cli_fetch_issue_uses_api_contract(self) -> None:
        captured: dict = {}

        class Req:
            def __init__(self, url, headers=None):
                self.full_url = url
                self.headers = headers or {}

        def opener(req, timeout=30):
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            return _FakeResponse(_issue("T", "B"))

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(tut.urllib.request, "Request", Req):
                data = tut.fetch_issue("o/core", 13, "tok", opener=opener)
            self.assertEqual(captured["url"], "https://api.github.com/repos/o/core/issues/13")
            self.assertEqual(data["title"], "T")
            with self.assertRaises(ValueError):
                tut.fetch_issue("o/core", 13, "")

    def test_cli_fail_soft_on_api_error(self) -> None:
        secret = "ghp_test_token_1234567890"
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            tut, "fetch_issue", side_effect=RuntimeError(f"http 500 auth {secret}")
        ), mock.patch.dict(os.environ, {"GH_TOKEN": secret}):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = tut.main(["--repo", "o/core", "--issue", "13", "--out-dir", str(Path(tmp) / "out")])
            self.assertEqual(rc, 0)
            self.assertFalse((Path(tmp) / "out" / "task.txt").exists())
            self.assertIn("fail-soft", stderr.getvalue())
            self.assertNotIn(secret, stderr.getvalue())

    def test_cli_fail_soft_without_token_or_with_bad_issue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            with mock.patch.dict(os.environ, {"GH_TOKEN": ""}, clear=False), contextlib.redirect_stderr(stderr):
                rc = tut.main(["--repo", "o/core", "--issue", "13", "--out-dir", str(Path(tmp) / "out")])
            self.assertEqual(rc, 0)
            self.assertFalse((Path(tmp) / "out" / "task.txt").exists())
            with mock.patch.dict(os.environ, {"GH_TOKEN": "tok"}), contextlib.redirect_stderr(stderr):
                rc = tut.main(["--repo", "o/core", "--issue", "not-a-number", "--out-dir", str(Path(tmp) / "out2")])
            self.assertEqual(rc, 0)
            self.assertFalse((Path(tmp) / "out2" / "task.txt").exists())
            rc = tut.main(["--repo", "", "--issue", "13", "--out-dir", str(Path(tmp) / "out3")])
            self.assertEqual(rc, 0)


# ---------------------------------------------------------------------------
# Схема: task_optional деградация (A+C без цели, B пропущен).
# ---------------------------------------------------------------------------


def _scheme_section(**overrides) -> dict:
    section = {
        "enabled": True,
        "parallel": True,
        "candidate_timeout_seconds": 30,
        "assembler_timeout_seconds": 30,
        "candidates": [
            {"name": "A", "strategy": "explore", "knows_task": False, "max_steps": 4,
             "model_route": "nemotron-super-vl-nvidia"},
            {"name": "B", "strategy": "goal", "knows_task": True, "max_steps": 4,
             "model_route": "nemotron-super-vl-nvidia"},
        ],
        "assembler": {"strategy": "verify", "knows_task": True, "max_steps": 4,
                      "model_route": "nemotron-super-vl-nvidia"},
        "confirmation": {"min_evidence_steps": 1},
    }
    section.update(overrides)
    return section


class _FakeDriver(tub.BrowserDriver):
    def __init__(self) -> None:
        self.state = {
            "url": FAIN_URL, "title": "Fain", "scroll_y": 0, "scroll_max_y": 900,
            "elements": [], "digest": "page",
        }

    def goto(self, url: str) -> dict:
        return dict(self.state)

    def click(self, selector: str) -> dict:
        return dict(self.state)

    def scroll(self, amount: int) -> dict:
        self.state["scroll_y"] = min(self.state["scroll_y"] + int(amount), 900)
        return dict(self.state)

    def back(self) -> dict:
        return dict(self.state)

    def screenshot_png(self) -> bytes:
        return b"\x89PNG-fake"

    def close(self) -> None:
        pass


class _ScriptedModel(tub.DecisionModel):
    def __init__(self, decisions: list, finalize_result: str = "") -> None:
        super().__init__()
        self.decisions = list(decisions)
        self.finalize_result = finalize_result
        self.finalize_prompts: list[str] = []

    def decide(self, observation, screenshot_png) -> str:
        item = self.decisions.pop(0)
        return item if isinstance(item, str) else json.dumps(item)

    def finalize(self, prompt: str) -> str:
        self.finalize_prompts.append(prompt)
        return self.finalize_result


class SchemeTaskOptionalTest(unittest.TestCase):
    def _run(self, *, task: str | None, task_optional: bool):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name)
        config = tus.parse_section(_scheme_section())
        seen_roles: list[str] = []
        finals: list[str] = []
        lock = threading.Lock()
        scripts = {
            "A": [{"action": "scroll", "target": "10", "reason": "a"}, {"action": "stop", "reason": "A done"}],
            "B": [{"action": "scroll", "target": "10", "reason": "b"}, {"action": "stop", "reason": "B done"}],
            "C": [{"action": "scroll", "target": "10", "reason": "c"}, {"action": "stop", "reason": "C done"}],
        }

        def model_factory(spec: tus.ModelSpec) -> _ScriptedModel:
            with lock:
                seen_roles.append(spec.role)
            model = _ScriptedModel(
                scripts[spec.role],
                json.dumps({"confirmed": ["находка C"], "unconfirmed": ["слух"], "rationale": "ok"})
                if spec.role == "C" else "",
            )
            finals.append(spec.role)
            return model

        report = tus.run_scheme(
            live_url=FAIN_URL,
            allowed_prefixes=[FAIN_URL],
            task_text=task,
            config=config,
            out_dir=out_dir,
            driver_factory=lambda: _FakeDriver(),
            model_factory=model_factory,
            task_optional=task_optional,
        )
        return out_dir, report, seen_roles

    def test_empty_task_optional_runs_a_and_c_without_goal(self) -> None:
        out_dir, report, roles = self._run(task="", task_optional=True)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["stopped_reason"], "completed")
        self.assertEqual(sorted(roles), ["A", "C"])
        self.assertEqual(report["skipped_candidates"][0]["name"], "B")
        self.assertTrue(report["candidates"]["B"]["skipped"])
        self.assertEqual(report["task_chars"], 0)
        self.assertEqual(report["confirmed"], ["находка C"])
        self.assertEqual(report["unconfirmed"], ["слух"])
        # B-сводка в контексте C помечена как отсутствующая.
        self.assertEqual(
            json.loads((out_dir / tus.FINDINGS_NAME).read_text(encoding="utf-8"))["confirmed"],
            ["находка C"],
        )

    def test_empty_task_default_remains_fail_closed(self) -> None:
        _out, report, roles = self._run(task="", task_optional=False)
        self.assertFalse(report["ok"])
        self.assertEqual(report["error"]["source"], "config")
        self.assertEqual(roles, [])

    def test_with_task_optional_does_not_skip_b(self) -> None:
        _out, report, roles = self._run(task="Цель", task_optional=True)
        self.assertTrue(report["ok"], report)
        self.assertEqual(sorted(roles), ["A", "B", "C"])
        self.assertEqual(report["skipped_candidates"], [])

    def test_cli_degradation_from_env_without_task_file(self) -> None:
        """CLI при TEST_USER_TASK_OPTIONAL=1 и пустом out/ идёт A+C без цели."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            cfg = Path(tmp) / "fah.config.yml"
            cfg.write_text(
                yaml.safe_dump({"test_user": {"harness2": _scheme_section()}}, allow_unicode=True),
                encoding="utf-8",
            )
            scripts = {
                "explore": [{"action": "scroll", "target": "10", "reason": "a"},
                            {"action": "stop", "reason": "A done"}],
                "verify": [{"action": "scroll", "target": "10", "reason": "c"},
                           {"action": "stop", "reason": "C done"}],
            }
            strategies: list[str] = []

            def fake_model(api_key, *, model, timeout, stream, allowed_prefixes,
                           prompt_strategy="default", task_text=None, context=""):
                strategies.append(prompt_strategy)
                return _ScriptedModel(
                    [dict(x) for x in scripts[prompt_strategy]],
                    json.dumps({"confirmed": ["c1"], "unconfirmed": [], "rationale": "r"})
                    if prompt_strategy == "verify" else "",
                )

            env = {
                "TEST_USER_SCHEME_CONFIG": str(cfg),
                "TEST_USER_SCHEME": "1",
                "TEST_USER_TASK_OPTIONAL": "1",
                "NVIDIA_API_KEY": "nvapi-test-abcdef123456",
            }
            stdout = io.StringIO()
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(tub, "PlaywrightDriver", side_effect=lambda: _FakeDriver()),
                mock.patch.object(tub, "NvidiaDecisionModel", side_effect=fake_model),
                contextlib.redirect_stdout(stdout),
            ):
                os.environ.pop("TEST_USER_TASK", None)
                rc = tub.main(["--live-url", FAIN_URL, "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0, stdout.getvalue())
            summary = json.loads(stdout.getvalue().strip().splitlines()[-1])
            self.assertEqual(summary["scheme"], "harness2")
            self.assertEqual(summary["confirmed"], 1)
            self.assertEqual([c["name"] for c in summary["skipped_candidates"]], ["B"])
            self.assertEqual(sorted(strategies), ["explore", "verify"])


# ---------------------------------------------------------------------------
# Ingest confirmed browser-findings в test_user.py.
# ---------------------------------------------------------------------------


def _browser_payload(confirmed: list, unconfirmed: list | None = None) -> dict:
    return {
        "version": 1,
        "source": "test_user_scheme",
        "ok": True,
        "error": None,
        "findings": [
            {"id": f"browser-confirmed-{i}", "kind": "broken", "text": t,
             "status": "confirmed", "reason": "browser_verified", "witness": "",
             "badge": "[confirmed]"}
            for i, t in enumerate(confirmed, start=1)
        ],
        "confirmed": list(confirmed),
        "unconfirmed": list(unconfirmed or []),
        "counts": {"mismatches": len(confirmed), "unverified": len(unconfirmed or [])},
    }


class BrowserFindingsIngestTest(unittest.TestCase):
    def test_absent_file_returns_empty_without_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                findings, meta = tu.load_browser_findings(Path(tmp))
            self.assertEqual(findings, [])
            self.assertEqual(meta, {})
            self.assertEqual(stderr.getvalue(), "")

    def test_confirmed_merged_unconfirmed_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "test-user-browser-findings.json").write_text(
                json.dumps(_browser_payload(["кнопка сломана", "текст не читается"], ["слух"])),
                encoding="utf-8",
            )
            findings, meta = tu.ingest_browser_findings(out, [])
            self.assertEqual([f.text for f in findings], ["кнопка сломана", "текст не читается"])
            self.assertEqual([f.kind for f in findings], ["browser", "browser"])
            self.assertEqual([f.status for f in findings], ["confirmed", "confirmed"])
            self.assertEqual([f.id for f in findings], ["browser-1", "browser-2"])
            self.assertEqual([f.badge for f in findings], ["[confirmed]", "[confirmed]"])
            self.assertEqual(meta["confirmed"], 2)
            self.assertEqual(meta["unconfirmed"], 1)
            self.assertEqual(meta["ingested"], 2)
            # unconfirmed не попадает в findings.
            self.assertNotIn("слух", [f.text for f in findings])

    def test_unconfirmed_only_yields_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            payload = _browser_payload([], ["не подтверждено"])
            (out / "test-user-browser-findings.json").write_text(json.dumps(payload), encoding="utf-8")
            findings, meta = tu.ingest_browser_findings(out, [])
            self.assertEqual(findings, [])
            self.assertEqual(meta["confirmed"], 0)
            self.assertEqual(meta["unconfirmed"], 1)

    def test_malformed_json_ignored_safely(self) -> None:
        for raw in ("{not json", "[]", '"str"', "null", '{"confirmed": "x"}', '{"confirmed": [1, null, ""]}'):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                (out / "test-user-browser-findings.json").write_text(raw, encoding="utf-8")
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    findings, meta = tu.load_browser_findings(out)
                self.assertEqual(findings, [])
                if raw == '{"confirmed": "x"}':
                    self.assertEqual(meta.get("confirmed"), 0)

    def test_dedup_against_existing_and_within_browser(self) -> None:
        existing = [tu.Finding("broken-1", "broken", "Кнопка сломана", "confirmed", badge="[confirmed]")]
        browser = [tu.coerce_browser_finding("кнопка СЛОМАНА!"), tu.coerce_browser_finding("новая беда")]
        merged = tu.merge_browser_findings(existing, browser)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[1].text, "новая беда")
        self.assertEqual(merged[1].id, "browser-1")
        # Повторный ingest того же файла не двоит записи.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "test-user-browser-findings.json").write_text(
                json.dumps(_browser_payload(["дубль"])), encoding="utf-8"
            )
            first, _ = tu.ingest_browser_findings(out, existing)
            second, _ = tu.ingest_browser_findings(out, first)
            self.assertEqual([f.text for f in first], [f.text for f in second])
            self.assertEqual(len(second), 2)

    def test_counts_include_confirmed_browser_findings(self) -> None:
        findings = [tu.Finding("broken-1", "broken", "a", "confirmed", badge="[confirmed]")]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "test-user-browser-findings.json").write_text(
                json.dumps(_browser_payload(["b"])), encoding="utf-8"
            )
            merged, _ = tu.ingest_browser_findings(out, findings)
        self.assertEqual(tu.finding_counts(merged)["mismatches"], 2)

    def test_render_comment_prints_browser_section(self) -> None:
        verdict = tu.parse_verdict(json.dumps({"verdict": "continue", "broken": [], "tasks": []}))
        findings = [tu.coerce_browser_finding("b1")]
        text = tu.render_comment(verdict, live_url="https://x.test/", shots=[], findings=findings)
        self.assertIn("### Подтверждено браузером", text)
        self.assertIn("- b1 [confirmed]", text)

    def test_absent_file_keeps_pipeline_unchanged(self) -> None:
        """Полный main(): без browser-файла поведение и артефакты прежние."""
        rc, summary, artifacts = _run_main_with_browser_file(None)
        self.assertEqual(rc, 0)
        self.assertNotIn("browser_findings", summary)
        self.assertNotIn("browser_findings", artifacts["test-user-findings.json"])
        self.assertEqual([f["kind"] for f in summary["findings"]], ["broken"])
        self.assertEqual(summary["counts"]["mismatches"], 1)

    def test_main_merges_confirmed_browser_findings(self) -> None:
        rc, summary, artifacts = _run_main_with_browser_file(
            _browser_payload(["browser-подтверждено"], ["browser-слух"])
        )
        self.assertEqual(rc, 0)
        kinds = [(f["kind"], f["status"]) for f in summary["findings"]]
        self.assertEqual(kinds, [("broken", "confirmed"), ("browser", "confirmed")])
        self.assertEqual(summary["counts"]["mismatches"], 2)
        self.assertEqual(artifacts["test-user-findings.json"]["counts"], summary["counts"])
        self.assertEqual(summary["browser_findings"]["confirmed"], 1)
        self.assertNotIn("browser-слух", json.dumps(artifacts["test-user-findings.json"], ensure_ascii=False))

    def test_main_ignores_malformed_browser_file(self) -> None:
        rc, summary, _artifacts = _run_main_with_browser_file("{broken")
        self.assertEqual(rc, 0)
        self.assertEqual([f["kind"] for f in summary["findings"]], ["broken"])
        self.assertEqual(summary["counts"]["mismatches"], 1)

    def test_ingest_browser_only_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "verdict.json").write_text(json.dumps({"verdict": "continue"}), encoding="utf-8")
            (out / "test-user-browser-findings.json").write_text(
                json.dumps(_browser_payload(["b1", "b2"])), encoding="utf-8"
            )
            # dry_run=True: ingest остаётся чисто артефактным, GitHub не нужен.
            args = mock.Mock(
                issue_repo="o/core", out_dir=out, dry_run=True,
                live_url="https://x.test/", issue=13,
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc1 = tu.ingest_browser_only(args)
            first = (out / "test-user-findings.json").read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = tu.ingest_browser_only(args)
            second = (out / "test-user-findings.json").read_bytes()
            self.assertEqual((rc1, rc2), (0, 0))
            self.assertEqual(first, second)
            payload = json.loads(first.decode("utf-8"))
            self.assertTrue(payload["dry_run"])
            self.assertEqual([f["id"] for f in payload["findings"]], ["browser-1", "browser-2"])
            self.assertEqual(payload["counts"]["mismatches"], 2)
            verdict = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(verdict["counts"]["mismatches"], 2)

    def test_ingest_browser_only_writes_verdict_when_absent(self) -> None:
        # Регрессия meta-review reject work#174: ingest перезаписывает оба
        # артефакта ВСЕГДА — даже если verdict.json до шага не существовал
        # (раньше условие записи после mkdir было всегда ложным).
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "test-user-browser-findings.json").write_text(
                json.dumps(_browser_payload(["b1"])), encoding="utf-8"
            )
            self.assertFalse((out / "verdict.json").exists())
            args = mock.Mock(
                issue_repo="o/core", out_dir=out, dry_run=True,
                live_url="https://x.test/", issue=13,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                rc = tu.ingest_browser_only(args)
            self.assertEqual(rc, 0)
            self.assertTrue((out / "verdict.json").is_file())
            verdict = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(verdict["counts"]["mismatches"], 1)
            self.assertEqual(
                [f["id"] for f in verdict["findings"]], ["browser-1"]
            )


class _FakeGHForMain:
    def get_issue(self, repo: str, number: int) -> dict:
        return {"title": "t", "body": "b"}

    def get_comments(self, repo: str, number: int) -> list:
        return []

    def get_issues(self, repo: str, *, state: str = "all") -> list:
        return []

    def get_file(self, repo: str, path: str, ref: str = "main"):
        return None

    def comment(self, repo: str, number: int, body: str) -> dict:
        return {}


class _FakePublishGH:
    """Fake GitHub для ingest+publish: хранит комментарии, считает POST."""

    def __init__(self, comments: list[dict] | None = None) -> None:
        self.comments = list(comments or [])
        self.posted: list[str] = []

    def get_comments(self, repo: str, number: int) -> list:
        return list(self.comments)

    def comment(self, repo: str, number: int, body: str) -> dict:
        self.posted.append(body)
        self.comments.append({"body": body})
        return {"id": len(self.comments)}


class BrowserVerdictPublishTest(unittest.TestCase):
    """Сквозной gap: confirmed browser findings → опубликованный вердикт."""

    VERDICT = {
        "verdict": "continue",
        "aligned_with_issue": False,
        "good": ["главная открывается"],
        "broken": ["старая поломка"],
        "missing": [],
        "tasks": [],
    }

    def _out(self, tmp: str) -> Path:
        out = Path(tmp)
        (out / "verdict.json").write_text(json.dumps(self.VERDICT), encoding="utf-8")
        (out / "test-user-findings.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "repo": "o/core",
                    "dry_run": False,
                    "reconciled": True,
                    "error": "",
                    "findings": [
                        {
                            "id": "broken-1", "kind": "broken", "text": "старая поломка",
                            "status": "confirmed", "reason": "", "witness": "",
                            "badge": "[confirmed]",
                        }
                    ],
                    "counts": {"mismatches": 1},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (out / "test-user-dedup.json").write_text(
            json.dumps(
                {
                    "version": 2,
                    "repo": "o/core",
                    "dry_run": False,
                    "reconciled": True,
                    "duplicates": [
                        {
                            "key": "k", "reason": "open_key", "match": "key",
                            "duplicate_of": "o/core#7", "state": "open",
                            "completed": False, "url": "https://x/7",
                        }
                    ],
                    "retries": [{"issue": 77, "reason": "harness:retry"}],
                    "recreate_guard": {"blocked": 0, "escalated": 0},
                    "verified_resolved": 0,
                }
            ),
            encoding="utf-8",
        )
        return out

    def _write_browser(self, out: Path, payload: object) -> None:
        text = payload if isinstance(payload, str) else json.dumps(payload)
        (out / "test-user-browser-findings.json").write_text(text, encoding="utf-8")

    def _run(self, out: Path, *extra: str, gh: object | None = None,
             token: str = "tok-test") -> tuple[int, dict, object]:
        gh = gh if gh is not None else _FakePublishGH()
        stdout, stderr = io.StringIO(), io.StringIO()
        env = {"GH_TOKEN": token} if token else {"GH_TOKEN": ""}
        with (
            mock.patch.object(tu, "GitHub", lambda _tok: gh),
            mock.patch.dict(os.environ, env, clear=False),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            rc = tu.main([
                "--live-url", "https://x.test/", "--issue-repo", "o/core",
                "--issue", "13", "--out-dir", str(out),
                "--ingest-browser-only", *extra,
            ])
        summary = json.loads(stdout.getvalue().strip().splitlines()[-1])
        return rc, summary, gh

    def test_confirmed_merged_and_comment_published_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            self._write_browser(
                out, _browser_payload(["кнопка не работает", "текст не читается"], ["слух"])
            )
            rc, summary, gh = self._run(out)
            self.assertEqual(rc, 0, summary)
            self.assertEqual(summary["published"], "published")
            self.assertEqual(summary["browser_findings"]["confirmed"], 2)
            self.assertEqual(summary["browser_findings"]["ingested"], 2)
            self.assertEqual(summary["counts"]["mismatches"], 3)
            # Артефакты содержат merged findings (kind=browser, confirmed).
            payload = json.loads((out / "test-user-findings.json").read_text(encoding="utf-8"))
            self.assertFalse(payload["dry_run"])
            kinds = [(f["kind"], f["status"]) for f in payload["findings"]]
            self.assertEqual(kinds, [("broken", "confirmed"), ("browser", "confirmed"),
                                     ("browser", "confirmed")])
            self.assertEqual(payload["counts"]["mismatches"], 3)
            verdict = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(verdict["counts"]["mismatches"], 3)
            # Опубликован полный вердикт с секцией «Подтверждено браузером».
            self.assertEqual(len(gh.posted), 1)
            body = gh.posted[0]
            self.assertIn("### Подтверждено браузером", body)
            self.assertIn("кнопка не работает [confirmed]", body)
            self.assertIn("текст не читается [confirmed]", body)
            self.assertIn("### Сломано/раздражает", body)
            self.assertIn("- старая поломка [confirmed]", body)
            # Контекст dedup-артефакта сохранён при перерендере.
            self.assertIn("- Retry: o/core#77 (harness:retry)", body)
            self.assertIn("- Подавлено дублей: 0", body)
            # Unconfirmed никогда не публикуется.
            self.assertNotIn("слух", body)
            self.assertNotIn("слух", json.dumps(payload, ensure_ascii=False))

    def test_publish_does_not_call_llm(self) -> None:
        """Публикация вердикта из ingest — без LLM-вызова (ни vision, ни chain)."""
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            self._write_browser(out, _browser_payload(["b1"]))
            with (
                mock.patch.object(
                    tu, "review_with_fallback",
                    side_effect=AssertionError("LLM must not be called"),
                ),
                mock.patch.object(
                    tu, "nvidia_vision_call",
                    side_effect=AssertionError("LLM must not be called"),
                ),
            ):
                rc, summary, gh = self._run(out)
            self.assertEqual(rc, 0)
            self.assertEqual(summary["published"], "published")
            self.assertEqual(len(gh.posted), 1)

    def test_second_run_same_result_does_not_post_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            self._write_browser(out, _browser_payload(["b1"]))
            rc1, first, gh = self._run(out)
            self.assertEqual((rc1, first["published"]), (0, "published"))
            self.assertEqual(len(gh.posted), 1)
            rc2, second, _ = self._run(out, gh=gh)
            self.assertEqual((rc2, second["published"]), (0, "duplicate"))
            self.assertEqual(len(gh.posted), 1)
            self.assertEqual(gh.comments, [{"body": gh.posted[0]}])

    def test_existing_canonical_comment_skips_post(self) -> None:
        """Дедуп по каноническому тексту: заранее существующий комментарий."""
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            self._write_browser(out, _browser_payload(["b1"]))
            rc, summary, gh = self._run(out)
            self.assertEqual(rc, 0)
            self.assertEqual(summary["published"], "published")
            canonical = gh.posted[0]
            rc2, second, gh2 = self._run(
                out, gh=_FakePublishGH([{"body": canonical}])
            )
            self.assertEqual((rc2, second["published"]), (0, "duplicate"))
            self.assertEqual(gh2.posted, [])

    def test_dry_run_no_github_writes_or_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            self._write_browser(out, _browser_payload(["b1"]))
            gh = mock.Mock()
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(tu, "GitHub", side_effect=AssertionError("no GitHub in dry-run")),
                mock.patch.dict(os.environ, {"GH_TOKEN": "tok-test"}, clear=False),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                rc = tu.main([
                    "--live-url", "https://x.test/", "--issue-repo", "o/core",
                    "--issue", "13", "--out-dir", str(out),
                    "--ingest-browser-only", "--dry-run",
                ])
            self.assertEqual(rc, 0)
            summary = json.loads(stdout.getvalue().strip().splitlines()[-1])
            self.assertEqual(summary["published"], "skipped")
            payload = json.loads((out / "test-user-findings.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["counts"]["mismatches"], 2)
            gh.comment.assert_not_called()

    def test_malformed_browser_file_ignored_no_comment(self) -> None:
        for raw in ("{broken", "[]", '"str"', "null"):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as tmp:
                out = self._out(tmp)
                self._write_browser(out, raw)
                rc, summary, gh = self._run(out)
                self.assertEqual(rc, 0)
                self.assertEqual(summary["published"], "skipped")
                self.assertEqual(gh.posted, [])
                payload = json.loads((out / "test-user-findings.json").read_text(encoding="utf-8"))
                self.assertEqual([f["kind"] for f in payload["findings"]], ["broken"])

    def test_malformed_dedup_file_renders_without_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            (out / "test-user-dedup.json").write_text("{broken", encoding="utf-8")
            self._write_browser(out, _browser_payload(["b1"]))
            rc, summary, gh = self._run(out)
            self.assertEqual(rc, 0)
            self.assertEqual(summary["published"], "published")
            self.assertEqual(len(gh.posted), 1)
            self.assertNotIn("- Retry:", gh.posted[0])

    def test_absent_file_and_unconfirmed_only_do_not_touch_comment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            rc, summary, gh = self._run(out)
            self.assertEqual((rc, summary["published"], gh.posted), (0, "skipped", []))
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            self._write_browser(out, _browser_payload([], ["слух"]))
            rc, summary, gh = self._run(out)
            self.assertEqual((rc, summary["published"], gh.posted), (0, "skipped", []))

    def test_missing_verdict_file_skips_publish_gracefully(self) -> None:
        """Нет verdict.json — полный вердикт не рендерится, публикация пропущена."""
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            (out / "verdict.json").unlink()
            self._write_browser(out, _browser_payload(["b1"]))
            rc, summary, gh = self._run(out)
            self.assertEqual(rc, 0)
            self.assertEqual(summary["published"], "skipped")
            self.assertEqual(gh.posted, [])
            # Артефакты merged-находок всё равно записаны (старая broken +
            # новая browser = 2 confirmed расхождения).
            payload = json.loads((out / "test-user-findings.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["counts"]["mismatches"], 2)
            self.assertEqual(
                [f["kind"] for f in payload["findings"]], ["broken", "browser"]
            )

    def test_publish_without_token_or_with_api_error_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            self._write_browser(out, _browser_payload(["b1"]))
            rc, summary, gh = self._run(out, token="")
            self.assertEqual(rc, 1)
            self.assertEqual(summary["published"], "error")
            self.assertEqual(gh.posted, [])
            # Артефакты всё равно записаны (merge не потерян).
            payload = json.loads((out / "test-user-findings.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["counts"]["mismatches"], 2)

        secret = "ghp_publish_secret_token_1234567890"
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            self._write_browser(out, _browser_payload(["b1"]))
            gh = mock.Mock()
            gh.get_comments.return_value = []
            gh.comment.side_effect = RuntimeError(f"boom {secret}")
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(tu, "GitHub", lambda _tok: gh),
                mock.patch.dict(os.environ, {"GH_TOKEN": "tok-test", "TEST_SECRET_TOKEN": secret}, clear=False),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                rc = tu.main([
                    "--live-url", "https://x.test/", "--issue-repo", "o/core",
                    "--issue", "13", "--out-dir", str(out),
                    "--ingest-browser-only",
                ])
            self.assertEqual(rc, 1)
            self.assertNotIn(secret, stderr.getvalue())
            self.assertIn("***", stderr.getvalue())
            gh.comment.assert_called_once()
            # Артефакты записаны до публикации (merge не потерян).
            payload = json.loads((out / "test-user-findings.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["counts"]["mismatches"], 2)

    def test_partial_run_keeps_previous_verdict_fields(self) -> None:
        """verdict.json не меняется, кроме findings/counts/browser_findings."""
        with tempfile.TemporaryDirectory() as tmp:
            out = self._out(tmp)
            self._write_browser(out, _browser_payload(["b1"]))
            self._run(out)
            verdict = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(verdict["verdict"], "continue")
            self.assertIs(verdict["aligned_with_issue"], False)
            self.assertEqual(verdict["good"], ["главная открывается"])
            self.assertEqual(verdict["broken"], ["старая поломка"])


def _run_main_with_browser_file(browser_payload) -> tuple[int, dict, dict]:
    raw = json.dumps({"verdict": "continue", "broken": ["a"], "missing": [], "tasks": []})
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        out = Path(tmp)
        if browser_payload is not None:
            text = browser_payload if isinstance(browser_payload, str) else json.dumps(browser_payload)
            (out / "test-user-browser-findings.json").write_text(text, encoding="utf-8")
        stack.enter_context(mock.patch.object(tu, "GitHub", lambda token: _FakeGHForMain()))
        stack.enter_context(mock.patch.object(tu, "collect_screenshots", return_value=[]))
        stack.enter_context(mock.patch.object(tu, "fetch_url", return_value=(200, b"<html></html>")))
        stack.enter_context(mock.patch.object(tu, "review_with_fallback", return_value=(raw, "model", [])))
        stack.enter_context(mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k", "GH_TOKEN": "t"}))
        stdout, stderr = io.StringIO(), io.StringIO()
        stack.enter_context(contextlib.redirect_stdout(stdout))
        stack.enter_context(contextlib.redirect_stderr(stderr))
        rc = tu.main([
            "--live-url", "https://x.test/", "--issue-repo", "o/core",
            "--issue", "13", "--out-dir", str(out), "--dry-run",
        ])
        summary = json.loads(stdout.getvalue())
        artifacts = {
            "test-user-findings.json": json.loads(
                (out / "test-user-findings.json").read_text(encoding="utf-8")
            ),
        }
    return rc, summary, artifacts


# ---------------------------------------------------------------------------
# Workflow: task-шаг, env, ingest-шаг, daily-совместимость.
# ---------------------------------------------------------------------------


class WorkflowWiringTest(unittest.TestCase):
    def setUp(self) -> None:
        self.text = WF.read_text(encoding="utf-8")
        self.doc = yaml.safe_load(self.text)
        self.steps = self.doc["jobs"]["review"]["steps"]
        self.names = [s.get("name") for s in self.steps]

    def _step(self, name: str) -> dict:
        return next(s for s in self.steps if s.get("name") == name)

    def test_task_step_before_probe_and_after_tokens(self) -> None:
        task_idx = self.names.index("Browser scheme task (issue title+body)")
        probe_idx = self.names.index("Browser-driven multi-step probe")
        review_idx = self.names.index("Test user review")
        self.assertLess(review_idx, task_idx)
        self.assertLess(task_idx, probe_idx)
        token_idx = next(
            i for i, s in enumerate(self.steps)
            if str(s.get("uses", "")).startswith("actions/create-github-app-token")
        )
        self.assertLess(token_idx, task_idx)

    def test_task_step_uses_existing_issue_env_fail_soft(self) -> None:
        step = self._step("Browser scheme task (issue title+body)")
        self.assertEqual(step["if"], "github.event.inputs.browser_steps != 'false'")
        env = step["env"]
        self.assertEqual(env["GH_TOKEN"], "${{ steps.issue-token.outputs.token }}")
        self.assertIn("github.event.inputs.issue_repo", env["ISSUE_REPO_IN"])
        self.assertEqual(env["ISSUE_NUMBER"], "${{ github.event.inputs.issue }}")
        self.assertIn("scripts/test_user_task.py", step["run"])
        self.assertIn('--out-dir out', step["run"])
        self.assertNotIn("continue-on-error", step)
        # Никаких захардкоженных имён репозиториев в шагах.
        self.assertNotIn("free-autonomy-harness/", json.dumps(step))

    def test_probe_step_gets_task_optional_and_scheme_vars(self) -> None:
        step = self._step("Browser-driven multi-step probe")
        self.assertEqual(step["if"], "github.event.inputs.browser_steps != 'false'")
        env = step["env"]
        self.assertEqual(env["TEST_USER_SCHEME"], "${{ vars.TEST_USER_SCHEME }}")
        self.assertEqual(env["TEST_USER_TASK_OPTIONAL"], "1")
        self.assertEqual(env["NVIDIA_API_KEY"], "${{ secrets[steps.nvidia-key.outputs.name] }}")

    def test_ingest_step_after_probe_publishes_unless_dry_run(self) -> None:
        probe_idx = self.names.index("Browser-driven multi-step probe")
        ingest_idx = self.names.index("Ingest confirmed browser findings")
        upload_idx = next(
            i for i, s in enumerate(self.steps)
            if "upload-artifact" in str(s.get("uses", ""))
        )
        self.assertLess(probe_idx, ingest_idx)
        self.assertLess(ingest_idx, upload_idx)
        step = self._step("Ingest confirmed browser findings")
        self.assertEqual(
            step["if"], "always() && github.event.inputs.browser_steps != 'false'"
        )
        self.assertEqual(
            step["env"]["DRY_RUN"], "${{ github.event.inputs.dry_run }}"
        )
        self.assertEqual(
            step["env"]["GH_TOKEN"], "${{ steps.issue-token.outputs.token }}"
        )
        self.assertIn("scripts/test_user.py", step["run"])
        self.assertIn("--ingest-browser-only", step["run"])
        # Публикация вердикта с browser-findings: без безусловного --dry-run,
        # только при входе dry_run=true.
        self.assertIn('if [ "$DRY_RUN" = "true" ]; then', step["run"])
        self.assertIn("ARGS+=(--dry-run)", step["run"])
        self.assertNotIn("continue-on-error", step)
        # Никаких захардкоженных имён репозиториев в шаге.
        self.assertNotIn("free-autonomy-harness/", json.dumps(step))

    def test_workflow_dry_run_never_publishes(self) -> None:
        """Сквозной контракт workflow: ingest публикует только вне dry-run."""
        doc = yaml.safe_load(WF.read_text(encoding="utf-8"))
        review = next(
            s for s in doc["jobs"]["review"]["steps"]
            if s.get("name") == "Test user review"
        )
        ingest = next(
            s for s in doc["jobs"]["review"]["steps"]
            if s.get("name") == "Ingest confirmed browser findings"
        )
        # Оба шага получают один и тот же вход dry_run.
        self.assertEqual(
            review["env"]["DRY_RUN"], "${{ github.event.inputs.dry_run }}"
        )
        self.assertEqual(
            ingest["env"]["DRY_RUN"], "${{ github.event.inputs.dry_run }}"
        )

    def test_daily_browser_steps_flag_accepted(self) -> None:
        # core/daily.yml диспатчит test-user.yml с browser_steps: "true" —
        # input объявлен, boolean, default true (владелец 2026-12-23:
        # browser probe по умолчанию, opt-out browser_steps: false).
        triggers = self.doc[True] if True in self.doc else self.doc["on"]
        bs = triggers["workflow_dispatch"]["inputs"]["browser_steps"]
        self.assertEqual(bs["type"], "boolean")
        self.assertIs(bs["default"], True)
        # task/probe — под прежним default-on условием; ingest добавляет
        # always(), чтобы забрать findings A/B/C после падения probe.
        for name in (
            "Browser scheme task (issue title+body)",
            "Browser-driven multi-step probe",
        ):
            self.assertEqual(
                self._step(name)["if"], "github.event.inputs.browser_steps != 'false'"
            )
        self.assertEqual(
            self._step("Ingest confirmed browser findings")["if"],
            "always() && github.event.inputs.browser_steps != 'false'",
        )


if __name__ == "__main__":
    unittest.main()
