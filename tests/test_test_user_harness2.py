"""Test-user Harness² phase 1 (scripts/test_user_harness2.py): конфиг, A|B, отчёт.

Без сети/реальных моделей: фейковые драйвер и модель на моках.
Покрытие:
- disabled-by-default: реальный fah.config.yml (enabled=false) → noop-отчёт
  disabled, exit 0; отсутствие секции → тоже disabled/exit 0;
- config-парсинг: валидная секция; недостающие/лишние/битые ключи → понятная
  ошибка fail-closed; реальная секция test_user.harness2_abc в fah.config.yml
  парсится и соседняя test_user.harness2 не сломана;
- параллельный запуск A|B на мок-драйвере (детерминированный, barrier
  доказывает параллельность), A не получает задание, B получает;
- схема отчёта: обязательные поля (candidates.A/B: task, trace_path,
  findings[], metrics; config_snapshot; generated_at), findings не пусты при
  находках/ошибках, markdown-дайджест рядом;
- bounded task-file: oversize → чистая ошибка (exit 2, без traceback),
  at-limit → идентично, симлинк → ошибка; секреты не попадают в артефакты.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import test_user_browser as tub  # noqa: E402
import test_user_harness2 as tuh  # noqa: E402

BASE_URL = "https://free-autonomy-harness.github.io/fain/"
INDEX_URL = BASE_URL + "index.html"
SETTINGS_URL = BASE_URL + "settings.html"
SECRET = "nvapi-abcdef1234567890"
TASK = "ЦЕЛЬ-ЗАДАНИЯ: найти настройки и проверить сохранение"


def valid_section(**overrides) -> dict:
    section = {
        "enabled": True,
        "parallel": True,
        "session_timeout_seconds": 30,
        "base_url": BASE_URL,
        "candidates": [
            {
                "name": "A",
                "strategy": "explore",
                "knows_task": False,
                "max_steps": 4,
                "model_route": "nemotron-super-vl-nvidia",
            },
            {
                "name": "B",
                "strategy": "goal",
                "knows_task": True,
                "max_steps": 4,
                "model_route": "nemotron-super-vl-nvidia",
            },
        ],
    }
    section.update(overrides)
    return section


def write_config(path: Path, section) -> Path:
    if section is None:
        path.write_text("owner: x\n", encoding="utf-8")
    else:
        path.write_text(
            yaml.safe_dump({"test_user": {"harness2_abc": section}}, allow_unicode=True),
            encoding="utf-8",
        )
    return path


class FakeDriver(tub.BrowserDriver):
    """Скриптованный потокобезопасный драйвер без Chrome."""

    def __init__(self, log: list | None = None) -> None:
        self.log = log if log is not None else []
        self.lock = threading.Lock()
        self.state = {
            "url": BASE_URL,
            "title": "Fain",
            "scroll_y": 0,
            "scroll_max_y": 900,
            "elements": [
                {"tag": "a", "text": "Settings", "href": "settings.html"},
            ],
            "digest": "AI news feed",
        }

    def _snap(self) -> dict:
        with self.lock:
            return {**self.state, "elements": [dict(e) for e in self.state["elements"]]}

    def goto(self, url: str) -> dict:
        with self.lock:
            self.log.append(("goto", url))
            if url == SETTINGS_URL:
                self.state = {**self.state, "url": SETTINGS_URL, "title": "Settings"}
            else:
                self.state = {**self.state, "url": url}
        return self._snap()

    def click(self, selector: str) -> dict:
        with self.lock:
            self.log.append(("click", selector))
            if "Settings" in selector:
                self.state = {**self.state, "url": SETTINGS_URL, "title": "Settings"}
        return self._snap()

    def scroll(self, amount: int) -> dict:
        with self.lock:
            self.log.append(("scroll", amount))
            self.state = {
                **self.state,
                "scroll_y": self.state["scroll_y"] + amount,
            }
        return self._snap()

    def back(self) -> dict:
        with self.lock:
            self.log.append(("back", None))
            self.state = {**self.state, "url": BASE_URL, "title": "Fain"}
        return self._snap()

    def screenshot_png(self) -> bytes:
        return b"\x89PNG\r\n\x1a\nfake"

    def close(self) -> None:
        with self.lock:
            self.log.append(("close", None))


class ScriptedModel(tub.DecisionModel):
    def __init__(self, decisions: list[dict], *, poll_events: bool = False) -> None:
        super().__init__()
        self._decisions = list(decisions)
        self._poll = poll_events

    def decide(self, observation: dict, screenshot_png: bytes | None) -> str:
        if self._decisions:
            return json.dumps(self._decisions.pop(0), ensure_ascii=False)
        return json.dumps({"action": "stop", "reason": "done"}, ensure_ascii=False)


class DisabledByDefaultTest(unittest.TestCase):
    def test_repo_config_disabled_noop_exit_zero(self) -> None:
        # Владелец 31.12: shipped-конфиг harness2_abc теперь enabled=true
        # (daily-обязанность, план раздел 2). Disabled-путь остаётся: явный
        # конфиг с enabled=false даёт noop-отчёт disabled и exit 0.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = write_config(
                Path(tmp) / "fah.config.yml", valid_section(enabled=False)
            )
            out_dir = Path(tmp) / "out"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = tuh.main(["--out-dir", str(out_dir), "--config", str(cfg)])
            self.assertEqual(rc, 0, stdout.getvalue())
            summary = json.loads(stdout.getvalue().strip())
            self.assertEqual(summary["status"], "disabled")
            self.assertTrue(summary["disabled"])
            report = json.loads(
                (out_dir / tuh.REPORT_NAME).read_text(encoding="utf-8")
            )
            self.assertFalse(report["enabled"])
            self.assertTrue(report["disabled"])
            self.assertEqual(report["status"], "disabled")
            self.assertTrue(report["ok"])
            self.assertEqual(report["candidates"], {})
            self.assertIn("generated_at", report)
            self.assertIsNotNone(report["config_snapshot"])
            self.assertFalse(report["config_snapshot"]["enabled"])
            self.assertTrue((out_dir / tuh.DIGEST_NAME).is_file())

    def test_missing_section_is_disabled_noop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = write_config(Path(tmp) / "fah.config.yml", None)
            out_dir = Path(tmp) / "out"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = tuh.main(["--out-dir", str(out_dir), "--config", str(cfg)])
            self.assertEqual(rc, 0)
            report = json.loads((out_dir / tuh.REPORT_NAME).read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "disabled")
            self.assertIsNone(report["config_snapshot"])

    def test_disabled_ignores_missing_task_args(self) -> None:
        # Выключенный скрипт — noop даже без --issue/--task-file (daily не трогаем).
        with tempfile.TemporaryDirectory() as tmp:
            cfg = write_config(
                Path(tmp) / "fah.config.yml", valid_section(enabled=False)
            )
            out_dir = Path(tmp) / "out"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = tuh.main(["--out-dir", str(out_dir), "--config", str(cfg)])
            self.assertEqual(rc, 0)
            self.assertEqual(
                json.loads((out_dir / tuh.REPORT_NAME).read_text(encoding="utf-8"))["status"],
                "disabled",
            )

    def test_real_repo_config_parses_and_neighbour_scheme_intact(self) -> None:
        import test_user_scheme as tus

        config = tuh.load_config(env={})
        self.assertIsNotNone(config)
        # Владелец 31.12: daily-включение — обязанность плана (раздел 2).
        self.assertTrue(config.enabled)
        self.assertEqual([c.name for c in config.candidates], ["A", "B"])
        self.assertEqual([c.strategy for c in config.candidates], ["explore", "goal"])
        self.assertEqual(config.base_url, BASE_URL)
        # Phase 2: кандидат C и порог подтверждения из той же секции.
        self.assertIsNotNone(config.candidate_c)
        self.assertEqual(config.candidate_c.name, "C")
        self.assertEqual(config.candidate_c.strategy, "verify")
        self.assertTrue(config.candidate_c.knows_task)
        self.assertIsNotNone(config.confirmation)
        self.assertGreaterEqual(config.confirmation.min_evidence_steps, 1)
        self.assertEqual(config.candidate_c.model_route, "nemotron-super-vl-nvidia")
        # Соседняя секция test_user.harness2 (A/B/C) не сломана добавлением.
        scheme = tus.load_config(env={})
        self.assertIsNotNone(scheme)
        self.assertTrue(scheme.enabled)
        self.assertEqual([c.name for c in scheme.candidates], ["A", "B"])


class ConfigParsingTest(unittest.TestCase):
    def _parse(self, section) -> tuh.Harness2Config:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(Path(tmp) / "fah.config.yml", section)
            config = tuh.load_config(path, env={})
        assert config is not None
        return config

    def test_valid_section(self) -> None:
        config = self._parse(valid_section())
        self.assertTrue(config.enabled)
        self.assertTrue(config.parallel)
        self.assertEqual(config.session_timeout_seconds, 30.0)
        self.assertEqual(config.base_url, BASE_URL)
        self.assertEqual([(c.name, c.knows_task, c.max_steps) for c in config.candidates],
                         [("A", False, 4), ("B", True, 4)])

    def test_missing_top_level_key_fails_closed_with_clear_error(self) -> None:
        section = valid_section()
        del section["base_url"]
        with self.assertRaises(tuh.Harness2Error) as ctx:
            self._parse(section)
        self.assertEqual(ctx.exception.source, "config")
        self.assertIn("missing keys: base_url", str(ctx.exception))

    def test_missing_candidate_key_fails_closed(self) -> None:
        section = valid_section()
        del section["candidates"][1]["max_steps"]
        with self.assertRaises(tuh.Harness2Error) as ctx:
            self._parse(section)
        self.assertIn("candidates[1]", str(ctx.exception))
        self.assertIn("missing keys: max_steps", str(ctx.exception))

    def test_unknown_key_fails_closed(self) -> None:
        with self.assertRaises(tuh.Harness2Error) as ctx:
            self._parse(valid_section(extra_key=1))
        self.assertIn("unknown keys: extra_key", str(ctx.exception))

    def test_garbage_sections_fail_closed(self) -> None:
        base = valid_section()
        bad_cases = [
            "not-a-mapping",
            valid_section(enabled="yes"),
            valid_section(parallel="true"),
            valid_section(session_timeout_seconds=0),
            valid_section(session_timeout_seconds=True),
            valid_section(base_url="http://insecure.example/"),
            valid_section(base_url=""),
            valid_section(candidates=[]),
            valid_section(candidates=base["candidates"][:1]),
            valid_section(candidates=[
                {**base["candidates"][0], "strategy": "explore", "knows_task": True},
                base["candidates"][1],
            ]),
            valid_section(candidates=[
                base["candidates"][0],
                {**base["candidates"][1], "strategy": "explore", "knows_task": False},
            ]),
            valid_section(candidates=[
                {**base["candidates"][0], "max_steps": 1},
                base["candidates"][1],
            ]),
            valid_section(candidates=[
                {**base["candidates"][0], "max_steps": True},
                base["candidates"][1],
            ]),
            valid_section(candidates=[
                {**base["candidates"][0], "name": "C"},
                base["candidates"][1],
            ]),
            valid_section(candidates=[
                {**base["candidates"][0], "model_route": ""},
                base["candidates"][1],
            ]),
        ]
        for section in bad_cases:
            with self.subTest(section=section):
                with self.assertRaises(tuh.Harness2Error) as ctx:
                    self._parse(section)
                self.assertEqual(ctx.exception.source, "config")

    def test_broken_yaml_missing_file_and_unknown_route_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "fah.config.yml"
            broken.write_text("test_user: [unclosed\n", encoding="utf-8")
            with self.assertRaises(tuh.Harness2Error):
                tuh.load_config(broken, env={})
            with self.assertRaises(tuh.Harness2Error):
                tuh.load_config(Path(tmp) / "absent.yml", env={})
        with self.assertRaises(tuh.Harness2Error):
            tuh.resolve_model_route("no-such-route")
        # Известный маршрут из model_chain*.json резолвится в id модели.
        self.assertTrue(tuh.resolve_model_route("nemotron-super-vl-nvidia"))

    def test_config_bounded_oversize_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "fah.config.yml"
            payload = b"# " + b"x" * (tuh.MAX_CONFIG_BYTES + 10)
            cfg.write_bytes(payload)
            with self.assertRaises(tuh.Harness2Error) as ctx:
                tuh.load_config(cfg, env={})
            self.assertIn("cannot read config", str(ctx.exception))


class SchemeRunTest(unittest.TestCase):
    def _run(
        self,
        *,
        parallel: bool = True,
        barrier: threading.Barrier | None = None,
        scripts: dict[str, list[dict]] | None = None,
        base_url: str | None = None,
        task: str = TASK,
        driver_factory=None,
    ) -> tuple[Path, dict, dict[str, dict]]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name) / "out"
        section = valid_section(parallel=parallel)
        config = tuh.parse_section(section)
        scripts = scripts or {
            "explore": [{"action": "scroll", "target": "10", "reason": "A: непонятно меню"}],
            "goal": [{"action": "click", "target": "text=Settings", "reason": "B: Settings понятно, работает"}],
        }
        seen: dict[str, dict] = {}
        lock = threading.Lock()

        def model_factory(spec, task_text, model, prefixes, timeout):
            with lock:
                seen[spec.name] = {
                    "task_text": task_text,
                    "model": model,
                    "prefixes": list(prefixes),
                    "timeout": timeout,
                    "strategy": spec.strategy,
                }
            if barrier is not None:
                barrier.wait(timeout=5)
            return ScriptedModel(
                [*scripts[spec.strategy], {"action": "stop", "reason": "stop"}]
            )

        report = tuh.run_harness2(
            config=config,
            base_url=base_url or BASE_URL,
            task_text=task,
            out_dir=out_dir,
            task_source="task_file",
            driver_factory=driver_factory or (lambda: FakeDriver()),
            model_factory=model_factory,
        )
        return out_dir, report, seen

    def test_parallel_ab_run_and_report_schema(self) -> None:
        barrier = threading.Barrier(2)
        out_dir, report, seen = self._run(parallel=True, barrier=barrier)
        # Обе модели стартовали до продолжения (barrier) → запуск параллельный.
        self.assertEqual(sorted(seen), ["A", "B"])
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["status"], "completed")
        # A не знает задание, B знает.
        self.assertIsNone(seen["A"]["task_text"])
        self.assertEqual(seen["B"]["task_text"], TASK)
        self.assertEqual(seen["A"]["strategy"], "explore")
        self.assertEqual(seen["B"]["strategy"], "goal")
        self.assertEqual(seen["A"]["prefixes"], [BASE_URL])

        # Обязательные поля отчёта.
        for field in ("candidates", "config_snapshot", "generated_at", "schema"):
            self.assertIn(field, report)
        self.assertEqual(set(report["candidates"]), {"A", "B"})
        report_path = out_dir / tuh.REPORT_NAME
        on_disk = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["schema"], tuh.REPORT_SCHEMA)
        self.assertTrue((out_dir / tuh.DIGEST_NAME).is_file())
        for name in ("A", "B"):
            entry = on_disk["candidates"][name]
            for field in ("task", "trace_path", "findings", "metrics"):
                self.assertIn(field, entry, name)
            self.assertTrue(entry["trace_path"], name)
            self.assertTrue((out_dir / entry["trace_path"]).is_file(), name)
            self.assertEqual(entry["status"], "ok", name)
            metrics = entry["metrics"]
            for field in (
                "steps", "duration_seconds", "screenshots", "evidence_steps",
                "actions_seen", "stopped_reason", "ok",
            ):
                self.assertIn(field, metrics, name)
            self.assertGreaterEqual(metrics["steps"], 1)
            self.assertGreaterEqual(metrics["screenshots"], 1)
        self.assertIsNone(on_disk["candidates"]["A"]["task"])
        self.assertEqual(on_disk["candidates"]["B"]["task"], TASK)

        # findings не пусты при находках: reason'ы классифицированы.
        a_findings = [f for f in on_disk["candidates"]["A"]["findings"] if f["kind"] != "note"]
        b_findings = [f for f in on_disk["candidates"]["B"]["findings"] if f["kind"] != "note"]
        self.assertTrue(a_findings, on_disk["candidates"]["A"]["findings"])
        self.assertTrue(b_findings, on_disk["candidates"]["B"]["findings"])
        self.assertTrue(any(f["kind"] == "unclear" for f in a_findings))
        self.assertTrue(any(f["kind"] == "clear" for f in b_findings))
        # config_snapshot фиксирует параметры и резолв моделей.
        snap = on_disk["config_snapshot"]
        self.assertEqual(snap["base_url"], BASE_URL)
        self.assertEqual(snap["candidates"][0]["model"], tuh.resolve_model_route("nemotron-super-vl-nvidia"))
        # digest содержит имена кандидатов.
        digest = (out_dir / tuh.DIGEST_NAME).read_text(encoding="utf-8")
        self.assertIn("Кандидат A", digest)
        self.assertIn("Кандидат B", digest)

    def test_sequential_when_parallel_disabled(self) -> None:
        out_dir, report, seen = self._run(parallel=False)
        self.assertTrue(report["ok"], report)
        self.assertEqual(sorted(seen), ["A", "B"])
        self.assertIsNone(seen["A"]["task_text"])
        self.assertEqual(seen["B"]["task_text"], TASK)

    def test_step_error_becomes_broken_finding_and_fails_closed(self) -> None:
        scripts = {
            "explore": [
                {"action": "click", "target": "text=Settings", "reason": "probe"},
            ],
            "goal": [
                {"action": "click", "target": "text=Settings", "reason": "goal click"},
            ],
        }

        class FailingClickDriver(FakeDriver):
            def click(self, selector: str) -> dict:
                raise tub.BrowserUserError("action", "click failed: element not found")

        out_dir, report, _seen = self._run(
            scripts=scripts,
            driver_factory=lambda: FailingClickDriver(),
        )
        self.assertFalse(report["ok"])
        self.assertEqual(report["status"], "error")
        self.assertEqual(report["error"]["class"], "action")
        for name in ("A", "B"):
            entry = report["candidates"][name]
            self.assertEqual(entry["status"], "error")
            broken = [f for f in entry["findings"] if f["kind"] == "broken"]
            self.assertTrue(broken, entry["findings"])
            self.assertIn("click failed", broken[0]["text"])
            self.assertEqual(entry["metrics"]["error"]["class"], "action")

    def test_policy_blocked_goto_in_b_does_not_flip_report_to_partial(self) -> None:
        # Живой кейс 01.01: B (goal, task 3391 chars про migrated project)
        # пробует goto вне allowlist -> шаг фиксируется error, сессия жива,
        # кандидат B не error, отчёт completed (не partial/error).
        off_url = "https://free-autonomy-harness.github.io/harness-fain/"
        scripts = {
            "explore": [
                {"action": "scroll", "target": "10", "reason": "A: непонятно меню"},
            ],
            "goal": [
                {"action": "goto", "target": off_url, "reason": "иду на live URL проекта"},
                {"action": "click", "target": "text=Settings", "reason": "B: Settings работает"},
            ],
        }
        base_section = valid_section()
        base_section["candidate_C"] = {
            "name": "C", "strategy": "verify", "knows_task": True,
            "max_steps": 4, "model_route": "nemotron-super-vl-nvidia",
        }
        base_section["confirmation"] = {"min_evidence_steps": 1}

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name) / "out"
        config = tuh.parse_section(base_section)

        def model_factory(spec, task_text, model, prefixes, timeout, context=""):
            if spec.name == "C":
                return ScriptedModel(
                    [{"action": "scroll", "target": "10", "reason": "A: непонятно меню"}]
                )
            return ScriptedModel([*scripts[spec.strategy], {"action": "stop", "reason": "stop"}])

        report = tuh.run_harness2(
            config=config,
            base_url=BASE_URL,
            task_text=TASK,
            out_dir=out_dir,
            task_source="task_file",
            driver_factory=lambda: FakeDriver(),
            model_factory=model_factory,
        )
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["status"], "completed")
        self.assertIsNone(report["error"])
        b_entry = report["candidates"]["B"]
        self.assertEqual(b_entry["status"], "ok")
        self.assertIsNone(b_entry["error"])
        self.assertEqual(b_entry["metrics"]["stopped_reason"], "model_stop")
        # Policy-шаг остался в трассе как error, но findings B сохранены.
        b_trace = [
            json.loads(line)
            for line in (out_dir / "B" / tuh.TRACE_NAME).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        policy_step = next(r for r in b_trace if r.get("result") == "error")
        self.assertEqual(policy_step["error"]["source"], "policy")
        self.assertIn("outside allowlist", policy_step["error"]["message"])
        self.assertTrue(any("Settings работает" in f["text"] for f in b_entry["findings"]))
        # C-верификация A-находки не потерялась (verified_findings > 0).
        self.assertGreaterEqual(len(report["verified_findings"]), 1, report["unconfirmed_findings"])

    def test_browser_unavailable_is_skip(self) -> None:
        def unavailable():
            raise tub.BrowserUnavailable("browser runtime unavailable: playwright is not installed")

        out_dir, report, _seen = self._run(driver_factory=unavailable)
        self.assertTrue(report["ok"])
        self.assertEqual(report["status"], "skipped")
        for name in ("A", "B"):
            entry = report["candidates"][name]
            self.assertEqual(entry["status"], "skipped")
            self.assertTrue(entry["metrics"]["skipped"])
            self.assertEqual(entry["findings"], [])

    def test_empty_task_fails_closed_when_b_needs_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(tuh.Harness2Error):
                tuh.run_harness2(
                    config=tuh.parse_section(valid_section()),
                    base_url=BASE_URL,
                    task_text="",
                    out_dir=Path(tmp) / "out",
                    driver_factory=lambda: FakeDriver(),
                    model_factory=lambda *a, **k: ScriptedModel([]),
                )

    def test_secrets_never_reach_artifacts(self) -> None:
        out_dir, report, _seen = self._run(
            scripts={
                "explore": [
                    {"action": "scroll", "target": "10",
                     "reason": f"видел токен {SECRET} на странице"},
                ],
                "goal": [
                    {"action": "scroll", "target": "10",
                     "reason": "ok"},
                ],
            },
        )
        self.assertTrue(report["ok"], report)
        for path in out_dir.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".jsonl", ".md"):
                self.assertNotIn(SECRET, path.read_text(encoding="utf-8"), str(path))


class CliIssueAndTaskFlowTest(unittest.TestCase):
    """CLI enabled-путь end-to-end на моках драйвера/модели (без сети)."""

    def _run_enabled(self, argv_extra: list[str], *, env_extra: dict | None = None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = write_config(Path(tmp.name) / "fah.config.yml", valid_section())
        out_dir = Path(tmp.name) / "out"
        created: list[tuple[str, str | None]] = []

        def fake_model(api_key, *, model, timeout, stream, allowed_prefixes,
                       prompt_strategy="default", task_text=None, context=""):
            created.append((prompt_strategy, task_text))
            decisions = {
                "explore": [{"action": "scroll", "target": "10", "reason": "A: непонятно"}],
                "goal": [{"action": "click", "target": "text=Settings", "reason": "B: работает"}],
            }[prompt_strategy]
            return ScriptedModel([*decisions, {"action": "stop", "reason": "stop"}])

        env = {k: v for k, v in os.environ.items() if not k.startswith("TEST_USER_HARNESS2_")}
        env["NVIDIA_API_KEY"] = SECRET
        env.update(env_extra or {})
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(tuh, "PlaywrightDriver", side_effect=lambda: FakeDriver()),
            mock.patch.object(tuh, "NvidiaDecisionModel", side_effect=fake_model),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            rc = tuh.main(
                ["--out-dir", str(out_dir), "--config", str(cfg), *argv_extra]
            )
        return rc, stdout.getvalue(), stderr.getvalue(), out_dir, created

    def test_enabled_cli_with_task_file_runs_ab(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task_file = Path(tmp) / "task.txt"
            task_file.write_text(TASK + "\n", encoding="utf-8")
            rc, out, err, out_dir, created = self._run_enabled(
                ["--task-file", str(task_file)]
            )
            self.assertEqual(rc, 0, err)
            summary = json.loads(out.strip().splitlines()[-1])
            self.assertTrue(summary["ok"])
            self.assertEqual(sorted(summary["candidates"]), ["A", "B"])
            self.assertEqual(
                sorted(created, key=lambda item: item[0]),
                [("explore", None), ("goal", TASK)],
            )
            report = json.loads((out_dir / tuh.REPORT_NAME).read_text(encoding="utf-8"))
            self.assertEqual(report["task_source"], "task_file")
            for path in out_dir.rglob("*"):
                if path.is_file() and path.suffix in (".json", ".jsonl", ".md"):
                    self.assertNotIn(SECRET, path.read_text(encoding="utf-8"), str(path))

    def test_enabled_cli_with_issue_uses_fetch_issue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            task_file = Path(tmp) / "task.txt"
            # Проверяем именно --issue-ветку: fetch_issue замокан (сети нет).
            with mock.patch.object(
                tuh.tut,
                "fetch_issue",
                return_value={"title": "Заголовок", "body": "Тело задания"},
            ) as fetch:
                rc, out, err, out_dir, created = self._run_enabled(
                    ["--issue", "42"],
                    env_extra={
                        "GH_TOKEN": "ghs_not_a_real_token_value",
                        "TEST_USER_HARNESS2_ISSUE_REPO": "free-autonomy-harness/fah-core",
                    },
                )
            self.assertEqual(rc, 0, err)
            fetch.assert_called_once()
            args, _kwargs = fetch.call_args
            self.assertEqual(args[0], "free-autonomy-harness/fah-core")
            self.assertEqual(args[1], 42)
            goal_task = next(t for s, t in created if s == "goal")
            self.assertIn("Заголовок", goal_task)
            self.assertIn("Тело задания", goal_task)
            self.assertIsNone(next(t for s, t in created if s == "explore"))
            report = json.loads((out_dir / tuh.REPORT_NAME).read_text(encoding="utf-8"))
            self.assertEqual(report["task_source"], "issue")

    def test_issue_without_token_is_clean_error(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "GH_TOKEN"}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = write_config(Path(tmp.name) / "fah.config.yml", valid_section())
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stderr(stderr):
            rc = tuh.main(
                ["--out-dir", str(Path(tmp.name) / "out"), "--config", str(cfg), "--issue", "7"]
            )
        self.assertEqual(rc, 2)
        self.assertIn("requires GH_TOKEN", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())


class TaskFileBoundedTest(unittest.TestCase):
    def _run_cli(self, task_file: Path, extra: list[str] | None = None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = write_config(Path(tmp.name) / "fah.config.yml", valid_section())
        out_dir = Path(tmp.name) / "out"
        env = {k: v for k, v in os.environ.items() if k != "TEST_USER_HARNESS2_CONFIG"}
        captured: list[tuple[Path, str, str, str]] = []

        def fake_run(config, base_url, task_text, out_dir, task_source=None, **kwargs):
            captured.append((out_dir, base_url, task_text, task_source or ""))
            report = {
                "schema": tuh.REPORT_SCHEMA,
                "generated_at": tuh._utc_now(),
                "enabled": True,
                "disabled": False,
                "ok": True,
                "status": "completed",
                "base_url": base_url,
                "task_source": task_source,
                "task_chars": len(task_text),
                "config_snapshot": tuh.config_snapshot(config),
                "candidates": {},
                "error": None,
            }
            return tuh.write_report(out_dir, report)

        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ["--out-dir", str(out_dir), "--config", str(cfg), "--task-file", str(task_file)]
        argv.extend(extra or [])
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(tuh, "run_harness2", side_effect=fake_run),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            rc = tuh.main(argv)
        return rc, stdout.getvalue(), stderr.getvalue(), captured, out_dir

    def test_at_limit_task_file_is_accepted_identically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            limit = tuh.MAX_TASK_BYTES
            # Ровно лимит: текст + паддинг пробелами/переводами строк.
            prefix = b"TASK-AT-LIMIT "
            body = prefix + b"\n" * (limit - len(prefix))
            self.assertEqual(len(body), limit)
            at_limit = Path(tmp) / "task.txt"
            at_limit.write_bytes(body)
            rc, _out, err, captured, _out_dir = self._run_cli(at_limit)
            self.assertEqual(rc, 0, err)
            self.assertEqual(err, "")
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0][2], "TASK-AT-LIMIT")
            self.assertEqual(captured[0][3], "task_file")

    def test_oversize_task_file_is_clean_error_exit_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            oversize = Path(tmp) / "task.txt"
            oversize.write_bytes(b"A" * (tuh.MAX_TASK_BYTES + 1))
            rc, out, err, captured, _out_dir = self._run_cli(oversize)
            self.assertEqual(rc, 2)
            self.assertEqual(captured, [])
            self.assertIn("error:", err)
            self.assertIn("cannot read task file", err)
            self.assertNotIn("Traceback", err)
            self.assertNotIn("Traceback", out)

    def test_symlink_task_file_is_clean_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "real.txt"
            target.write_text("TASK через симлинк\n", encoding="utf-8")
            link = Path(tmp) / "link.txt"
            link.symlink_to(target)
            rc, _out, err, captured, _out_dir = self._run_cli(link)
            self.assertEqual(rc, 2)
            self.assertEqual(captured, [])
            self.assertIn("cannot read task file", err)
            self.assertNotIn("Traceback", err)

    def test_empty_task_file_is_clean_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "task.txt"
            empty.write_text("   \n", encoding="utf-8")
            rc, _out, err, captured, _out_dir = self._run_cli(empty)
            self.assertEqual(rc, 2)
            self.assertEqual(captured, [])
            self.assertIn("task file is empty", err)

    def test_issue_and_task_file_are_mutually_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = tuh.main(["--out-dir", str(out_dir), "--issue", "1", "--task-file", "x"])
            self.assertEqual(rc, 2)
            self.assertIn("either --issue or --task-file", stderr.getvalue())

    def test_enabled_cli_requires_task_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = write_config(Path(tmp) / "fah.config.yml", valid_section())
            out_dir = Path(tmp) / "out"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = tuh.main(["--out-dir", str(out_dir), "--config", str(cfg)])
            self.assertEqual(rc, 2)
            self.assertIn("requires --issue or --task-file", stderr.getvalue())

    def test_bounded_read_helper_oversize_at_limit_regular(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.bin"
            path.write_bytes(b"x" * 10)
            self.assertEqual(tuh.read_bounded_bytes(path, 10, what="f"), b"x" * 10)
            with self.assertRaises(OSError):
                tuh.read_bounded_bytes(path, 9, what="f")
            directory = Path(tmp) / "dir"
            directory.mkdir()
            with self.assertRaises(OSError):
                tuh.read_bounded_bytes(directory, 10, what="f")


class ClassifyReasonTest(unittest.TestCase):
    def test_categories(self) -> None:
        self.assertEqual(tuh.classify_reason("непонятно, где кнопка"), "unclear")
        self.assertEqual(tuh.classify_reason("кнопка сломана, не работает"), "broken")
        self.assertEqual(tuh.classify_reason("всё понятно, работает"), "clear")
        self.assertEqual(tuh.classify_reason("перешёл на settings"), "note")


def phase2_section(**overrides) -> dict:
    section = valid_section()
    section["candidate_C"] = {
        "name": "C",
        "strategy": "verify",
        "knows_task": True,
        "max_steps": 6,
        "model_route": "nemotron-super-vl-nvidia",
    }
    section["confirmation"] = {"min_evidence_steps": 1}
    section.update(overrides)
    return section


class Phase2ConfigTest(unittest.TestCase):
    def _parse(self, section) -> tuh.Harness2Config:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(Path(tmp) / "fah.config.yml", section)
            config = tuh.load_config(path, env={})
        assert config is not None
        return config

    def test_phase2_section_parses(self) -> None:
        config = self._parse(phase2_section())
        self.assertIsNotNone(config.candidate_c)
        assert config.candidate_c is not None and config.confirmation is not None
        self.assertEqual(
            (
                config.candidate_c.name,
                config.candidate_c.strategy,
                config.candidate_c.knows_task,
                config.candidate_c.max_steps,
            ),
            ("C", "verify", True, 6),
        )
        self.assertEqual(config.confirmation.min_evidence_steps, 1)

    def test_phase1_section_without_phase2_keys_still_parses(self) -> None:
        config = self._parse(valid_section())
        self.assertIsNone(config.candidate_c)
        self.assertIsNone(config.confirmation)

    def test_half_phase2_keys_fail_closed(self) -> None:
        no_conf = phase2_section()
        del no_conf["confirmation"]
        no_c = phase2_section()
        del no_c["candidate_C"]
        for section in (no_conf, no_c):
            with self.subTest(section=section):
                with self.assertRaises(tuh.Harness2Error) as ctx:
                    self._parse(section)
                self.assertEqual(ctx.exception.source, "config")
                self.assertIn("candidate_C and confirmation", str(ctx.exception))

    def test_bad_phase2_values_fail_closed(self) -> None:
        c = phase2_section()["candidate_C"]
        bad_cases = [
            phase2_section(candidate_C={**c, "name": "B"}),
            phase2_section(candidate_C={**c, "strategy": "goal"}),
            phase2_section(candidate_C={**c, "knows_task": False}),
            phase2_section(candidate_C={**c, "max_steps": 1}),
            phase2_section(candidate_C={**c, "unknown": 1}),
            phase2_section(confirmation={}),
            phase2_section(confirmation={"min_evidence_steps": -1}),
            phase2_section(confirmation={"min_evidence_steps": True}),
            phase2_section(confirmation={"min_evidence_steps": 1, "extra": 2}),
        ]
        for section in bad_cases:
            with self.subTest(section=section):
                with self.assertRaises(tuh.Harness2Error) as ctx:
                    self._parse(section)
                self.assertEqual(ctx.exception.source, "config")


class Phase2VerifierFlowTest(unittest.TestCase):
    """C запускает свою сессию после A|B; агрегация confirmed/unconfirmed."""

    def _run(
        self,
        *,
        scripts: dict[str, list[dict]] | None = None,
        min_evidence_steps: int = 1,
        section_overrides: dict | None = None,
        wrap_run=None,
    ):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name) / "out"
        overrides = dict(section_overrides or {})
        overrides["confirmation"] = {"min_evidence_steps": min_evidence_steps}
        config = tuh.parse_section(phase2_section(**overrides))
        scripts = scripts or {
            "explore": [{"action": "scroll", "target": "10", "reason": "A: непонятно меню"}],
            "goal": [{"action": "click", "target": "text=Settings", "reason": "B: Settings понятно, работает"}],
            "verify": [{"action": "scroll", "target": "10", "reason": "a: непонятно   меню"}],
        }
        order: list[str] = []
        seen: dict[str, dict] = {}
        lock = threading.Lock()

        def model_factory(spec, task_text, model, prefixes, timeout, context=""):
            with lock:
                order.append(spec.name)
                seen[spec.name] = {
                    "task_text": task_text,
                    "context": context,
                    "strategy": spec.strategy,
                }
            stop_reason = "stop" if spec.name != "C" else "done-c"
            return ScriptedModel(
                [*scripts.get(spec.strategy, []), {"action": "stop", "reason": stop_reason}]
            )

        original = tuh.run_browser_session

        def wrapped(driver, model, cand_dir, **kwargs):
            manifest = original(driver, model, cand_dir, **kwargs)
            if wrap_run is not None:
                wrap_run(Path(cand_dir))
            return manifest

        with mock.patch.object(tuh, "run_browser_session", side_effect=wrapped):
            report = tuh.run_harness2(
                config=config,
                base_url=BASE_URL,
                task_text=TASK,
                out_dir=out_dir,
                task_source="task_file",
                driver_factory=lambda: FakeDriver(),
                model_factory=model_factory,
            )
        return out_dir, report, seen, order

    def test_c_runs_after_ab_with_verify_strategy_and_context(self) -> None:
        out_dir, report, seen, order = self._run()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["status"], "completed")
        # Порядок: сначала A|B (параллельно), затем C последовательно.
        self.assertEqual(sorted(order[:2]), ["A", "B"])
        self.assertEqual(order[2], "C")
        self.assertEqual(seen["C"]["strategy"], "verify")
        self.assertIsNotNone(seen["C"]["task_text"])
        self.assertIn(TASK, seen["C"]["task_text"])
        # C видит спорные места и находки/трассы A и B в контексте.
        context = seen["C"]["context"]
        self.assertIn("непонятно меню", context)
        self.assertIn("Кандидат A", context)
        self.assertIn("Кандидат B", context)
        self.assertTrue((out_dir / "C" / tuh.TRACE_NAME).is_file())
        c_entry = report["candidate_C"]
        for field in ("status", "trace_path", "findings", "metrics", "disputed_spots_count"):
            self.assertIn(field, c_entry)
        self.assertEqual(c_entry["status"], "ok")
        self.assertEqual(c_entry["trace_path"], f"C/{tuh.TRACE_NAME}")
        # Спорные места: A unclear "непонятно меню" vs B clear (расхождение).
        self.assertEqual(c_entry["disputed_spots_count"], 2)

    def test_match_confirms_and_no_match_unconfirmed(self) -> None:
        # A: "непонятно меню" (unclear), B: "Settings понятно, работает" (clear),
        # C повторяет A-находку в другом регистре/пробелах → match только у A.
        out_dir, report, _seen, _order = self._run()
        verified = report["verified_findings"]
        unconfirmed = report["unconfirmed_findings"]
        self.assertEqual(len(verified), 1, verified)
        self.assertEqual(verified[0]["source"], "A")
        self.assertEqual(verified[0]["kind"], "unclear")
        self.assertEqual(verified[0]["detail"], "A: непонятно меню")
        self.assertTrue(verified[0]["confirmed_by_C"])
        self.assertGreaterEqual(verified[0]["evidence_steps"], 1)
        self.assertTrue(unconfirmed, unconfirmed)
        self.assertTrue(all(not item["confirmed_by_C"] for item in unconfirmed))
        self.assertEqual(
            {item["source"] for item in unconfirmed}, {"A", "B"}
        )
        # Схема v2 и digest-секции.
        on_disk = json.loads((out_dir / tuh.REPORT_NAME).read_text(encoding="utf-8"))
        self.assertEqual(on_disk["schema"], "testuser-harness2-report/v2")
        for field in (
            "candidates", "candidate_C", "verified_findings", "unconfirmed_findings",
            "config_snapshot", "generated_at", "disputed_spots",
        ):
            self.assertIn(field, on_disk)
        # v1-поля сохранены.
        self.assertEqual(set(on_disk["candidates"]), {"A", "B"})
        for name in ("A", "B"):
            for field in ("task", "trace_path", "findings", "metrics"):
                self.assertIn(field, on_disk["candidates"][name])
        digest = (out_dir / tuh.DIGEST_NAME).read_text(encoding="utf-8")
        self.assertIn("Кандидат C", digest)
        self.assertIn("verified", digest)
        self.assertIn("unconfirmed", digest)

    def test_threshold_not_reached_demotes_to_unconfirmed(self) -> None:
        # C: только stop с matching-reason → 1 evidence-шаг; порог 2 → не подтверждено.
        scripts = {
            "explore": [{"action": "scroll", "target": "10", "reason": "A: непонятно меню"}],
            "goal": [{"action": "click", "target": "text=Settings", "reason": "B: работает"}],
            "verify": [{"action": "stop", "reason": "a: непонятно меню"}],
        }
        out_dir, report, _seen, _order = self._run(
            scripts=scripts, min_evidence_steps=2
        )
        self.assertEqual(report["verified_findings"], [])
        self.assertTrue(report["unconfirmed_findings"])
        a_item = next(
            item for item in report["unconfirmed_findings"]
            if item["source"] == "A" and item["kind"] == "unclear"
        )
        self.assertFalse(a_item["confirmed_by_C"])
        self.assertTrue(a_item["matched_by_C"])  # match был, но порог не достигнут
        self.assertLess(a_item["evidence_steps"], 2)
        self.assertEqual(report["candidate_C"]["metrics"]["evidence_steps"], 1)

    def test_verifier_not_run_when_phase2_absent(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name) / "out"
        order: list[str] = []

        def model_factory(spec, task_text, model, prefixes, timeout):
            order.append(spec.name)
            return ScriptedModel([{"action": "scroll", "target": "10", "reason": "e"}])

        report = tuh.run_harness2(
            config=tuh.parse_section(valid_section()),
            base_url=BASE_URL,
            task_text=TASK,
            out_dir=out_dir,
            driver_factory=lambda: FakeDriver(),
            model_factory=model_factory,
        )
        self.assertEqual(sorted(order), ["A", "B"])
        self.assertIsNone(report["candidate_C"])
        self.assertEqual(report["verified_findings"], [])
        self.assertEqual(report["unconfirmed_findings"], [])
        self.assertEqual(report["schema"], "testuser-harness2-report/v2")

    def test_oversize_trace_for_c_context_is_clean_error(self) -> None:
        def blow_up(cand_dir: Path) -> None:
            if cand_dir.name == "A":
                (cand_dir / tuh.TRACE_NAME).write_bytes(b"x" * (tuh.MAX_TRACE_BYTES + 1))

        with self.assertRaises(tuh.Harness2Error) as ctx:
            self._run(wrap_run=blow_up)
        self.assertEqual(ctx.exception.source, "trace")
        self.assertIn("cannot read trace A", str(ctx.exception))

    def test_read_trace_bounded_oversize_at_limit_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            line = json.dumps({"step": 1, "action": "scroll"}) + "\n"
            path.write_text(line, encoding="utf-8")
            records = tuh.read_trace_bounded(path)
            self.assertEqual(records[0]["action"], "scroll")
            self.assertEqual(tuh.read_trace_bounded(Path(tmp) / "absent.jsonl"), [])
            oversized = Path(tmp) / "big.jsonl"
            oversized.write_bytes(b"A" * (tuh.MAX_TRACE_BYTES + 1))
            with self.assertRaises(tuh.Harness2Error) as ctx:
                tuh.read_trace_bounded(oversized, what="trace A")
            self.assertIn("cannot read trace A", str(ctx.exception))
            link = Path(tmp) / "link.jsonl"
            link.symlink_to(path)
            with self.assertRaises(tuh.Harness2Error):
                tuh.read_trace_bounded(link, what="trace B")


class Phase2DisputedSpotsTest(unittest.TestCase):
    def test_divergence_kind_detail_and_all_broken(self) -> None:
        a = [
            {"kind": "unclear", "text": "меню непонятно"},
            {"kind": "clear", "text": "Общее"},
            {"kind": "broken", "text": "кнопка не работает"},
            {"kind": "note", "text": "просто заметка"},
        ]
        b = [
            {"kind": "clear", "text": "меню непонятно"},  # расхождение kind
            {"kind": "clear", "text": "  ОБЩЕЕ "},  # совпадение после normalize
            {"kind": "broken", "text": "кнопка не работает"},  # broken у обоих
            {"kind": "note", "text": "другая заметка"},  # расхождение detail
        ]
        spots = tuh.compute_disputed_spots(a, b)
        keys = [(s["kind"], s["detail"], s["sources"]) for s in spots]
        self.assertEqual(
            keys,
            [
                ("unclear", "меню непонятно", ["A"]),
                ("broken", "кнопка не работает", ["A", "B"]),
                ("note", "просто заметка", ["A"]),
                ("clear", "меню непонятно", ["B"]),
                ("note", "другая заметка", ["B"]),
            ],
        )
        # Детерминированность: повторный вызов даёт тот же результат.
        self.assertEqual(spots, tuh.compute_disputed_spots(a, b))

    def test_no_disputes_when_identical(self) -> None:
        a = [{"kind": "clear", "text": "Всё работает"}]
        b = [{"kind": "clear", "text": "всё   РАБОТАЕТ"}]
        self.assertEqual(tuh.compute_disputed_spots(a, b), [])

    def test_normalize_key_and_empty_detail_ignored(self) -> None:
        self.assertEqual(tuh.normalize_key_part("  Hello \t  WORLD "), "hello world")
        self.assertEqual(
            tuh.finding_key({"kind": " Broken ", "text": "A  B"}),
            ("broken", "a b"),
        )
        self.assertEqual(
            tuh.compute_disputed_spots([{"kind": "note", "text": "   "}], []), []
        )


class Phase3PublishConfigTest(unittest.TestCase):
    def _parse(self, section) -> tuh.Harness2Config:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(Path(tmp) / "fah.config.yml", section)
            config = tuh.load_config(path, env={})
        assert config is not None
        return config

    def test_publish_defaults_true_and_explicit_false(self) -> None:
        self.assertTrue(self._parse(valid_section()).publish.write_findings)
        self.assertTrue(self._parse(phase2_section()).publish.write_findings)
        config = self._parse(phase2_section(publish={"write_findings": False}))
        self.assertFalse(config.publish.write_findings)
        config = self._parse(phase2_section(publish={"write_findings": True}))
        self.assertTrue(config.publish.write_findings)

    def test_bad_publish_fails_closed(self) -> None:
        for section in (
            phase2_section(publish="yes"),
            phase2_section(publish={}),
            phase2_section(publish={"write_findings": "true"}),
            phase2_section(publish={"write_findings": True, "extra": 1}),
        ):
            with self.subTest(section=section):
                with self.assertRaises(tuh.Harness2Error) as ctx:
                    self._parse(section)
                self.assertEqual(ctx.exception.source, "config")

    def test_repo_config_has_publish_true_and_stays_disabled(self) -> None:
        config = tuh.load_config(env={})
        assert config is not None
        # Владелец 31.12: схема включена в daily (enabled=true), publish true.
        self.assertTrue(config.enabled)
        self.assertTrue(config.publish.write_findings)


class Phase3FindingsTest(unittest.TestCase):
    def _run(self, *, section_overrides: dict | None = None, scripts: dict | None = None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name) / "out"
        overrides = dict(section_overrides or {})
        overrides["confirmation"] = {"min_evidence_steps": 1}
        config = tuh.parse_section(phase2_section(**overrides))
        scripts = scripts or {
            "explore": [{"action": "scroll", "target": "10", "reason": "A: непонятно меню"}],
            "goal": [{"action": "click", "target": "text=Settings", "reason": "B: Settings понятно, работает"}],
            "verify": [{"action": "scroll", "target": "10", "reason": "a: непонятно   меню"}],
        }

        def model_factory(spec, task_text, model, prefixes, timeout, context=""):
            return ScriptedModel(
                [*scripts.get(spec.strategy, []), {"action": "stop", "reason": "stop"}]
            )

        report = tuh.run_harness2(
            config=config,
            base_url=BASE_URL,
            task_text=TASK,
            out_dir=out_dir,
            task_source="task_file",
            driver_factory=lambda: FakeDriver(),
            model_factory=model_factory,
        )
        return out_dir, report

    def test_findings_written_with_schema_and_stable_id(self) -> None:
        out_dir, report = self._run()
        self.assertTrue(report["ok"], report)
        path = out_dir / tuh.FINDINGS_NAME
        self.assertTrue(path.is_file())
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "test-user-findings/v1")
        for field in ("generated_at", "base_url", "task_source", "findings", "unconfirmed_count"):
            self.assertIn(field, doc)
        self.assertEqual(doc["base_url"], BASE_URL)
        self.assertEqual(doc["task_source"], "task_file")
        self.assertEqual(doc["unconfirmed_count"], len(report["unconfirmed_findings"]))
        self.assertEqual(len(doc["findings"]), len(report["verified_findings"]))
        item = next(
            f for f in doc["findings"] if f["source"] == "A" and f["kind"] == "unclear"
        )
        for finding in doc["findings"]:
            self.assertEqual(
                set(finding),
                {
                    "id", "source", "kind", "detail", "evidence_steps",
                    "url", "confirmed_by_C", "first_seen_step",
                },
            )
            self.assertTrue(finding["confirmed_by_C"])
        self.assertEqual(item["source"], "A")
        self.assertEqual(item["kind"], "unclear")
        self.assertEqual(item["detail"], "A: непонятно меню")
        self.assertTrue(item["confirmed_by_C"])
        self.assertGreaterEqual(item["evidence_steps"], 1)
        self.assertEqual(item["id"], tuh.finding_fingerprint_id("unclear", "A: непонятно меню", item["url"]))
        # Тот же запуск в другом out-dir → тот же id (стабильность).
        out_dir2, _report2 = self._run()
        doc2 = json.loads((out_dir2 / tuh.FINDINGS_NAME).read_text(encoding="utf-8"))
        self.assertIn(item["id"], {f["id"] for f in doc2["findings"]})
        # Нормализация kind/detail/url не влияет на id.
        self.assertEqual(
            tuh.finding_fingerprint_id(" Unclear ", "A:  непонятно\tменю", item["url"]),
            item["id"],
        )

    def test_findings_not_written_when_write_findings_false(self) -> None:
        out_dir, report = self._run(section_overrides={"publish": {"write_findings": False}})
        self.assertTrue(report["ok"], report)
        self.assertFalse((out_dir / tuh.FINDINGS_NAME).exists())
        self.assertTrue((out_dir / tuh.REPORT_NAME).is_file())

    def test_findings_not_written_when_disabled(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = write_config(Path(tmp.name) / "fah.config.yml", phase2_section(enabled=False))
        out_dir = Path(tmp.name) / "out"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = tuh.main(["--out-dir", str(out_dir), "--config", str(cfg)])
        self.assertEqual(rc, 0)
        self.assertFalse((out_dir / tuh.FINDINGS_NAME).exists())
        self.assertTrue((out_dir / tuh.REPORT_NAME).is_file())

    def test_findings_not_written_in_phase1_mode_without_c(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name) / "out"
        report = tuh.run_harness2(
            config=tuh.parse_section(valid_section()),
            base_url=BASE_URL,
            task_text=TASK,
            out_dir=out_dir,
            driver_factory=lambda: FakeDriver(),
            model_factory=lambda spec, task, model, prefixes, timeout: ScriptedModel(
                [{"action": "scroll", "target": "10", "reason": "x"}]
            ),
        )
        self.assertEqual(report["verified_findings"], [])
        path = out_dir / tuh.FINDINGS_NAME
        self.assertTrue(path.is_file())
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(doc["findings"], [])
        self.assertEqual(doc["unconfirmed_count"], 0)

    def test_atomic_overwrite_oversize_existing_is_clean_error_and_kept(self) -> None:
        out_dir, _report = self._run()
        path = out_dir / tuh.FINDINGS_NAME
        old = path.read_bytes()
        big = b"X" * (tuh.MAX_FINDINGS_BYTES + 1)
        path.write_bytes(big)
        with self.assertRaises(tuh.Harness2Error) as ctx:
            self._run_existing(out_dir)
        self.assertEqual(ctx.exception.source, "findings")
        self.assertIn("cannot read existing findings", str(ctx.exception))
        self.assertEqual(path.read_bytes(), big)  # старый файл не затёрт
        path.write_bytes(old)
        self._run_existing(out_dir)
        doc = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "test-user-findings/v1")

    def test_atomic_overwrite_symlink_existing_is_clean_error_and_kept(self) -> None:
        out_dir, _report = self._run()
        path = out_dir / tuh.FINDINGS_NAME
        path.unlink()
        victim = out_dir / "victim.txt"
        victim.write_text("keep", encoding="utf-8")
        path.symlink_to(victim)
        with self.assertRaises(tuh.Harness2Error) as ctx:
            self._run_existing(out_dir)
        self.assertEqual(ctx.exception.source, "findings")
        self.assertTrue(path.is_symlink())
        self.assertEqual(victim.read_text(encoding="utf-8"), "keep")

    def _run_existing(self, out_dir: Path) -> dict:
        config = tuh.parse_section(phase2_section(confirmation={"min_evidence_steps": 1}))
        scripts = {
            "explore": [{"action": "scroll", "target": "10", "reason": "A: непонятно меню"}],
            "goal": [{"action": "click", "target": "text=Settings", "reason": "B: работает"}],
            "verify": [{"action": "scroll", "target": "10", "reason": "a: непонятно меню"}],
        }
        return tuh.run_harness2(
            config=config,
            base_url=BASE_URL,
            task_text=TASK,
            out_dir=out_dir,
            task_source="task_file",
            driver_factory=lambda: FakeDriver(),
            model_factory=lambda spec, task, model, prefixes, timeout, context="": ScriptedModel(
                [*scripts.get(spec.strategy, []), {"action": "stop", "reason": "stop"}]
            ),
        )

    def test_v2_report_intact_with_findings(self) -> None:
        out_dir, report = self._run()
        on_disk = json.loads((out_dir / tuh.REPORT_NAME).read_text(encoding="utf-8"))
        self.assertEqual(on_disk["schema"], "testuser-harness2-report/v2")
        self.assertEqual(
            on_disk["config_snapshot"]["publish"], {"write_findings": True}
        )
        self.assertTrue((out_dir / tuh.DIGEST_NAME).is_file())
        self.assertTrue(on_disk["verified_findings"])
        self.assertTrue(on_disk["unconfirmed_findings"])
        # Секреты не попадают в findings-файл.
        self.assertNotIn(SECRET, (out_dir / tuh.FINDINGS_NAME).read_text(encoding="utf-8"))

    def test_cli_enabled_writes_findings_and_reports_path(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = write_config(Path(tmp.name) / "fah.config.yml", phase2_section())
        task_file = Path(tmp.name) / "task.txt"
        task_file.write_text(TASK + "\n", encoding="utf-8")
        out_dir = Path(tmp.name) / "out"

        def fake_model(api_key, *, model, timeout, stream, allowed_prefixes,
                       prompt_strategy="default", task_text=None, context=""):
            decisions = {
                "explore": [{"action": "scroll", "target": "10", "reason": "A: непонятно меню"}],
                "goal": [{"action": "click", "target": "text=Settings", "reason": "B: работает"}],
                "verify": [{"action": "scroll", "target": "10", "reason": "a: непонятно меню"}],
            }[prompt_strategy]
            return ScriptedModel([*decisions, {"action": "stop", "reason": "stop"}])

        env = {k: v for k, v in os.environ.items() if not k.startswith("TEST_USER_HARNESS2_")}
        env["NVIDIA_API_KEY"] = SECRET
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(tuh, "PlaywrightDriver", side_effect=lambda: FakeDriver()),
            mock.patch.object(tuh, "NvidiaDecisionModel", side_effect=fake_model),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            rc = tuh.main(["--out-dir", str(out_dir), "--config", str(cfg),
                           "--task-file", str(task_file)])
        self.assertEqual(rc, 0, stderr.getvalue())
        summary = json.loads(stdout.getvalue().strip().splitlines()[-1])
        self.assertEqual(summary["findings"], str(out_dir / tuh.FINDINGS_NAME))
        doc = json.loads((out_dir / tuh.FINDINGS_NAME).read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "test-user-findings/v1")
        self.assertTrue(
            any(f["source"] == "A" and f["kind"] == "unclear" for f in doc["findings"]),
            doc["findings"],
        )


if __name__ == "__main__":
    unittest.main()
