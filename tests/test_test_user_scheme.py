"""Harness² A/B/C схема browser test-user: конфиг, промпты, оркестрация, fail-closed.

Фейковые драйвер/модель: без сети и без Chrome. Проверяется:
- A («голый») не получает текст задания (prompt explore), B получает (goal);
- A и B идут параллельно (при parallel=true), порядок результатов A, B;
- ассемблер C получает задание и сводки A+B, проводит СВОЙ браузерный сеанс
  (отдельный драйвер, свой out-dir) и свой итоговый вызов модели;
- confirmed/unconfirmed парсятся fail-closed, в результаты (findings) идут
  только подтверждённые пункты, остальное — unconfirmed;
- мусор конфига/env → ошибка (не тихий дефолт);
- enabled=false / нет секции → прежний одиночный путь без harness2/;
- секреты не попадают в артефакты схемы.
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

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import test_user_browser as tub  # noqa: E402
import test_user_scheme as tus  # noqa: E402

FAIN_URL = "https://free-autonomy-harness.github.io/fain/"
SETTINGS_URL = FAIN_URL + "settings.html"
SECRET = "nvapi-abcdef1234567890"
TASK = "ЦЕЛЬ-ЗАДАНИЯ: найти настройки и проверить сохранение"


def valid_section(**overrides) -> dict:
    section = {
        "enabled": True,
        "parallel": True,
        "candidate_timeout_seconds": 30,
        "assembler_timeout_seconds": 30,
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
        "assembler": {
            "strategy": "verify",
            "knows_task": True,
            "max_steps": 4,
            "model_route": "nemotron-super-vl-nvidia",
        },
        "confirmation": {"min_evidence_steps": 1},
    }
    section.update(overrides)
    return section


def write_config(path: Path, section) -> Path:
    if section is None:
        path.write_text("owner: x\n", encoding="utf-8")
    else:
        import yaml

        path.write_text(
            yaml.safe_dump({"test_user": {"harness2": section}}, allow_unicode=True),
            encoding="utf-8",
        )
    return path


class FakeDriver(tub.BrowserDriver):
    """Скриптованный потокобезопасный драйвер без Chrome."""

    def __init__(self, log: list | None = None) -> None:
        self.log = log if log is not None else []
        self.lock = threading.Lock()
        self.state = {
            "url": FAIN_URL,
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
            self.state["scroll_y"] = min(
                self.state["scroll_y"] + int(amount), self.state["scroll_max_y"]
            )
        return self._snap()

    def back(self) -> dict:
        with self.lock:
            self.log.append(("back", None))
        return self._snap()

    def screenshot_png(self) -> bytes:
        return b"\x89PNG-fake"

    def close(self) -> None:
        with self.lock:
            self.log.append(("close", None))


class ScriptedModel(tub.DecisionModel):
    def __init__(self, decisions: list, finalize_result: str = "") -> None:
        super().__init__()
        self.decisions = list(decisions)
        self.finalize_result = finalize_result
        self.finalize_prompts: list[str] = []

    def decide(self, observation, screenshot_png) -> str:
        item = self.decisions.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, str) else json.dumps(item)

    def finalize(self, prompt: str) -> str:
        self.finalize_prompts.append(prompt)
        if isinstance(self.finalize_result, Exception):
            raise self.finalize_result
        return self.finalize_result


class ParseSectionTest(unittest.TestCase):
    def _parse(self, section) -> tus.SchemeConfig:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(Path(tmp) / "fah.config.yml", section)
            config = tus.load_config(path, env={})
        assert config is not None
        return config

    def test_real_repo_config_parses_enabled(self) -> None:
        # Схема A/B/C включена в fah.config.yml по умолчанию: daily
        # browser-probe идёт A/B/C, opt-out — конфиг/ env TEST_USER_SCHEME=0.
        config = tus.load_config(env={})
        self.assertIsNotNone(config)
        self.assertTrue(config.enabled)
        self.assertEqual([c.name for c in config.candidates], ["A", "B"])
        self.assertEqual([c.strategy for c in config.candidates], ["explore", "goal"])
        self.assertFalse(config.candidates[0].knows_task)
        self.assertTrue(config.candidates[1].knows_task)
        # Модели маршрутов резолвятся из model_chain*.json.
        self.assertTrue(tus.resolve_model_route(config.candidates[0].model_route))

    def test_empty_env_var_means_not_set_config_wins(self) -> None:
        # Workflow передаёт TEST_USER_SCHEME: ${{ vars.TEST_USER_SCHEME }}:
        # пустая/пробельная переменная (var не задана) не должен перебивать
        # enabled=true из конфига; непустой мусор — fail-closed.
        with mock.patch.dict(os.environ, {"TEST_USER_SCHEME": ""}):
            config = tus.load_config()
        self.assertIsNotNone(config)
        self.assertTrue(config.enabled)
        for empty in ("", "   ", "\t"):
            with self.subTest(empty=empty), tempfile.TemporaryDirectory() as tmp:
                path = write_config(Path(tmp) / "fah.config.yml", valid_section(enabled=True))
                config = tus.load_config(path, env={"TEST_USER_SCHEME": empty})
                assert config is not None
                self.assertTrue(config.enabled)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(Path(tmp) / "fah.config.yml", valid_section(enabled=True))
            config = tus.load_config(path, env={"TEST_USER_SCHEME": " 0 "})
            assert config is not None
            self.assertFalse(config.enabled)  # явный opt-out перебивает конфиг
            with self.assertRaises(tus.SchemeError):
                tus.load_config(path, env={"TEST_USER_SCHEME": "maybe"})

    def test_missing_section_means_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(Path(tmp) / "fah.config.yml", None)
            self.assertIsNone(tus.load_config(path, env={}))

    def test_valid_section(self) -> None:
        config = self._parse(valid_section())
        self.assertTrue(config.enabled)
        self.assertTrue(config.parallel)
        self.assertEqual(config.confirmation.min_evidence_steps, 1)

    def test_garbage_sections_fail_closed(self) -> None:
        bad_cases = [
            "not-a-mapping",
            {"enabled": "yes"},  # не bool
            valid_section(parallel="true"),
            valid_section(candidate_timeout_seconds=0),
            valid_section(assembler_timeout_seconds=-1),
            valid_section(unknown_key=1),
            valid_section(candidates=[]),
            valid_section(candidates=valid_section()["candidates"][:1]),
            valid_section(
                candidates=[
                    {**valid_section()["candidates"][0], "strategy": "explore", "knows_task": True},
                    valid_section()["candidates"][1],
                ]
            ),
            valid_section(
                candidates=[
                    {**valid_section()["candidates"][0], "max_steps": 1},
                    valid_section()["candidates"][1],
                ]
            ),
            valid_section(
                candidates=[
                    {**valid_section()["candidates"][0], "max_steps": True},
                    valid_section()["candidates"][1],
                ]
            ),
            valid_section(
                candidates=[
                    valid_section()["candidates"][0],
                    {**valid_section()["candidates"][1], "strategy": "explore", "knows_task": False},
                ]
            ),
            valid_section(
                candidates=[
                    {**valid_section()["candidates"][0], "name": "C"},
                    valid_section()["candidates"][1],
                ]
            ),
            valid_section(
                assembler={
                    "strategy": "explore",
                    "knows_task": True,
                    "max_steps": 4,
                    "model_route": "nemotron-super-vl-nvidia",
                }
            ),
            valid_section(assembler={**valid_section()["assembler"], "knows_task": False}),
            valid_section(confirmation={"min_evidence_steps": -1}),
            valid_section(confirmation={}),
        ]
        for section in bad_cases:
            with self.subTest(section=section):
                with self.assertRaises(tus.SchemeError) as ctx:
                    self._parse(section)
                self.assertEqual(ctx.exception.source, "config")

    def test_broken_yaml_and_missing_file_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "fah.config.yml"
            broken.write_text("test_user: [unclosed\n", encoding="utf-8")
            with self.assertRaises(tus.SchemeError):
                tus.load_config(broken, env={})
            with self.assertRaises(tus.SchemeError):
                tus.load_config(Path(tmp) / "absent.yml", env={})

    def test_env_overrides_and_garbage_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(Path(tmp) / "fah.config.yml", valid_section(enabled=False))
            config = tus.load_config(
                path,
                env={
                    "TEST_USER_SCHEME": "1",
                    "TEST_USER_SCHEME_PARALLEL": "false",
                    "TEST_USER_SCHEME_MAX_STEPS": "5",
                    "TEST_USER_SCHEME_ASSEMBLER_MAX_STEPS": "6",
                    "TEST_USER_SCHEME_MIN_EVIDENCE_STEPS": "2",
                    "TEST_USER_SCHEME_CANDIDATE_TIMEOUT_SECONDS": "12.5",
                    "TEST_USER_SCHEME_ASSEMBLER_TIMEOUT_SECONDS": "9",
                },
            )
            assert config is not None
            self.assertTrue(config.enabled)
            self.assertFalse(config.parallel)
            self.assertEqual([c.max_steps for c in config.candidates], [5, 5])
            self.assertEqual(config.assembler.max_steps, 6)
            self.assertEqual(config.confirmation.min_evidence_steps, 2)
            self.assertEqual(config.candidate_timeout_seconds, 12.5)
            self.assertEqual(config.assembler_timeout_seconds, 9.0)
            for env in (
                {"TEST_USER_SCHEME": "maybe"},
                {"TEST_USER_SCHEME_PARALLEL": "2"},
                {"TEST_USER_SCHEME_MAX_STEPS": "abc"},
                {"TEST_USER_SCHEME_MAX_STEPS": "1"},
                {"TEST_USER_SCHEME_CANDIDATE_TIMEOUT_SECONDS": "0"},
                {"TEST_USER_SCHEME_MIN_EVIDENCE_STEPS": "-3"},
                {"TEST_USER_SCHEME": "1", "TEST_USER_SCHEME_CONFIG": path},
            ):
                with self.subTest(env=env):
                    # последний кейс: enabled=1 при отсутствующей секции в файле
                    if "TEST_USER_SCHEME_CONFIG" in env:
                        empty = write_config(Path(tmp) / "empty.yml", None)
                        env = {"TEST_USER_SCHEME": "1"}
                        with self.assertRaises(tus.SchemeError):
                            tus.load_config(empty, env=env)
                        continue
                    with self.assertRaises(tus.SchemeError):
                        tus.load_config(path, env=env)

    def test_unknown_model_route_fails_closed(self) -> None:
        with self.assertRaises(tus.SchemeError) as ctx:
            tus.resolve_model_route("no-such-route")
        self.assertEqual(ctx.exception.source, "config")


class PromptVariantTest(unittest.TestCase):
    OBS = {
        "url": FAIN_URL,
        "title": "Fain",
        "scroll_y": 0,
        "scroll_max_y": 100,
        "elements": [{"tag": "a", "text": "Settings", "href": SETTINGS_URL}],
        "digest": "feed",
    }

    def test_explore_prompt_has_no_task_text(self) -> None:
        prompt = tub.decision_prompt(
            self.OBS, [FAIN_URL], strategy="explore", task_text=TASK
        )
        self.assertNotIn(TASK, prompt)
        self.assertNotIn("ЦЕЛЬ-ЗАДАНИЯ", prompt)
        self.assertIn("свободное исследование", prompt)
        # Инструкция про свободное исследование, а не goal-режим.
        self.assertNotIn("Начальное задание пользователя", prompt)

    def test_goal_prompt_includes_task(self) -> None:
        prompt = tub.decision_prompt(self.OBS, [FAIN_URL], strategy="goal", task_text=TASK)
        self.assertIn(TASK, prompt)
        self.assertIn("Начальное задание пользователя", prompt)
        self.assertNotIn("свободное исследование", prompt)

    def test_verify_prompt_includes_task_and_candidate_context(self) -> None:
        context = "Кандидат A: ...\nКандидат B: ..."
        prompt = tub.decision_prompt(
            self.OBS, [FAIN_URL], strategy="verify", task_text=TASK, context=context
        )
        self.assertIn(TASK, prompt)
        self.assertIn(context, prompt)
        self.assertIn("проверка спорных мест", prompt)

    def test_default_prompt_is_unchanged(self) -> None:
        prompt = tub.decision_prompt(self.OBS, [FAIN_URL])
        self.assertNotIn("свободное исследование", prompt)
        self.assertNotIn("Начальное задание пользователя", prompt)
        self.assertNotIn("проверка спорных мест", prompt)
        self.assertEqual(
            prompt, tub.decision_prompt(self.OBS, [FAIN_URL], strategy="default")
        )
        with self.assertRaises(tub.BrowserUserError):
            tub.decision_prompt(self.OBS, [FAIN_URL], strategy="nope")

    def test_nvidia_model_sends_right_prompt_per_variant(self) -> None:
        captured: list[dict] = []

        class Resp:
            def read(self, amt=-1):
                return json.dumps(
                    {
                        "choices": [
                            {"message": {"content": '{"action":"stop"}'}, "finish_reason": "stop"}
                        ]
                    }
                ).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_urlopen(req, timeout=120):
            captured.append(json.loads(req.data.decode("utf-8")))
            return Resp()

        with mock.patch.object(tub.urllib.request, "urlopen", fake_urlopen):
            a_model = tub.NvidiaDecisionModel(
                "k" * 20, stream=False, prompt_strategy="explore", task_text=TASK
            )
            a_model.decide(self.OBS, None)
            b_model = tub.NvidiaDecisionModel(
                "k" * 20, stream=False, prompt_strategy="goal", task_text=TASK
            )
            b_model.decide(self.OBS, None)
        a_prompt = captured[0]["messages"][0]["content"][0]["text"]
        b_prompt = captured[1]["messages"][0]["content"][0]["text"]
        self.assertNotIn(TASK, a_prompt)
        self.assertIn(TASK, b_prompt)


class VerdictParsingTest(unittest.TestCase):
    def test_valid_json_wrapped_in_prose(self) -> None:
        parsed = tus.parse_assembler_verdict(
            'итог:\n```json\n{"confirmed": ["a"], "unconfirmed": ["b"], "rationale": "r"}\n```'
        )
        self.assertEqual(parsed["confirmed"], ["a"])
        self.assertEqual(parsed["unconfirmed"], ["b"])
        self.assertEqual(parsed["rationale"], "r")

    def test_fail_closed_garbage(self) -> None:
        for raw in (
            "",
            "   ",
            "не json вовсе",
            "[]",
            json.dumps({"confirmed": ["a"], "unconfirmed": ["b"]}),  # нет rationale
            json.dumps({"confirmed": "a", "unconfirmed": [], "rationale": ""}),
            json.dumps({"confirmed": ["a"], "unconfirmed": None, "rationale": ""}),
            json.dumps({"confirmed": ["a"], "unconfirmed": [], "rationale": 5}),
            json.dumps({"confirmed": [""], "unconfirmed": [], "rationale": ""}),
            json.dumps({"confirmed": [123], "unconfirmed": [], "rationale": ""}),
            json.dumps({"confirmed": ["a", "a"], "unconfirmed": [], "rationale": ""}),
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(tus.SchemeError) as ctx:
                    tus.parse_assembler_verdict(raw)
                self.assertEqual(ctx.exception.error_class, "model")

    def test_disputed_item_is_not_confirmed(self) -> None:
        parsed = tus.parse_assembler_verdict(
            json.dumps(
                {
                    "confirmed": ["спорный", "твёрдый"],
                    "unconfirmed": ["спорный", "слух"],
                    "rationale": "r",
                }
            )
        )
        self.assertEqual(parsed["confirmed"], ["твёрдый"])
        self.assertIn("спорный", parsed["unconfirmed"])

    def test_threshold_demotes_confirmed_to_unconfirmed(self) -> None:
        parsed = {"confirmed": ["a"], "unconfirmed": ["b"], "rationale": "r"}
        demoted = tus.apply_confirmation_rules(
            parsed, evidence_steps=1, confirmation=tus.ConfirmationConfig(min_evidence_steps=2)
        )
        self.assertEqual(demoted["confirmed"], [])
        self.assertEqual(demoted["unconfirmed"], ["b", "a"])
        self.assertEqual(demoted["demoted"], ["a"])
        kept = tus.apply_confirmation_rules(
            parsed, evidence_steps=2, confirmation=tus.ConfirmationConfig(min_evidence_steps=2)
        )
        self.assertEqual(kept["confirmed"], ["a"])
        self.assertEqual(kept["demoted"], [])


class SchemeOrchestrationTest(unittest.TestCase):
    def _run_scheme(self, *, finalize_result: str | None = None, min_evidence: int = 1,
                    parallel: bool = True, task: str | None = TASK,
                    c_decisions=None, a_decisions=None, b_decisions=None,
                    driver_factory=None, b_max_steps=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name)
        section = valid_section(parallel=parallel)
        if b_max_steps is not None:
            section["candidates"][1]["max_steps"] = b_max_steps
        section["confirmation"] = {"min_evidence_steps": min_evidence}
        config = tus.parse_section(section)
        if finalize_result is None:
            finalize_result = json.dumps(
                {
                    "confirmed": ["кнопка Settings открывает настройки"],
                    "unconfirmed": ["сохранение не проверено"],
                    "rationale": "проверено кликом в сеансе C",
                }
            )
        specs: list[tus.ModelSpec] = []
        models: dict[str, ScriptedModel] = {}
        scripts = {
            "A": a_decisions
            or [
                {"action": "scroll", "target": "200", "reason": f"листаю, {SECRET} тут ни при чём"},
                {"action": "stop", "reason": "A: кнопка Settings выглядит подозрительно"},
            ],
            "B": b_decisions
            or [
                {"action": "click", "target": "text=Settings", "reason": "иду к цели задания"},
                {"action": "stop", "reason": "B: настройки открылись"},
            ],
            "C": c_decisions
            or [
                {"action": "click", "target": "text=Settings", "reason": "проверяю клик"},
                {"action": "stop", "reason": "C: подтверждено"},
            ],
        }
        factory_lock = threading.Lock()

        def model_factory(spec: tus.ModelSpec) -> ScriptedModel:
            with factory_lock:
                specs.append(spec)
                model = ScriptedModel(
                    scripts[spec.role], finalize_result if spec.role == "C" else ""
                )
                models[spec.role] = model
                return model

        logs: dict[str, list] = {}

        def make_driver():
            # Каждый сеанс — свой драйвер; роль определяется порядком вызовов
            # фабрики моделей (A/B параллельно, C — последним), поэтому
            # лог драйвера общий, а принадлежность проверяем по вызовам.
            drv = FakeDriver(logs.setdefault("all", []))
            return drv

        report = tus.run_scheme(
            live_url=FAIN_URL,
            allowed_prefixes=[FAIN_URL],
            task_text=task,
            config=config,
            out_dir=out_dir,
            driver_factory=driver_factory or make_driver,
            model_factory=model_factory,
        )
        return out_dir, report, specs, models, logs

    def test_full_abc_scheme(self) -> None:
        out_dir, report, specs, models, logs = self._run_scheme()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["stopped_reason"], "completed")
        by_role = {spec.role: spec for spec in specs}
        self.assertEqual(set(by_role), {"A", "B", "C"})
        # A — голый: задание НЕ передаётся, стратегия explore.
        self.assertIsNone(by_role["A"].task_text)
        self.assertEqual(by_role["A"].strategy, "explore")
        self.assertFalse(by_role["A"].knows_task)
        # B — знает задание: стратегия goal + task_text.
        self.assertEqual(by_role["B"].strategy, "goal")
        self.assertTrue(by_role["B"].knows_task)
        self.assertEqual(by_role["B"].task_text, TASK)
        # C — ассемблер: своя сессия, знает задание и получает сводки A и B.
        self.assertEqual(by_role["C"].strategy, "verify")
        self.assertEqual(by_role["C"].task_text, TASK)
        self.assertIn("Кандидат A", by_role["C"].context)
        self.assertIn("Кандидат B", by_role["C"].context)
        self.assertIn("A: кнопка Settings выглядит подозрительно", by_role["C"].context)
        self.assertIn("B: настройки открылись", by_role["C"].context)
        # C провёл свой браузерный сеанс и свой финальный вызов модели.
        self.assertEqual(len(models["C"].finalize_prompts), 1)
        finalize_prompt = models["C"].finalize_prompts[0]
        self.assertIn(TASK, finalize_prompt)
        self.assertIn("Сводка сеанса A", finalize_prompt)
        self.assertIn("Сводка сеанса B", finalize_prompt)
        self.assertIn("Сводка ТВОЕГО сеанса проверки C", finalize_prompt)
        self.assertIn("A: кнопка Settings выглядит подозрительно", finalize_prompt)
        self.assertIn("B: настройки открылись", finalize_prompt)
        # Подтверждённое — в результаты, остальное — unconfirmed.
        self.assertEqual(report["confirmed"], ["кнопка Settings открывает настройки"])
        self.assertEqual(report["unconfirmed"], ["сохранение не проверено"])
        self.assertEqual(len(report["findings"]), 1)
        finding = report["findings"][0]
        self.assertEqual(finding["text"], "кнопка Settings открывает настройки")
        self.assertEqual(finding["status"], "confirmed")
        self.assertEqual(finding["kind"], "broken")
        # Артефакты каждого сеанса и сводка схемы на диске.
        for role in ("A", "B", "C"):
            base = out_dir / "harness2" / role
            self.assertTrue((base / tub.MANIFEST_NAME).is_file(), role)
            self.assertTrue((base / tub.TRACE_NAME).is_file(), role)
            manifest = json.loads((base / tub.MANIFEST_NAME).read_text(encoding="utf-8"))
            self.assertTrue(manifest["ok"], role)
            self.assertGreaterEqual(manifest["steps"], 2, role)
        scheme_report = json.loads(
            (out_dir / "harness2" / "scheme-report.json").read_text(encoding="utf-8")
        )
        self.assertTrue(scheme_report["ok"])
        self.assertEqual(scheme_report["schema"], tus.SCHEME_SCHEMA)
        self.assertEqual(scheme_report["candidates"]["A"]["strategy"], "explore")
        self.assertEqual(scheme_report["candidates"]["B"]["strategy"], "goal")
        self.assertTrue(scheme_report["assembler"]["ok"])
        self.assertEqual(scheme_report["assembler"]["out_dir"], "harness2/C")
        self.assertEqual(scheme_report["config"]["candidates"][0]["strategy"], "explore")
        self.assertGreaterEqual(scheme_report["assembler"]["evidence_steps"], 1)
        findings_artifact = json.loads(
            (out_dir / tus.FINDINGS_NAME).read_text(encoding="utf-8")
        )
        self.assertEqual(len(findings_artifact["findings"]), 1)
        self.assertEqual(findings_artifact["counts"]["mismatches"], 1)
        self.assertEqual(findings_artifact["counts"]["unverified"], 1)
        # C реально прошёл свой браузерный цикл (goto + click + stop).
        c_trace = [
            json.loads(line)
            for line in (out_dir / "harness2" / "C" / tub.TRACE_NAME)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(
            [(r["step"], r["action"]) for r in c_trace],
            [(0, "goto"), (1, "click"), (2, "stop")],
        )
        # Секреты не попали в артефакты схемы.
        for path in (out_dir / "harness2").rglob("*"):
            if path.is_file() and path.suffix in (".json", ".jsonl"):
                self.assertNotIn(SECRET, path.read_text(encoding="utf-8"), str(path))

    def test_parallel_when_enabled_and_deterministic_order(self) -> None:
        """A и B стартуют до завершения друг друга; отчёт всегда A, B."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name)
        config = tus.parse_section(valid_section(parallel=True))
        both_started = threading.Barrier(2, timeout=5)
        order: list[str] = []
        order_lock = threading.Lock()

        def driver_factory():
            return FakeDriver()

        class BarrierModel(ScriptedModel):
            def decide(self, observation, screenshot_png) -> str:
                if self.role == "A" and len(self.decisions) == 2:
                    both_started.wait()  # упадёт по таймауту, если A/B не параллельны
                return super().decide(observation, screenshot_png)

            def __init__(self, role, decisions, finalize_result=""):
                super().__init__(decisions, finalize_result)
                self.role = role
                self.finalize_result = finalize_result

        scripts = {
            "A": [
                {"action": "scroll", "target": "10", "reason": "a"},
                {"action": "stop", "reason": "A done"},
            ],
            "B": [
                {"action": "scroll", "target": "10", "reason": "b"},
                {"action": "stop", "reason": "B done"},
            ],
            "C": [
                {"action": "scroll", "target": "10", "reason": "c"},
                {"action": "stop", "reason": "C done"},
            ],
        }

        def model_factory(spec: tus.ModelSpec) -> ScriptedModel:
            with order_lock:
                order.append(spec.role)
            return BarrierModel(
                spec.role,
                scripts[spec.role],
                json.dumps({"confirmed": ["x"], "unconfirmed": [], "rationale": "r"})
                if spec.role == "C"
                else "",
            )

        report = tus.run_scheme(
            live_url=FAIN_URL,
            allowed_prefixes=[FAIN_URL],
            task_text=TASK,
            config=config,
            out_dir=out_dir,
            driver_factory=driver_factory,
            model_factory=model_factory,
        )
        self.assertTrue(report["ok"], report)
        self.assertEqual(list(report["candidates"].keys()), ["A", "B"])
        # C запускается после A и B.
        self.assertEqual(order[-1], "C")

    def test_sequential_when_parallel_disabled(self) -> None:
        out_dir, report, specs, _models, _logs = self._run_scheme(parallel=False)
        self.assertTrue(report["ok"], report)
        self.assertEqual([spec.role for spec in specs], ["A", "B", "C"])

    def test_finalize_garbage_fails_closed(self) -> None:
        out_dir, report, _specs, _models, _logs = self._run_scheme(
            finalize_result="мне всё понравилось, подтверждаю словами"
        )
        self.assertFalse(report["ok"])
        self.assertEqual(report["stopped_reason"], "error")
        self.assertEqual(report["error"]["class"], "model")
        self.assertEqual(report["confirmed"], [])
        self.assertEqual(report["findings"], [])
        saved = json.loads(
            (out_dir / "harness2" / "scheme-report.json").read_text(encoding="utf-8")
        )
        self.assertFalse(saved["ok"])
        self.assertEqual(saved["confirmed"], [])

    def test_threshold_demotes_confirmed(self) -> None:
        out_dir, report, _specs, _models, _logs = self._run_scheme(min_evidence=99)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["confirmed"], [])
        self.assertEqual(report["findings"], [])
        self.assertIn("кнопка Settings открывает настройки", report["unconfirmed"])
        self.assertIn("кнопка Settings открывает настройки", report["demoted"])

    def test_candidate_failure_still_runs_survivor_and_assembler(self) -> None:
        # B падает (дисквалифицирующее действие) — A выживает, C всё равно
        # получает сводки (B с ошибкой) и выносит итог.
        out_dir, report, _specs, _models, _logs = self._run_scheme(
            b_decisions=[{"action": "submit", "target": "form#pay"}]
        )
        self.assertTrue(report["ok"], report)
        self.assertFalse(report["candidates"]["B"]["ok"])
        self.assertTrue(report["candidates"]["A"]["ok"])
        self.assertTrue(report["assembler"]["ok"])

    def test_both_candidates_fail_fails_closed_without_assembler(self) -> None:
        out_dir, report, specs, _models, _logs = self._run_scheme(
            a_decisions=[{"action": "submit", "target": "x"}],
            b_decisions=[{"action": "submit", "target": "y"}],
        )
        self.assertFalse(report["ok"])
        self.assertEqual(report["stopped_reason"], "error")
        self.assertEqual(report["confirmed"], [])
        self.assertNotIn("C", [spec.role for spec in specs])
        self.assertIsNone(report["assembler"])

    def test_b_policy_blocked_goto_does_not_fail_candidate_or_report(self) -> None:
        # B пытается goto вне allowlist (/harness-fain/ при allowlist /fain/):
        # шаг — error в трассе, сессия жива, B ok, отчёт completed (не partial).
        off_url = "https://free-autonomy-harness.github.io/harness-fain/"
        out_dir, report, _specs, _models, _logs = self._run_scheme(
            b_decisions=[
                {"action": "goto", "target": off_url, "reason": "иду на live URL"},
                {"action": "click", "target": "text=Settings", "reason": "иду к цели задания"},
                {"action": "stop", "reason": "B: настройки открылись"},
            ]
        )
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["stopped_reason"], "completed")
        # Прежний ok-путь B не изменился: 1:1 шаги (goto старт + 3 решения).
        self.assertTrue(report["candidates"]["B"]["ok"])
        self.assertEqual(report["candidates"]["B"]["stopped_reason"], "model_stop")
        self.assertEqual(report["candidates"]["B"]["steps"], 4)
        self.assertIn("B: настройки открылись", report["rationale"] + json.dumps(
            _models["C"].finalize_prompts, ensure_ascii=False
        ))
        b_trace = [
            json.loads(line)
            for line in (out_dir / "harness2" / "B" / tub.TRACE_NAME)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(
            [(r["step"], r["action"], r["result"]) for r in b_trace],
            [
                (0, "goto", "ok"),
                (1, "goto", "error"),
                (2, "click", "ok"),
                (3, "stop", "ok"),
            ],
        )
        self.assertEqual(b_trace[1]["error"]["source"], "policy")
        self.assertIn("outside allowlist", b_trace[1]["error"]["message"])

    def test_b_repeated_policy_violations_graceful_stop_keeps_report_ok(self) -> None:
        limit = tub.MAX_CONSECUTIVE_POLICY_ERRORS
        decisions = [{"action": "scroll", "target": "200", "reason": "осмотрел"}]
        decisions += [{"action": "goto", "target": "https://evil.example/x"}] * (limit + 3)
        out_dir, report, _specs, _models, _logs = self._run_scheme(
            b_decisions=decisions + [{"action": "stop", "reason": "не должно дойти"}],
            b_max_steps=2 + limit + 2,
        )
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["stopped_reason"], "completed")
        b_entry = report["candidates"]["B"]
        self.assertTrue(b_entry["ok"])
        self.assertEqual(b_entry["stopped_reason"], "policy_stop")
        self.assertEqual(b_entry["steps"], 2 + limit)
        self.assertEqual(b_entry["evidence_steps"], 1)
        b_trace = [
            json.loads(line)
            for line in (out_dir / "harness2" / "B" / tub.TRACE_NAME)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual(
            sum(1 for r in b_trace if r.get("result") == "error"), limit
        )

    def test_goal_without_task_is_config_error(self) -> None:
        out_dir, report, specs, _models, _logs = self._run_scheme(task=None)
        self.assertFalse(report["ok"])
        self.assertEqual(report["error"]["source"], "config")
        self.assertEqual(specs, [])
        self.assertFalse((out_dir / "harness2" / "A").exists())

    def test_browser_unavailable_is_explicit_skip(self) -> None:
        def no_browser():
            raise tub.BrowserUnavailable("browser runtime unavailable: chromium is not installed")

        out_dir, report, _specs, _models, _logs = self._run_scheme(driver_factory=no_browser)
        self.assertTrue(report["ok"])
        self.assertTrue(report["skipped"])
        self.assertEqual(report["stopped_reason"], "skipped")
        self.assertIn("chromium is not installed", report["skip_reason"])
        self.assertEqual(report["confirmed"], [])


class CliSchemeHookTest(unittest.TestCase):
    """CLI test_user_browser.py: схема по конфигу, disabled = старый путь."""

    def test_disabled_scheme_keeps_old_single_session_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            cfg = write_config(Path(tmp) / "fah.config.yml", valid_section(enabled=False))
            stdout = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"TEST_USER_SCHEME_CONFIG": str(cfg)}, clear=False),
                mock.patch.object(tub, "PlaywrightDriver", return_value=FakeDriver()),
                mock.patch.object(
                    tub,
                    "NvidiaDecisionModel",
                    return_value=ScriptedModel(
                        [{"action": "scroll", "target": "10", "reason": "x"},
                         {"action": "stop", "reason": "done"}]
                    ),
                ),
                contextlib.redirect_stdout(stdout),
            ):
                os.environ.pop("TEST_USER_SCHEME", None)
                rc = tub.main(["--live-url", FAIN_URL, "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            summary = json.loads(stdout.getvalue().strip().splitlines()[-1])
            self.assertNotIn("scheme", summary)
            self.assertTrue((out_dir / tub.MANIFEST_NAME).is_file())
            self.assertTrue((out_dir / tub.TRACE_NAME).is_file())
            self.assertFalse((out_dir / "harness2").exists())

    def test_garbage_config_is_fail_closed_in_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            cfg = write_config(Path(tmp) / "fah.config.yml", valid_section(enabled="yes"))
            stderr = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"TEST_USER_SCHEME_CONFIG": str(cfg)}, clear=False),
                contextlib.redirect_stderr(stderr),
            ):
                os.environ.pop("TEST_USER_SCHEME", None)
                rc = tub.main(["--live-url", FAIN_URL, "--out-dir", str(out_dir)])
            self.assertEqual(rc, 2)
            manifest = json.loads(
                (out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8")
            )
            self.assertFalse(manifest["ok"])
            self.assertEqual(manifest["error"]["source"], "config")

    def test_enabled_scheme_runs_via_cli_with_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            cfg = write_config(Path(tmp) / "fah.config.yml", valid_section(enabled=True))
            scripts = {
                "explore": [
                    {"action": "scroll", "target": "10", "reason": "free look"},
                    {"action": "stop", "reason": "A: look ok"},
                ],
                "goal": [
                    {"action": "click", "target": "text=Settings", "reason": "goal step"},
                    {"action": "stop", "reason": "B: reached settings"},
                ],
                "verify": [
                    {"action": "click", "target": "text=Settings", "reason": "verify click"},
                    {"action": "stop", "reason": "C: confirmed"},
                ],
            }
            by_strategy: dict[str, list] = {k: list(v) for k, v in scripts.items()}
            created: list[tuple[str, dict]] = []

            def fake_model(api_key, *, model, timeout, stream, allowed_prefixes,
                           prompt_strategy="default", task_text=None, context=""):
                created.append(
                    (
                        prompt_strategy,
                        {"model": model, "task_text": task_text, "context": context},
                    )
                )
                return ScriptedModel(
                    by_strategy[prompt_strategy],
                    json.dumps(
                        {"confirmed": ["Settings работает"], "unconfirmed": [], "rationale": "ok"}
                    )
                    if prompt_strategy == "verify"
                    else "",
                )

            stdout = io.StringIO()
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "TEST_USER_SCHEME_CONFIG": str(cfg),
                        "TEST_USER_SCHEME": "1",
                        "TEST_USER_TASK": TASK,
                        "NVIDIA_API_KEY": SECRET,
                    },
                    clear=False,
                ),
                mock.patch.object(tub, "PlaywrightDriver", side_effect=lambda: FakeDriver()),
                mock.patch.object(tub, "NvidiaDecisionModel", side_effect=fake_model),
                contextlib.redirect_stdout(stdout),
            ):
                rc = tub.main(["--live-url", FAIN_URL, "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0, stdout.getvalue())
            summary = json.loads(stdout.getvalue().strip().splitlines()[-1])
            self.assertEqual(summary["scheme"], "harness2")
            self.assertEqual(summary["confirmed"], 1)
            strategies = [item[0] for item in created]
            self.assertEqual(sorted(strategies), ["explore", "goal", "verify"])
            explore_kwargs = next(kw for s, kw in created if s == "explore")
            goal_kwargs = next(kw for s, kw in created if s == "goal")
            verify_kwargs = next(kw for s, kw in created if s == "verify")
            self.assertIsNone(explore_kwargs["task_text"])
            self.assertEqual(goal_kwargs["task_text"], TASK)
            self.assertEqual(verify_kwargs["task_text"], TASK)
            self.assertIn("Кандидат A", verify_kwargs["context"])
            self.assertEqual(explore_kwargs["model"], "nvidia/nemotron-3-ultra-550b-a55b")
            # В артефактах схемы нет секрета.
            for path in out_dir.rglob("*"):
                if path.is_file() and path.suffix in (".json", ".jsonl"):
                    self.assertNotIn(SECRET, path.read_text(encoding="utf-8"), str(path))

    def test_enabled_scheme_uses_allow_prefix_from_cli(self) -> None:
        # Ревью #122: --allow-prefix (base-путь live_url проекта) должен
        # доходить и до кандидатов A/B, и до ассемблера C, а не только в
        # одиночный сеанс.
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            cfg = write_config(Path(tmp) / "fah.config.yml", valid_section(enabled=True))
            prefix = "https://host.example/fah-console/"
            seen_prefixes: list[list[str]] = []

            def fake_model(api_key, *, model, timeout, stream, allowed_prefixes,
                           prompt_strategy="default", task_text=None, context=""):
                seen_prefixes.append(list(allowed_prefixes))
                decisions = {
                    "explore": [{"action": "stop", "reason": "A ok"}],
                    "goal": [{"action": "stop", "reason": "B ok"}],
                    "verify": [{"action": "stop", "reason": "C ok"}],
                }[prompt_strategy]
                final = (
                    json.dumps({"confirmed": [], "unconfirmed": [], "rationale": "ok"})
                    if prompt_strategy == "verify"
                    else ""
                )
                return ScriptedModel(decisions, final)

            stdout = io.StringIO()
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "TEST_USER_SCHEME_CONFIG": str(cfg),
                        "TEST_USER_SCHEME": "1",
                        "TEST_USER_TASK": TASK,
                        "NVIDIA_API_KEY": SECRET,
                    },
                    clear=False,
                ),
                mock.patch.object(tub, "PlaywrightDriver", side_effect=lambda: FakeDriver()),
                mock.patch.object(tub, "NvidiaDecisionModel", side_effect=fake_model),
                contextlib.redirect_stdout(stdout),
            ):
                rc = tub.main(
                    [
                        "--live-url",
                        prefix + "index.html",
                        "--allow-prefix",
                        prefix,
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0, stdout.getvalue())
            self.assertEqual(len(seen_prefixes), 3)
            for prefixes in seen_prefixes:
                self.assertEqual(prefixes, [prefix])
            for role in ("A", "B", "C"):
                manifest = json.loads(
                    (out_dir / "harness2" / role / tub.MANIFEST_NAME).read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(manifest["allowed_url_prefixes"], [prefix], role)

    def test_cli_uses_repo_config_scheme_by_default(self) -> None:
        """Daily: env var пустая, конфиг репо enabled=true → CLI идёт A/B/C."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            strategies: list[str] = []

            def fake_model(api_key, *, model, timeout, stream, allowed_prefixes,
                           prompt_strategy="default", task_text=None, context=""):
                strategies.append(prompt_strategy)
                decisions = {
                    "explore": [{"action": "stop", "reason": "A ok"}],
                    "goal": [{"action": "stop", "reason": "B ok"}],
                    "verify": [{"action": "stop", "reason": "C ok"}],
                }[prompt_strategy]
                final = (
                    json.dumps({"confirmed": [], "unconfirmed": [], "rationale": "ok"})
                    if prompt_strategy == "verify"
                    else ""
                )
                return ScriptedModel(decisions, final)

            stdout = io.StringIO()
            env = os.environ.copy()
            env.pop("TEST_USER_SCHEME_CONFIG", None)
            env.pop("TEST_USER_SCHEME", None)
            env.pop("TEST_USER_TASK", None)
            env["NVIDIA_API_KEY"] = SECRET
            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch.object(tub, "PlaywrightDriver", side_effect=lambda: FakeDriver()),
                mock.patch.object(tub, "NvidiaDecisionModel", side_effect=fake_model),
                contextlib.redirect_stdout(stdout),
            ):
                rc = tub.main(
                    [
                        "--live-url",
                        FAIN_URL,
                        "--task-text",
                        TASK,
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0, stdout.getvalue())
            summary = json.loads(stdout.getvalue().strip().splitlines()[-1])
            self.assertEqual(summary["scheme"], "harness2")
            self.assertEqual(sorted(strategies), ["explore", "goal", "verify"])
            self.assertTrue((out_dir / "harness2" / "scheme-report.json").is_file())

    def test_enabled_scheme_without_task_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            cfg = write_config(Path(tmp) / "fah.config.yml", valid_section(enabled=True))
            env = {"TEST_USER_SCHEME_CONFIG": str(cfg), "TEST_USER_SCHEME": "1", "NVIDIA_API_KEY": SECRET}
            stdout = io.StringIO()
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(tub, "PlaywrightDriver", side_effect=lambda: FakeDriver()),
                contextlib.redirect_stdout(stdout),
            ):
                os.environ.pop("TEST_USER_TASK", None)
                rc = tub.main(["--live-url", FAIN_URL, "--out-dir", str(out_dir)])
            self.assertEqual(rc, 2)
            report = json.loads(
                (out_dir / "harness2" / "scheme-report.json").read_text(encoding="utf-8")
            )
            self.assertFalse(report["ok"])
            self.assertEqual(report["error"]["source"], "config")



class SchemeBoundedReadsTest(unittest.TestCase):
    """P3: bounded reads конфига/манифеста/трассы в test_user_scheme.py."""

    def test_limits_aligned_with_gitleaks_meta(self) -> None:
        self.assertEqual(tus.MAX_CONFIG_BYTES, 1024 * 1024)
        self.assertEqual(tus.MAX_JSON_BYTES, 1024 * 1024)
        self.assertEqual(tus.MAX_TRACE_BYTES, 1024 * 1024)

    def test_config_at_limit_passes_and_oversized_fails_closed(self) -> None:
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(Path(tmp) / "fah.config.yml", valid_section())
            text = path.read_text(encoding="utf-8")
            base = tus.load_config(path, env={})
            assert base is not None
            pad = tus.MAX_CONFIG_BYTES - len(text.encode("utf-8"))
            # Точно на лимите: валидный YAML с комментарием-паддингом.
            padded = text + "#" + "x" * (pad - 2) + "\n"
            self.assertEqual(len(padded.encode("utf-8")), tus.MAX_CONFIG_BYTES)
            path.write_text(padded, encoding="utf-8")
            at_limit = tus.load_config(path, env={})
            assert at_limit is not None
            self.assertEqual(at_limit, base)
            # Лимит + 1 байт → прежняя SchemeError source=config.
            path.write_text(padded + " ", encoding="utf-8")
            with self.assertRaises(tus.SchemeError) as ctx:
                tus.load_config(path, env={})
            self.assertEqual(ctx.exception.source, "config")
            self.assertIn("cannot read config", str(ctx.exception))
            # Каталог вместо файла → та же ошибка, не crash.
            with self.assertRaises(tus.SchemeError) as ctx:
                tus.load_config(Path(tmp), env={})
            self.assertEqual(ctx.exception.source, "config")
            self.assertIn("cannot read config", str(ctx.exception))

    def test_config_symlink_still_followed_for_operator_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            real = write_config(Path(tmp) / "real.yml", valid_section())
            link = Path(tmp) / "fah.config.yml"
            link.symlink_to(real)
            config = tus.load_config(link, env={})
            assert config is not None
            self.assertTrue(config.enabled)

    def test_summarize_session_normal_and_at_limit(self) -> None:
        manifest = {"ok": True, "stopped_reason": "model_stop", "steps": 2}
        trace = (
            json.dumps({"step": 0, "action": "goto", "target": FAIN_URL}) + "\n"
            + json.dumps({"step": 1, "action": "stop", "reason": "done"}) + "\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / tub.MANIFEST_NAME).write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            (out_dir / tub.TRACE_NAME).write_text(trace, encoding="utf-8")
            summary = tus.summarize_session(out_dir)
            self.assertTrue(summary["ok"])
            self.assertEqual([e["action"] for e in summary["events"]], ["goto", "stop"])
            self.assertEqual(summary["steps"], 2)
            # Ровно на лимитах — байт-в-байт тот же результат.
            with mock.patch.object(
                tus, "MAX_JSON_BYTES", len(json.dumps(manifest).encode("utf-8"))
            ), mock.patch.object(tus, "MAX_TRACE_BYTES", len(trace.encode("utf-8"))):
                self.assertEqual(tus.summarize_session(out_dir), summary)

    def test_summarize_session_oversized_falls_back(self) -> None:
        manifest = {"ok": True, "stopped_reason": "model_stop", "steps": 2}
        trace = json.dumps({"step": 0, "action": "goto", "target": FAIN_URL}) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / tub.MANIFEST_NAME).write_text(
                json.dumps(manifest) + " " * 512, encoding="utf-8"
            )
            (out_dir / tub.TRACE_NAME).write_text(trace + " " * 1024, encoding="utf-8")
            with mock.patch.object(tus, "MAX_JSON_BYTES", 64), mock.patch.object(
                tus, "MAX_TRACE_BYTES", 64
            ):
                summary = tus.summarize_session(out_dir)
            self.assertFalse(summary["ok"])  # oversize manifest → {}
            self.assertEqual(summary["events"], [])  # oversize trace → []
            self.assertEqual(summary["stopped_reason"], "unknown")

    def test_summarize_session_symlink_not_followed(self) -> None:
        manifest = {"ok": True, "stopped_reason": "model_stop", "steps": 3}
        trace = json.dumps({"step": 0, "action": "goto", "target": FAIN_URL}) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            victim = Path(tmp) / "victim.json"
            victim.write_text(json.dumps(manifest), encoding="utf-8")
            victim_trace = Path(tmp) / "victim.jsonl"
            victim_trace.write_text(trace, encoding="utf-8")
            (out_dir / tub.MANIFEST_NAME).symlink_to(victim)
            (out_dir / tub.TRACE_NAME).symlink_to(victim_trace)
            summary = tus.summarize_session(out_dir)
            self.assertFalse(summary["ok"])
            self.assertEqual(summary["steps"], 0)
            self.assertEqual(summary["events"], [])
            self.assertEqual(summary["stopped_reason"], "unknown")


if __name__ == "__main__":
    unittest.main()
