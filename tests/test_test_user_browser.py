"""T39: browser-driven multi-step test-user — мок-драйвер, без реального Chrome.

Покрытие: полный цикл click→scroll→back→stop (каждый шаг — trace+screenshot),
fail-closed на неизвестном действии/чужом URL/credential-селекторе, машинная
таксономия ошибок (transport/model/non_stream/action), redaction, bounded loop,
отсутствие browser runtime, интеграция с workflow (browser-шаги по умолчанию,
opt-out browser_steps: false, allowlist из live_url проекта).
"""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import re
import sys
import types
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import test_user_browser as tub  # noqa: E402

FAIN_URL = "https://free-autonomy-harness.github.io/fain/"
SETTINGS_URL = FAIN_URL + "settings.html"
OFF_URL = "https://evil.example/page"
SECRET = "nvapi-abcdef1234567890"


class FakeDriver(tub.BrowserDriver):
    """Скриптованный драйвер: состояния в памяти, без Chrome."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.shot_calls = 0
        self.screenshot_fail = False
        self.pending_events_data: tuple[list[str], list[str]] = ([], [])
        self.png = b"\x89PNG-fake-bytes"
        self._home = {
            "url": FAIN_URL,
            "title": "Fain — AI news feed",
            "scroll_y": 0,
            "scroll_max_y": 900,
            "elements": [
                {"tag": "a", "text": "Settings", "href": "settings.html"},
                {"tag": "button", "text": "Refresh", "href": ""},
            ],
            "digest": "AI news feed, hourly JSON",
        }
        self._settings = {
            "url": SETTINGS_URL,
            "title": "Fain settings",
            "scroll_y": 0,
            "scroll_max_y": 300,
            "elements": [{"tag": "button", "text": "Save", "href": ""}],
            "digest": "settings page",
        }
        self.state: dict = dict(self._home)

    def _snap(self) -> dict:
        return {**self.state, "elements": [dict(e) for e in self.state["elements"]]}

    def goto(self, url: str) -> dict:
        self.calls.append(("goto", url))
        if url == SETTINGS_URL:
            self.state = dict(self._settings)
        else:
            self.state = dict(self._home)
            self.state["url"] = url
        return self._snap()

    def click(self, selector: str) -> dict:
        self.calls.append(("click", selector))
        if "Settings" in selector:
            self.state = dict(self._settings)
        return self._snap()

    def scroll(self, amount: int) -> dict:
        self.calls.append(("scroll", amount))
        self.state["scroll_y"] = min(
            int(self.state.get("scroll_y") or 0) + int(amount),
            int(self.state.get("scroll_max_y") or 0),
        )
        return self._snap()

    def back(self) -> dict:
        self.calls.append(("back", None))
        self.state = dict(self._home)
        return self._snap()

    def pending_events(self) -> tuple[list[str], list[str]]:
        events, self.pending_events_data = self.pending_events_data, ([], [])
        return events

    def screenshot_png(self) -> bytes:
        self.shot_calls += 1
        if self.screenshot_fail:
            raise tub.BrowserUserError("action", "screenshot failed")
        return self.png

    def close(self) -> None:
        self.calls.append(("close", None))


class FakeModel(tub.DecisionModel):
    """Скриптованная модель: JSON-решения, строки (raw), исключения."""

    def __init__(self, decisions) -> None:
        self.decisions = list(decisions)
        self.observations: list[dict] = []
        self.shots: list[bytes | None] = []

    def decide(self, observation, screenshot_png) -> str:
        self.observations.append(observation)
        self.shots.append(screenshot_png)
        item = self.decisions.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return item
        return json.dumps(item)


def read_trace(out_dir: Path) -> list[dict]:
    lines = (out_dir / tub.TRACE_NAME).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


class BrowserSessionLoopTest(unittest.TestCase):
    def test_click_scroll_back_stop_full_loop(self) -> None:
        """Минимальное покрытие T39: click→scroll→back→stop, артефакт на шаг."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            model = FakeModel(
                [
                    {"action": "click", "target": "text=Settings", "reason": "open settings"},
                    {"action": "scroll", "target": "400", "reason": "look below"},
                    {"action": "back", "reason": "return to feed"},
                    {"action": "stop", "reason": "done"},
                ]
            )
            manifest = tub.run_browser_session(
                driver,
                model,
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=8,
            )
            # Исполнитель: goto + click + scroll + back, без лишних действий.
            self.assertEqual(
                driver.calls,
                [("goto", FAIN_URL), ("click", "text=Settings"), ("scroll", 400), ("back", None)],
            )
            self.assertTrue(manifest["ok"])
            self.assertEqual(manifest["stopped_reason"], "model_stop")
            self.assertEqual(manifest["steps"], 5)
            self.assertEqual(
                manifest["actions_seen"],
                {"goto": 1, "click": 1, "scroll": 1, "back": 1, "stop": 1},
            )
            steps = read_trace(out_dir)
            self.assertEqual([s["action"] for s in steps], ["goto", "click", "scroll", "back", "stop"])
            for i, step in enumerate(steps, start=0):
                self.assertEqual(step["step"], i)
                self.assertTrue(step["ts"].endswith("Z"))
                self.assertEqual(step["result"], "ok")
                self.assertIsNone(step["error"])
                # Каждый шаг: живой screenshot-артефакт + bytes reference.
                self.assertTrue(step["screenshot"])
                shot = out_dir / step["screenshot"]
                self.assertTrue(shot.exists(), step["screenshot"])
                self.assertEqual(shot.stat().st_size, step["screenshot_bytes"])
                self.assertGreater(step["screenshot_bytes"], 0)
                self.assertTrue(step["observation"]["url"])
            # Модель решала по наблюдению со скриншотом предыдущего шага.
            self.assertEqual(len(model.observations), 4)
            self.assertTrue(all(s == driver.png for s in model.shots))
            # Manifest на диске, машинно-читаемый, без issue-создания.
            saved = json.loads((out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8"))
            self.assertTrue(saved["ok"])
            self.assertTrue(saved["issue_creation"].startswith("none"))

    def test_bounded_max_steps(self) -> None:
        """Цикл никогда не превышает max_steps; остановка явная, не ошибка."""

        class ScrollForever(tub.DecisionModel):
            def decide(self, observation, screenshot_png) -> str:
                return json.dumps({"action": "scroll", "target": "10", "reason": "keep looking"})

        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            manifest = tub.run_browser_session(
                driver, ScrollForever(), out_dir, live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL], max_steps=4,
            )
            self.assertEqual(manifest["steps"], 4)
            self.assertEqual(manifest["stopped_reason"], "max_steps_reached")
            self.assertTrue(manifest["ok"])
            self.assertEqual(read_trace(out_dir).__len__(), 4)
            # goto + ровно 3 скролла, пятого шага не было.
            self.assertEqual(driver.calls, [("goto", FAIN_URL), ("scroll", 10), ("scroll", 10), ("scroll", 10)])


class FailClosedPolicyTest(unittest.TestCase):
    def _run(self, decisions, driver=None, max_steps=8):
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name)
        driver = driver or FakeDriver()
        manifest = tub.run_browser_session(
            driver, FakeModel(decisions), out_dir, live_url=FAIN_URL,
            allowed_prefixes=[FAIN_URL], max_steps=max_steps,
        )
        return manifest, read_trace(out_dir), driver

    def test_unknown_action_fail_closed_without_execution(self) -> None:
        # Policy-отказ — записанный шаг result=error; сессия продолжается и
        # завершается штатным stop (не error), действие не исполнялось.
        manifest, steps, driver = self._run(
            [{"action": "submit", "target": "form#pay"}, {"action": "stop", "reason": "done"}]
        )
        self.assertTrue(manifest["ok"])
        self.assertEqual(manifest["stopped_reason"], "model_stop")
        self.assertIsNone(manifest["error"])
        # Исполнение НЕ начиналось: только стартовый goto.
        self.assertEqual(driver.calls, [("goto", FAIN_URL)])
        step = steps[1]
        self.assertEqual(step["result"], "error")
        self.assertEqual(step["error"]["class"], "action")
        self.assertEqual(step["error"]["source"], "policy")
        self.assertIn("disallowed action", step["error"]["message"])
        self.assertIn("click, scroll, back, stop, goto", step["error"]["message"])

    def test_goto_outside_allowlist_fail_closed(self) -> None:
        # Goto вне allowlist не исполняется, шаг фиксируется error, сессия
        # продолжается (модель видит отказ) и завершается ok.
        manifest, steps, driver = self._run(
            [{"action": "goto", "target": OFF_URL}, {"action": "stop", "reason": "done"}]
        )
        self.assertTrue(manifest["ok"])
        self.assertEqual(manifest["stopped_reason"], "model_stop")
        self.assertIsNone(manifest["error"])
        step = steps[1]
        self.assertEqual(step["result"], "error")
        self.assertEqual(step["error"]["class"], "action")
        self.assertEqual(step["error"]["source"], "policy")
        self.assertIn("outside allowlist", step["error"]["message"])
        # Чужой сайт не открывался: goto был только стартовый.
        self.assertEqual(driver.calls, [("goto", FAIN_URL)])

    def test_click_landing_outside_allowlist_stops(self) -> None:
        driver = FakeDriver()

        def click_outside(selector: str) -> dict:
            FakeDriver.click(driver, selector)
            driver.state["url"] = OFF_URL
            return driver._snap()

        driver.click = click_outside  # type: ignore[method-assign]
        manifest, steps, _ = self._run(
            [{"action": "click", "target": "text=Settings", "reason": "x"}], driver=driver
        )
        self.assertFalse(manifest["ok"])
        self.assertEqual(manifest["error"]["class"], "action")
        self.assertIn("resulting URL outside allowlist", manifest["error"]["message"])
        # На чужой странице дальнейших действий нет.
        self.assertEqual([c[0] for c in driver.calls], ["goto", "click"])

    def test_credential_selector_blocked(self) -> None:
        manifest, steps, driver = self._run(
            [
                {"action": "click", "target": "input[type=password]"},
                {"action": "stop", "reason": "done"},
            ]
        )
        self.assertTrue(manifest["ok"])
        self.assertIsNone(manifest["error"])
        step = steps[1]
        self.assertEqual(step["result"], "error")
        self.assertEqual(step["error"]["class"], "action")
        self.assertEqual(step["error"]["source"], "policy")
        self.assertIn("credential/destructive hint", step["error"]["message"])
        self.assertEqual(driver.calls, [("goto", FAIN_URL)])


class PolicyGracefulStopTest(unittest.TestCase):
    """Graceful policy-stop: policy-отказ — записанный шаг, сессия жива."""

    def _run(self, decisions, *, max_steps=8):
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name)
        driver = FakeDriver()
        model = FakeModel(decisions)
        manifest = tub.run_browser_session(
            driver, model, out_dir, live_url=FAIN_URL,
            allowed_prefixes=[FAIN_URL], max_steps=max_steps,
        )
        return manifest, read_trace(out_dir), driver, model

    def test_goto_outside_allowlist_recorded_and_session_continues(self) -> None:
        # B-кейс 01.01: goto на /harness-fain/ вне allowlist /fain/.
        bad_url = "https://free-autonomy-harness.github.io/harness-fain/"
        manifest, steps, driver, model = self._run(
            [
                {"action": "scroll", "target": "200", "reason": "осмотрел ленту"},
                {"action": "goto", "target": bad_url, "reason": "перейти к проекту"},
                {"action": "scroll", "target": "100", "reason": "продолжил осмотр"},
                {"action": "stop", "reason": "итог"},
            ]
        )
        self.assertTrue(manifest["ok"], manifest)
        self.assertEqual(manifest["stopped_reason"], "model_stop")
        self.assertIsNone(manifest["error"])
        # Чужой URL никогда не открывался драйвером.
        self.assertEqual(
            driver.calls,
            [("goto", FAIN_URL), ("scroll", 200), ("scroll", 100)],
        )
        self.assertNotIn(bad_url, [c[1] for c in driver.calls])
        # Шаг зафиксирован в трассе как error/policy, а не исчез.
        err_step = steps[2]
        self.assertEqual(err_step["action"], "goto")
        self.assertEqual(err_step["result"], "error")
        self.assertEqual(err_step["error"]["class"], "action")
        self.assertEqual(err_step["error"]["source"], "policy")
        self.assertIn("outside allowlist", err_step["error"]["message"])
        # Отказ передан модели как наблюдение (с прежней страницей).
        next_obs = model.observations[2]
        self.assertIn("outside allowlist", next_obs.get("policy_rejection") or "")
        self.assertEqual(next_obs.get("url"), FAIN_URL)
        # Findings/evidence сохранены: успешные шаги дали evidence.
        self.assertGreaterEqual(len(manifest["evidence"]), 2)
        # Нормальный session flow 1:1 сохранён по шагам (goto+4 решения=5).
        self.assertEqual(manifest["steps"], 5)
        self.assertEqual(len(steps), 5)

    def test_repeated_policy_violations_bounded_graceful_stop(self) -> None:
        limit = tub.MAX_CONSECUTIVE_POLICY_ERRORS
        decisions = [{"action": "scroll", "target": "100", "reason": "осмотр"}]
        decisions += [
            {"action": "goto", "target": OFF_URL, "reason": "упорно вне allowlist"}
        ] * (limit + 2)  # больше лимита — сессия должна остановиться сама
        manifest, steps, driver, _model = self._run(decisions, max_steps=12)
        self.assertTrue(manifest["ok"], manifest)
        self.assertEqual(manifest["stopped_reason"], "policy_stop")
        self.assertIsNone(manifest["error"])
        # Ровно limit подряд policy-ошибок, затем мягкая остановка.
        error_steps = [st for st in steps if st["result"] == "error"]
        self.assertEqual(len(error_steps), limit)
        self.assertEqual(manifest["steps"], 2 + limit)
        # Findings/evidence сохранены, чужой URL не открывался.
        self.assertGreaterEqual(len(manifest["evidence"]), 1)
        self.assertEqual(driver.calls, [("goto", FAIN_URL), ("scroll", 100)])

    def test_policy_error_counter_resets_after_success(self) -> None:
        limit = tub.MAX_CONSECUTIVE_POLICY_ERRORS
        decisions = [
            {"action": "goto", "target": OFF_URL, "reason": "раз"},
            {"action": "goto", "target": OFF_URL, "reason": "два"},
            {"action": "scroll", "target": "50", "reason": "успех"},
        ]
        if limit >= 3:
            pass
        decisions += [
            {"action": "goto", "target": OFF_URL, "reason": "снова"},
            {"action": "stop", "reason": "итог"},
        ]
        manifest, steps, driver, _model = self._run(decisions, max_steps=8)
        self.assertTrue(manifest["ok"], manifest)
        self.assertEqual(manifest["stopped_reason"], "model_stop")
        self.assertEqual(driver.calls, [("goto", FAIN_URL), ("scroll", 50)])

    def test_policy_stop_without_evidence_is_not_success(self) -> None:
        limit = tub.MAX_CONSECUTIVE_POLICY_ERRORS
        decisions = [{"action": "goto", "target": OFF_URL}] * (limit + 1)
        manifest, steps, driver, _model = self._run(decisions, max_steps=2 + limit)
        self.assertFalse(manifest["ok"])
        self.assertEqual(manifest["stopped_reason"], "policy_stop")
        self.assertEqual(manifest["error"]["class"], "action")
        self.assertEqual(manifest["error"]["source"], "policy")
        self.assertEqual(manifest["evidence"], [])
        self.assertEqual(driver.calls, [("goto", FAIN_URL)])

    def test_session_init_failure_still_error(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            driver = FakeDriver()

            def boom(url: str) -> dict:
                raise tub.BrowserUserError("action", "goto failed: net::ERR")

            driver.goto = boom  # type: ignore[method-assign]
            manifest = tub.run_browser_session(
                driver, FakeModel([{"action": "stop", "reason": "x"}]),
                Path(tmp), live_url=FAIN_URL, allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertFalse(manifest["ok"])
            self.assertEqual(manifest["stopped_reason"], "error")
            self.assertIn("goto failed", manifest["error"]["message"])

    def test_decision_prompt_includes_policy_rejection(self) -> None:
        obs = {
            "url": FAIN_URL,
            "title": "Fain",
            "scroll_y": 0,
            "scroll_max_y": 100,
            "elements": [],
            "digest": "feed",
            "policy_rejection": "target URL outside allowlist: https://evil.example/x",
        }
        prompt = tub.decision_prompt(obs, [FAIN_URL], strategy="goal", task_text="цель")
        self.assertIn("ОТКЛОНЕНО политикой", prompt)
        self.assertIn("outside allowlist", prompt)
        # Без отказа промпт прежний (блока нет).
        clean = dict(obs)
        clean.pop("policy_rejection")
        self.assertNotIn("ОТКЛОНЕНО политикой", tub.decision_prompt(clean, [FAIN_URL]))


class ErrorTaxonomyTest(unittest.TestCase):
    def _run_error(self, decision_exc):
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name)
        manifest = tub.run_browser_session(
            FakeDriver(), FakeModel([decision_exc]), out_dir, live_url=FAIN_URL,
            allowed_prefixes=[FAIN_URL], max_steps=8,
        )
        return manifest, read_trace(out_dir)

    def test_transport_error_classified(self) -> None:
        manifest, steps = self._run_error(
            tub.BrowserUserError("transport", "provider HTTP 502", source="provider")
        )
        self.assertFalse(manifest["ok"])
        self.assertEqual(manifest["error"]["class"], "transport")
        self.assertEqual(steps[1]["error"]["class"], "transport")
        self.assertEqual(steps[1]["action"], None)

    def test_non_stream_error_classified(self) -> None:
        manifest, steps = self._run_error(
            tub.BrowserUserError("non_stream", "stream ended without finish_reason",
                                 source="provider")
        )
        self.assertFalse(manifest["ok"])
        self.assertEqual(manifest["error"]["class"], "non_stream")
        self.assertIn("finish_reason", manifest["error"]["message"])

    def test_model_error_classified(self) -> None:
        manifest, _ = self._run_error(
            tub.BrowserUserError("model", "decision is not valid JSON", source="provider")
        )
        self.assertEqual(manifest["error"]["class"], "model")

    def test_artifacts_written_on_driver_failure(self) -> None:
        """Падение самого драйвера — артефакты с ошибкой, не тихий skip."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()

            def boom(url: str) -> dict:
                raise tub.BrowserUserError("action", "goto failed: net::ERR")

            driver.goto = boom  # type: ignore[method-assign]
            manifest = tub.run_browser_session(
                driver, FakeModel([]), out_dir, live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL], max_steps=8,
            )
            self.assertFalse(manifest["ok"])
            steps = read_trace(out_dir)
            self.assertEqual(len(steps), 1)
            self.assertEqual(steps[0]["result"], "error")
            self.assertIn("goto failed", steps[0]["error"]["message"])
            # Скриншот best-effort: либо отсутствует (драйвер мёртв), либо живой файл.
            if steps[0]["screenshot"] is not None:
                self.assertTrue((out_dir / steps[0]["screenshot"]).exists())
            self.assertTrue((out_dir / tub.MANIFEST_NAME).exists())

    def test_screenshot_failure_is_step_error(self) -> None:
        """Скриншот обязателен на каждом шаге: сбой — явная ошибка шага."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            driver.screenshot_fail = True
            manifest = tub.run_browser_session(
                driver, FakeModel([]), out_dir, live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL], max_steps=8,
            )
            self.assertFalse(manifest["ok"])
            step = read_trace(out_dir)[0]
            self.assertEqual(step["result"], "error")
            self.assertIn("screenshot", step["error"]["message"])
            self.assertIsNone(step["screenshot"])


class DecisionParsingTest(unittest.TestCase):
    def test_parse_decision_json_with_fence(self) -> None:
        decision = tub.parse_decision('пrelude ```json\n{"action": "stop"}\n``` tail')
        self.assertEqual(decision["action"], "stop")
        self.assertEqual(decision["target"], "")

    def test_parse_decision_empty_is_model_error(self) -> None:
        with self.assertRaises(tub.BrowserUserError) as ctx:
            tub.parse_decision("   ")
        self.assertEqual(ctx.exception.error_class, "model")

    def test_parse_decision_broken_json_is_model_error(self) -> None:
        with self.assertRaises(tub.BrowserUserError) as ctx:
            tub.parse_decision("решение: {action: stop}")
        self.assertEqual(ctx.exception.error_class, "model")

    def test_parse_decision_missing_target_is_model_error(self) -> None:
        with self.assertRaises(tub.BrowserUserError) as ctx:
            tub.parse_decision('{"action": "click"}')
        self.assertEqual(ctx.exception.error_class, "model")

    def test_parse_decision_unknown_action_is_action_error(self) -> None:
        with self.assertRaises(tub.BrowserUserError) as ctx:
            tub.parse_decision('{"action": "pay", "target": "form"}')
        self.assertEqual(ctx.exception.error_class, "action")
        self.assertEqual(ctx.exception.source, "policy")

    def test_parse_decision_bad_scroll_target_is_model_error(self) -> None:
        with self.assertRaises(tub.BrowserUserError) as ctx:
            tub.parse_decision('{"action": "scroll", "target": "down a lot"}')
        self.assertEqual(ctx.exception.error_class, "model")


class ProviderModelTest(unittest.TestCase):
    def _model(self, **kw):
        return tub.NvidiaDecisionModel(
            "k" * 20, model="nvidia/nemotron-3-ultra-550b-a55b", timeout=5, **kw
        )

    @staticmethod
    def _sse(lines):
        class Resp:
            def __init__(self, lines):
                self._lines = lines

            def __iter__(self):
                return iter(self._lines)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return Resp(lines)

    def test_stream_with_finish_reason(self) -> None:
        lines = [
            b'data: {"choices":[{"delta":{"content":"{\\"action\\":\\"stop\\"}"}}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        with mock.patch.object(urllib.request, "urlopen", return_value=self._sse(lines)):
            raw = self._model().decide({"url": FAIN_URL}, b"")
        self.assertEqual(tub.parse_decision(raw)["action"], "stop")

    def test_stream_without_finish_reason_is_non_stream(self) -> None:
        lines = [b'data: {"choices":[{"delta":{"content":"{\\"action\\":\\"sto"}}]}\n\n']
        with mock.patch.object(urllib.request, "urlopen", return_value=self._sse(lines)):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                self._model().decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx.exception.error_class, "non_stream")
        self.assertIn("without finish_reason", ctx.exception.message)

    def test_malformed_chunk_is_non_stream(self) -> None:
        lines = [b"data: {broken json}\n\n"]
        with mock.patch.object(urllib.request, "urlopen", return_value=self._sse(lines)):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                self._model().decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx.exception.error_class, "non_stream")

    def test_http_error_is_transport(self) -> None:
        err = urllib.error.HTTPError(tub.NVIDIA_URL, 502, "bad gateway", None, None)
        with mock.patch.object(tub, "_sleep"), mock.patch.object(
            urllib.request, "urlopen", side_effect=err
        ):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                self._model().decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx.exception.error_class, "transport")

    def test_timeout_is_transport(self) -> None:
        with mock.patch.object(tub, "_sleep"), mock.patch.object(
            urllib.request, "urlopen", side_effect=TimeoutError("t")
        ):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                self._model().decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx.exception.error_class, "transport")

    def test_non_stream_mode_missing_finish_reason(self) -> None:
        class Resp:
            def read(self):
                return b'{"choices":[{"message":{"content":"{\\"action\\":\\"stop\\"}"}}]}'

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        with mock.patch.object(urllib.request, "urlopen", return_value=Resp()):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                self._model(stream=False).decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx.exception.error_class, "non_stream")

    def test_missing_api_key_fail_closed(self) -> None:
        with self.assertRaises(tub.BrowserUserError) as ctx:
            tub.NvidiaDecisionModel("")
        self.assertEqual(ctx.exception.error_class, "transport")


class RuntimeFailClosedTest(unittest.TestCase):
    def test_missing_playwright_fail_closed(self) -> None:
        with mock.patch.object(
            tub.PlaywrightDriver, "_import_sync_api", side_effect=ImportError("no module")
        ):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                tub.PlaywrightDriver()
        self.assertEqual(ctx.exception.error_class, "action")
        self.assertIn("browser runtime unavailable", ctx.exception.message)

    def test_launch_failure_fail_closed(self) -> None:
        class BrokenPw:
            def start(self):
                raise RuntimeError("no display")

        with mock.patch.object(tub.PlaywrightDriver, "_import_sync_api", return_value=BrokenPw):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                tub.PlaywrightDriver()
        self.assertEqual(ctx.exception.error_class, "action")
        self.assertIn("browser launch failed", ctx.exception.message)

    def test_main_rejects_live_url_outside_allowlist(self) -> None:
        rc = tub.main(["--live-url", OFF_URL, "--out-dir", "/tmp/opencode/tub-never"])
        self.assertEqual(rc, 2)


class RedactionTest(unittest.TestCase):
    def test_secrets_never_reach_artifacts(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            model = FakeModel(
                [
                    {
                        "action": "stop",
                        "reason": (
                            f"using key {SECRET}, token=abc12345678 "
                            "and Authorization: Bearer zyx987654321wvu"
                        ),
                    }
                ]
            )
            with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": SECRET}):
                manifest = tub.run_browser_session(
                    driver, model, out_dir, live_url=FAIN_URL,
                    allowed_prefixes=[FAIN_URL], max_steps=8,
                )
            self.assertTrue(manifest["ok"])
            trace_text = (out_dir / tub.TRACE_NAME).read_text(encoding="utf-8")
            manifest_text = (out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8")
            for artifact in (trace_text, manifest_text):
                for leak in (
                    SECRET,
                    "abc12345678",
                    "zyx987654321wvu",
                    "Bearer zyx",
                ):
                    self.assertNotIn(leak, artifact)
            # Значение секрета заменено в trace (там живёт reason модели).
            self.assertIn("***", trace_text)
            self.assertNotIn(SECRET, json.dumps(manifest))

    def test_urls_recorded_without_query(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            driver.state["url"] = FAIN_URL + "settings.html?token=supersecret"
            model = FakeModel([{"action": "stop", "reason": "done"}])
            manifest = tub.run_browser_session(
                driver, model, out_dir, live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL], max_steps=8,
            )
            self.assertTrue(manifest["ok"])
            steps = read_trace(out_dir)
            self.assertNotIn("supersecret", (out_dir / tub.TRACE_NAME).read_text("utf-8"))
            self.assertNotIn("?", steps[-1]["observation"]["url"])


class BrowserEvidenceTest(unittest.TestCase):
    """T125 / T40-c: evidence[] из реальных browser-шагов T39."""

    def _run(self, decisions, *, driver=None, max_steps=8):
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name)
        manifest = tub.run_browser_session(
            driver or FakeDriver(),
            FakeModel(decisions),
            out_dir,
            live_url=FAIN_URL,
            allowed_prefixes=[FAIN_URL],
            max_steps=max_steps,
        )
        return manifest, out_dir

    def test_full_loop_produces_evidence_per_real_step(self) -> None:
        """Позитив: click→scroll→back→stop = 4 записи, каждая со step/screenshot/trace."""
        manifest, out_dir = self._run(
            [
                {"action": "click", "target": "text=Settings", "reason": "open settings"},
                {"action": "scroll", "target": "400", "reason": "look below"},
                {"action": "back", "reason": "return to feed"},
                {"action": "stop", "reason": "done"},
            ]
        )
        self.assertTrue(manifest["ok"])
        evidence = manifest["evidence"]
        # Стартовый goto не свидетель: только реальные шаги пользователя.
        self.assertEqual([e["action"] for e in evidence], ["click", "scroll", "back", "stop"])
        self.assertEqual([e["step"] for e in evidence], ["1", "2", "3", "4"])
        trace_lines = (out_dir / tub.TRACE_NAME).read_text(encoding="utf-8").splitlines()
        trace_by_step = {
            int(json.loads(line)["step"]): json.loads(line)
            for line in trace_lines
            if line.strip()
        }
        for item in evidence:
            self.assertEqual(item["checked_via"], "browser")
            # trace-ref указывает на реальную строку трассы того же шага.
            name, line_no = item["trace"].rsplit(":", 1)
            self.assertEqual(name, tub.TRACE_NAME)
            self.assertEqual(line_no, item["step"])
            record = trace_by_step[int(line_no)]
            self.assertEqual(str(record["step"]), item["step"])
            self.assertEqual(record["action"], item["action"])
            self.assertEqual(record["result"], "ok")
            # screenshot-ref указывает на живой артефакт шага.
            self.assertTrue(item["screenshot"])
            self.assertTrue((out_dir / item["screenshot"]).exists(), item["screenshot"])
            self.assertTrue(item["url"].startswith(FAIN_URL))
        # Evidence попадает и в manifest-артефакт на диске.
        saved = json.loads((out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(saved["evidence"], evidence)

    def test_evidence_entries_are_flat_string_dicts(self) -> None:
        """Структура: ровно ожидаемые ключи, только str-значения, JSON-ready."""
        manifest, _ = self._run([{"action": "stop", "reason": "done"}])
        entries = manifest["evidence"]
        self.assertEqual(len(entries), 1)
        expected_keys = {
            "checked_via",
            "step",
            "action",
            "target",
            "url",
            "screenshot",
            "trace",
        }
        for item in entries:
            self.assertEqual(set(item), expected_keys)
            for key, value in item.items():
                self.assertIsInstance(key, str)
                self.assertIsInstance(value, str, key)
        # Форма совместима с Disposition.evidence / test-user-dedup.json.
        self.assertEqual(json.loads(json.dumps(entries)), entries)

    def test_error_step_is_not_evidence(self) -> None:
        """Негатив: шаг с ошибкой ничего не доказывает и в evidence не попадает."""
        manifest, _ = self._run(
            [tub.BrowserUserError("transport", "provider HTTP 502", source="provider")]
        )
        self.assertFalse(manifest["ok"])
        self.assertEqual(manifest["stopped_reason"], "error")
        self.assertEqual(manifest["evidence"], [])

    def test_empty_evidence_when_no_witness_step_ran(self) -> None:
        """Пустой evidence: только бутстрап-goto; поле присутствует всегда."""
        manifest, out_dir = self._run([], max_steps=1)
        self.assertTrue(manifest["ok"])
        self.assertEqual(manifest["stopped_reason"], "max_steps_reached")
        self.assertEqual(manifest["evidence"], [])
        saved = json.loads((out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(saved["evidence"], [])

    def test_step_evidence_rejects_non_witness_records(self) -> None:
        """Юнит-негатив: goto/ошибка/неизвестное/без номера шага → None."""
        base = {
            "step": 2,
            "action": "click",
            "target": "text=Settings",
            "result": "ok",
            "observation": {"url": FAIN_URL},
            "screenshot": "browser-steps/step-002.png",
        }
        self.assertIsNotNone(tub.step_evidence(base))
        for bad in (
            {**base, "action": "goto"},  # бутстрап, не свидетель
            {**base, "action": None},
            {**base, "action": "submit"},
            {**base, "result": "error"},  # шаг не исполнился
            {**base, "step": None},
            {**base, "step": "not-a-number"},
            "not-a-record",
        ):
            self.assertIsNone(tub.step_evidence(bad), bad)

    def test_target_and_url_are_scrubbed(self) -> None:
        """Секрет в target маскируется, query из URL не попадает в evidence."""
        driver = FakeDriver()

        def click_with_query(selector: str) -> dict:
            FakeDriver.click(driver, selector)
            driver.state["url"] = FAIN_URL + "settings.html?token=supersecret"
            return driver._snap()

        driver.click = click_with_query  # type: ignore[method-assign]
        manifest, _ = self._run(
            [
                {"action": "click", "target": f"text=Project {SECRET}", "reason": "open"},
                {"action": "stop", "reason": "done"},
            ],
            driver=driver,
        )
        self.assertTrue(manifest["ok"])
        blob = json.dumps(manifest["evidence"])
        self.assertNotIn(SECRET, blob)
        self.assertNotIn("supersecret", blob)
        click_entry = manifest["evidence"][0]
        self.assertIn("***", click_entry["target"])
        for item in manifest["evidence"]:
            self.assertNotIn("?", item["url"])


class ModuleBoundariesTest(unittest.TestCase):
    def test_module_has_no_github_write_surface(self) -> None:
        """Модуль — только browser evidence: никаких GitHub-мутаций."""
        source = (SCRIPTS / "test_user_browser.py").read_text(encoding="utf-8")
        for forbidden in ("create_issue", "add_sub_issue", "reopen_issue", "dispatch_spec_merge"):
            self.assertNotIn(forbidden, source)

    def test_allowlist_and_error_classes_are_exact(self) -> None:
        self.assertEqual(
            tub.ALLOWED_ACTIONS, ("click", "scroll", "back", "stop", "goto")
        )
        self.assertEqual(
            tub.ERROR_CLASSES, ("transport", "model", "non_stream", "action")
        )

    def test_default_allowlist_is_fain_pages(self) -> None:
        self.assertEqual(
            tub.DEFAULT_ALLOWED_PREFIXES, ("https://free-autonomy-harness.github.io/fain/",)
        )
        self.assertTrue(tub.url_allowed(FAIN_URL, tub.DEFAULT_ALLOWED_PREFIXES))
        self.assertTrue(tub.url_allowed(SETTINGS_URL, tub.DEFAULT_ALLOWED_PREFIXES))
        self.assertFalse(tub.url_allowed(OFF_URL, tub.DEFAULT_ALLOWED_PREFIXES))
        # Префикс без слэша не должен матчитить чужой путь /fainX.
        self.assertFalse(
            tub.url_allowed(
                "https://free-autonomy-harness.github.io/fainother/",
                ["https://free-autonomy-harness.github.io/fain/"],
            )
        )


class WorkflowIntegrationTest(unittest.TestCase):
    """Интеграция: browser-шаги по умолчанию, отдельный шаг, артефакты в out/."""

    def setUp(self) -> None:
        text = (ROOT / ".github" / "workflows" / "test-user.yml").read_text(encoding="utf-8")
        self.text = text
        self.doc = yaml.safe_load(text)

    def _probe(self) -> dict:
        steps = self.doc["jobs"]["review"]["steps"]
        probe = [s for s in steps if s.get("name") == "Browser-driven multi-step probe"]
        self.assertEqual(len(probe), 1)
        return probe[0]

    def test_browser_steps_input_defaults_true(self) -> None:
        # Владелец 2026-12-23: browser-driven test-user -- не opt-in,
        # ручной запуск без browser_steps тоже идёт с пробой.
        triggers = self.doc[True] if True in self.doc else self.doc["on"]
        inputs = triggers["workflow_dispatch"]["inputs"]
        self.assertEqual(inputs["browser_steps"]["type"], "boolean")
        self.assertIs(inputs["browser_steps"]["default"], True)

    def test_probe_step_runs_by_default_and_has_opt_out(self) -> None:
        probe = self._probe()
        # Default-on: шаг идёт, пока input явно не false (browser_steps: false).
        # schedule/repository_dispatch не задают input: пустая строка != 'false'.
        self.assertEqual(probe["if"], "github.event.inputs.browser_steps != 'false'")
        self.assertIn("scripts/test_user_browser.py", probe["run"])
        self.assertNotIn("continue-on-error", probe)

    def test_all_browser_steps_are_default_on(self) -> None:
        steps = self.doc["jobs"]["review"]["steps"]
        # Ingest может идти и после падения probe (always() из work#219):
        # оба варианта условия сохраняют default-on семантику browser_steps.
        allowed_if = {
            "github.event.inputs.browser_steps != 'false'",
            "always() && github.event.inputs.browser_steps != 'false'",
        }
        for name in (
            "Browser scheme task (issue title+body)",
            "Browser-driven multi-step probe",
        ):
            step = next(s for s in steps if s.get("name") == name)
            self.assertEqual(step["if"], "github.event.inputs.browser_steps != 'false'")
        # Ingest обязан отработать и после падения probe (always()), иначе
        # confirmed-находки A/B/C не попадут в вердикт.
        ingest = next(
            s for s in steps if s.get("name") == "Ingest confirmed browser findings"
        )
        self.assertEqual(
            ingest["if"], "always() && github.event.inputs.browser_steps != 'false'"
        )

    def test_probe_receives_live_url_key_and_project_allowlist(self) -> None:
        # Нужные inputs: live_url, Q2-ключ (без новых секретов) и allowlist
        # проекта, иначе не-fain проект (console) падал бы на default fain.
        probe = self._probe()
        # Значения, а не только наличие ключей: probe обязан получить live_url
        # прогона и тот же Q2-ключ, что и review-шаг.
        self.assertEqual(
            probe["env"]["LIVE_URL"], "${{ github.event.inputs.live_url }}"
        )
        self.assertEqual(
            probe["env"]["NVIDIA_API_KEY"],
            "${{ secrets[steps.nvidia-key.outputs.name] }}",
        )
        self.assertIn('PREFIX=$(python scripts/live_url_prefix.py "$LIVE_URL")', probe["run"])
        self.assertIn('--live-url "$LIVE_URL"', probe["run"])
        self.assertIn('--allow-prefix "$PREFIX"', probe["run"])
        self.assertIn("--out-dir out", probe["run"])

    def test_review_step_and_artifacts_untouched(self) -> None:
        # Существующие шаги ревью и upload не изменились семантически.
        self.assertIn("python scripts/test_user.py", self.text)
        self.assertIn("out/", self.text)
        steps = self.doc["jobs"]["review"]["steps"]
        upload = [s for s in steps if "upload-artifact" in str(s.get("uses", ""))]
        self.assertEqual(len(upload), 1)


class BrowserHardeningT95Test(unittest.TestCase):
    """T95 (code-slice T55): 7 нитов ревью fah-work#37."""

    def test_dot_segments_normalized_before_allowlist_and_goto(self) -> None:
        import tempfile

        self.assertFalse(
            tub.url_allowed(
                "https://free-autonomy-harness.github.io/fain/../admin",
                [FAIN_URL],
            )
        )
        self.assertTrue(
            tub.url_allowed(
                "https://free-autonomy-harness.github.io/fain/./sub/../settings.html",
                [FAIN_URL],
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            model = FakeModel(
                [
                    {
                        "action": "goto",
                        "target": FAIN_URL + "../admin",
                        "reason": "traversal",
                    },
                    {"action": "stop", "reason": "done"},
                ]
            )
            manifest = tub.run_browser_session(
                driver,
                model,
                out_dir,
                live_url=FAIN_URL + "./sub/../",
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertTrue(manifest["ok"])
            steps = read_trace(out_dir)
            self.assertEqual(steps[1]["result"], "error")
            self.assertEqual(steps[1]["error"]["class"], "action")
            self.assertEqual(steps[1]["error"]["source"], "policy")
            self.assertIn("outside allowlist", steps[1]["error"]["message"])
            # Начальный goto получил канонический URL, traversal-goto не вызывался.
            self.assertEqual(driver.calls, [("goto", FAIN_URL)])

    def test_userinfo_stripped_from_trace_target_and_artifacts(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            model = FakeModel(
                [
                    {
                        "action": "goto",
                        "target": "https://bob:p4ssw0rd@free-autonomy-harness.github.io/fain/settings.html?token=tok123",
                        "reason": "check https://carol:pw99@example.com/path",
                    },
                    {"action": "stop", "reason": "done"},
                ]
            )
            manifest = tub.run_browser_session(
                driver,
                model,
                out_dir,
                live_url="https://alice:s3cr3t@free-autonomy-harness.github.io/fain/",
                allowed_prefixes=[FAIN_URL],
                max_steps=5,
            )
            self.assertTrue(manifest["ok"])
            trace_text = (out_dir / tub.TRACE_NAME).read_text(encoding="utf-8")
            manifest_text = (out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8")
            for leak in ("alice", "s3cr3t", "bob", "p4ssw0rd", "carol", "pw99", "tok123"):
                self.assertNotIn(leak, trace_text)
                self.assertNotIn(leak, manifest_text)
            steps = read_trace(out_dir)
            self.assertEqual(steps[0]["target"], FAIN_URL)
            self.assertEqual(steps[1]["target"], SETTINGS_URL)

    def test_incomplete_read_classified_explicitly(self) -> None:
        import tempfile

        model = tub.NvidiaDecisionModel("k" * 20, timeout=5)
        with mock.patch.object(
            urllib.request,
            "urlopen",
            side_effect=http.client.IncompleteRead(b"partial", 100),
        ):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model.decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx.exception.error_class, "non_stream")
        self.assertIn("IncompleteRead", ctx.exception.message)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = tub.run_browser_session(
                FakeDriver(),
                FakeModel([http.client.IncompleteRead(b"part", 50)]),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertFalse(manifest["ok"])
            steps = read_trace(out_dir)
            self.assertEqual(steps[1]["result"], "error")
            self.assertEqual(steps[1]["error"]["class"], "non_stream")
            self.assertIn("IncompleteRead", steps[1]["error"]["message"])

    def test_attribute_error_classified_explicitly(self) -> None:
        import tempfile

        class BadStreamResp:
            def __iter__(self):
                return iter([b'data: {"choices":[{"delta":"not-a-dict"}]}\n\n'])

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        model = tub.NvidiaDecisionModel("k" * 20, timeout=5, stream=True)
        with mock.patch.object(urllib.request, "urlopen", return_value=BadStreamResp()):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model.decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx.exception.error_class, "model")
        self.assertIn("AttributeError", ctx.exception.message)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = tub.run_browser_session(
                FakeDriver(),
                FakeModel([AttributeError("'NoneType' object has no attribute 'get'")]),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertFalse(manifest["ok"])
            steps = read_trace(out_dir)
            self.assertEqual(steps[1]["result"], "error")
            self.assertEqual(steps[1]["error"]["class"], "action")
            self.assertIn("AttributeError", steps[1]["error"]["message"])

    def test_response_body_cap_enforced_non_stream_and_stream(self) -> None:
        class HugeResp:
            def read(self, amt=-1):
                return b"x" * (tub.MAX_RESPONSE_BYTES + 1 if amt < 0 else amt)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        model_full = tub.NvidiaDecisionModel("k" * 20, timeout=5, stream=False)
        with mock.patch.object(urllib.request, "urlopen", return_value=HugeResp()):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model_full.decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx.exception.error_class, "non_stream")
        self.assertIn("cap", ctx.exception.message)

        chunk = b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
        repeat = (tub.MAX_RESPONSE_BYTES // len(chunk)) + 2

        class HugeStreamResp:
            def __iter__(self):
                return iter([chunk] * repeat)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        model_stream = tub.NvidiaDecisionModel("k" * 20, timeout=5, stream=True)
        with mock.patch.object(urllib.request, "urlopen", return_value=HugeStreamResp()):
            with self.assertRaises(tub.BrowserUserError) as ctx2:
                model_stream.decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx2.exception.error_class, "non_stream")
        self.assertIn("cap", ctx2.exception.message)

    def test_generic_selector_rejected_and_scoped_allowed(self) -> None:
        import tempfile

        for generic in ("a", "button", "div", "*", "div > a", "a[href]", "role=button", "text="):
            self.assertTrue(tub.is_generic_selector(generic), generic)
        for specific in (
            "text=Settings",
            'role=button[name="Save"]',
            "button#save",
            "a.nav-link",
            'a[href="settings.html"]',
            'main > button:has-text("Save")',
        ):
            self.assertFalse(tub.is_generic_selector(specific), specific)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            manifest = tub.run_browser_session(
                driver,
                FakeModel(
                    [
                        {"action": "click", "target": "button", "reason": "any"},
                        {"action": "stop", "reason": "done"},
                    ]
                ),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertTrue(manifest["ok"])
            steps = read_trace(out_dir)
            self.assertEqual(steps[1]["result"], "error")
            self.assertEqual(steps[1]["error"]["class"], "action")
            self.assertEqual(steps[1]["error"]["source"], "policy")
            self.assertIn("too generic", steps[1]["error"]["message"])
            self.assertEqual(driver.calls, [("goto", FAIN_URL)])

    def test_initial_goto_writes_step_zero(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = tub.run_browser_session(
                FakeDriver(),
                FakeModel([{"action": "stop", "reason": "done"}]),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertTrue(manifest["ok"])
            steps = read_trace(out_dir)
            self.assertEqual(steps[0]["step"], 0)
            self.assertEqual(steps[0]["action"], "goto")
            self.assertEqual(steps[0]["screenshot"], "browser-steps/step-000.png")
            self.assertTrue((out_dir / "browser-steps" / "step-000.png").exists())

    def test_stop_screenshot_failure_is_explicit_error(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()

            class FailOnStopModel(FakeModel):
                def decide(self, observation, screenshot_png) -> str:
                    driver.screenshot_fail = True
                    return super().decide(observation, screenshot_png)

            manifest = tub.run_browser_session(
                driver,
                FailOnStopModel([{"action": "stop", "reason": "done"}]),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertFalse(manifest["ok"])
            self.assertEqual(manifest["stopped_reason"], "error")
            steps = read_trace(out_dir)
            self.assertEqual(steps[1]["action"], "stop")
            self.assertEqual(steps[1]["result"], "error")
            self.assertEqual(steps[1]["error"]["class"], "action")
            self.assertIn("screenshot", steps[1]["error"]["message"])
            self.assertIsNone(steps[1]["screenshot"])


class ReviewFixes47Test(unittest.TestCase):
    """Блокеры ревью PR #47: userinfo любой схемы, encoded dot-segments, caps, CLI scrub."""

    def test_userinfo_masked_for_non_http_schemes(self) -> None:
        ftp = "ftp://bob:p4ssw0rd@example.com/x?token=tok12345"
        # record_url: userinfo и query не попадают в артефакт ни для одной схемы.
        self.assertEqual(tub.record_url(ftp), "ftp://example.com/x")
        self.assertEqual(
            tub.record_url("ws://alice:s3cr3t@example.com/socket"),
            "ws://example.com/socket",
        )
        # scrub: маскировка в свободном тексте (reason/message), а не только http.
        for url, leak in (
            (ftp, "p4ssw0rd"),
            ("ws://alice:s3cr3t@example.com/socket", "s3cr3t"),
            ("custom+v1://carol:pw99@example.com/a", "pw99"),
        ):
            masked = tub.scrub(f"target {url} failed")
            self.assertNotIn(leak, masked, masked)
            self.assertIn("***@", masked)

    def test_non_http_userinfo_never_reaches_artifacts(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = tub.run_browser_session(
                FakeDriver(),
                FakeModel(
                    [
                        {
                            "action": "goto",
                            "target": "ftp://bob:p4ssw0rd@example.com/x?token=tok12345",
                            "reason": "check https://carol:pw99@example.com/path",
                        },
                        {"action": "stop", "reason": "done"},
                    ]
                ),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertTrue(manifest["ok"])
            step = read_trace(out_dir)[1]
            self.assertEqual(step["result"], "error")
            self.assertEqual(step["error"]["class"], "action")
            self.assertIn("outside allowlist", step["error"]["message"])
            trace_text = (out_dir / tub.TRACE_NAME).read_text(encoding="utf-8")
            manifest_text = (out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8")
            for leak in ("bob", "p4ssw0rd", "carol", "pw99", "tok12345"):
                self.assertNotIn(leak, trace_text)
                self.assertNotIn(leak, manifest_text)

    def test_percent_encoded_and_backslash_dot_segments(self) -> None:
        for traversal in (
            FAIN_URL + "%2e%2e/admin",
            FAIN_URL + "%2E%2E/admin",
            FAIN_URL + ".%2e/admin",
            FAIN_URL + "..\\admin",
            FAIN_URL + "%2e%2e%5cadmin",
        ):
            self.assertFalse(tub.url_allowed(traversal, [FAIN_URL]), traversal)
            recorded = tub.record_url(traversal)
            self.assertFalse(recorded.lower().startswith(FAIN_URL.lower()), recorded)
        # Легитимный путь с внутренним dot-segment остаётся разрешённым.
        self.assertEqual(
            tub.record_url(FAIN_URL + "sub/%2e%2e/settings.html"), SETTINGS_URL
        )
        self.assertTrue(tub.url_allowed(FAIN_URL + "sub/%2e%2e/settings.html", [FAIN_URL]))

    def test_encoded_traversal_goto_rejected_before_driver(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            manifest = tub.run_browser_session(
                driver,
                FakeModel(
                    [
                        {
                            "action": "goto",
                            "target": FAIN_URL + "%2e%2e/admin",
                            "reason": "encoded traversal",
                        },
                        {"action": "stop", "reason": "done"},
                    ]
                ),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertTrue(manifest["ok"])
            step = read_trace(out_dir)[1]
            self.assertEqual(step["result"], "error")
            self.assertEqual(step["error"]["class"], "action")
            self.assertIn("outside allowlist", step["error"]["message"])
            self.assertEqual(driver.calls, [("goto", FAIN_URL)])

    def test_full_body_typeerror_fallback_capped(self) -> None:
        class NoArgHugeResp:
            def read(self):  # no amt parameter -> TypeError-fallback
                return b"x" * (tub.MAX_RESPONSE_BYTES + 1)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        model = tub.NvidiaDecisionModel("k" * 20, timeout=5, stream=False)
        with mock.patch.object(urllib.request, "urlopen", return_value=NoArgHugeResp()):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model.decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx.exception.error_class, "non_stream")
        self.assertIn("cap", ctx.exception.message)

    def test_stream_line_cap_enforced(self) -> None:
        huge_line = b"data: " + b"x" * (tub.MAX_STREAM_LINE_BYTES + 1) + b"\n"

        class HugeLineResp:
            def __iter__(self):
                return iter([huge_line])

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        model = tub.NvidiaDecisionModel("k" * 20, timeout=5, stream=True)
        with mock.patch.object(urllib.request, "urlopen", return_value=HugeLineResp()):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model.decide({"url": FAIN_URL}, b"")
        self.assertEqual(ctx.exception.error_class, "non_stream")
        self.assertIn("line", ctx.exception.message)
        self.assertIn("cap", ctx.exception.message)

    def test_main_allowlist_error_is_scrubbed(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = tub.main(
                [
                    "--live-url",
                    FAIN_URL,
                    "--allow-prefix",
                    "ftp://bob:p4ssw0rd@example.com/x?token=tok12345",
                ]
            )
        self.assertEqual(rc, 2)
        output = err.getvalue()
        self.assertIn("[test-user-browser]", output)
        for leak in ("bob", "p4ssw0rd", "tok12345"):
            self.assertNotIn(leak, output)

    def test_main_allow_prefix_permits_non_fain_project(self) -> None:
        """Ревью #122: allowlist из live_url проекта, не только fain Pages."""
        import tempfile

        prefix = "https://host.example/fah-console/"
        live = prefix + "index.html"
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with (
                # Одиночный сеанс: схема A/B/C включена в fah.config.yml по
                # умолчанию, здесь явный opt-out, чтобы проверить старый путь.
                mock.patch.dict(os.environ, {"TEST_USER_SCHEME": "0"}),
                mock.patch.object(tub, "PlaywrightDriver", return_value=FakeDriver()),
                mock.patch.object(
                    tub,
                    "NvidiaDecisionModel",
                    return_value=FakeModel([{"action": "stop", "reason": "done"}]),
                ),
                contextlib.redirect_stdout(stdout),
            ):
                rc = tub.main(
                    [
                        "--live-url",
                        live,
                        "--allow-prefix",
                        prefix,
                        "--out-dir",
                        tmp,
                    ]
                )
            self.assertEqual(rc, 0, stdout.getvalue())
            manifest = json.loads(
                (Path(tmp) / tub.MANIFEST_NAME).read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["ok"])
            self.assertEqual(manifest["allowed_url_prefixes"], [prefix])

    def test_main_non_fain_url_without_allow_prefix_is_fail_closed(self) -> None:
        # Без --allow-prefix default остаётся fain Pages и чужой проект
        # отклоняется fail-closed до запуска браузера.
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = tub.main(
                ["--live-url", "https://host.example/fah-console/", "--out-dir", "/tmp/opencode/tub-never"]
            )
        self.assertEqual(rc, 2)
        self.assertIn("outside allowlist", err.getvalue())


class RereviewFixes47Test(unittest.TestCase):
    """Повторное ревью PR #47: scheme-relative userinfo, CLI scrub, битый IPv6."""

    def test_scheme_relative_authority_never_reaches_artifacts(self) -> None:
        import tempfile

        scheme_rel = "//bob:p4ssw0rd@example.com/x?token=t"
        # record_url: у scheme-relative authority тоже нет userinfo и query.
        self.assertEqual(tub.record_url(scheme_rel), "//example.com/x")
        # scrub: userinfo маскируется и без схемы (свободный текст reason/message).
        masked = tub.scrub(f"redirect to {scheme_rel}")
        self.assertNotIn("bob", masked)
        self.assertNotIn("p4ssw0rd", masked)
        self.assertIn("***@", masked)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = tub.run_browser_session(
                FakeDriver(),
                FakeModel(
                    [
                        {
                            "action": "goto",
                            "target": scheme_rel,
                            "reason": "scheme-relative redirect",
                        },
                        {"action": "stop", "reason": "done"},
                    ]
                ),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertTrue(manifest["ok"])
            step = read_trace(out_dir)[1]
            self.assertEqual(step["result"], "error")
            self.assertEqual(step["error"]["class"], "action")
            self.assertIn("outside allowlist", step["error"]["message"])
            trace_text = (out_dir / tub.TRACE_NAME).read_text(encoding="utf-8")
            manifest_text = (out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8")
            for leak in ("bob", "p4ssw0rd", "token="):
                self.assertNotIn(leak, trace_text)
                self.assertNotIn(leak, manifest_text)

    def test_main_off_allowlist_live_url_message_is_scrubbed(self) -> None:
        # userinfo спрятан в пути: record_url его не снимает, scrub обязан.
        live = "https://evil.example/next/https://bob:p4ssw0rd@other.example/x?token=tok12345"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = tub.main(["--live-url", live, "--out-dir", "/tmp/opencode/tub-never"])
        self.assertEqual(rc, 2)
        output = err.getvalue()
        self.assertIn("outside allowlist", output)
        self.assertIn("***@", output)
        for leak in ("bob", "p4ssw0rd", "tok12345"):
            self.assertNotIn(leak, output)

    def test_malformed_ipv6_bracket_is_safe_fallback(self) -> None:
        import tempfile

        broken = "https://bob:p4ssw0rd@[::1/x?token=tok12345"
        recorded = tub.record_url(broken)  # не должно кидать ValueError
        self.assertTrue(recorded.startswith("https://"), recorded)
        self.assertNotIn("bob", recorded)
        self.assertNotIn("p4ssw0rd", recorded)
        self.assertNotIn("tok12345", recorded)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            original_goto = driver.goto

            def goto_broken(url: str) -> dict:
                original_goto(url)
                driver.state["url"] = broken
                return driver._snap()

            driver.goto = goto_broken  # type: ignore[method-assign]
            manifest = tub.run_browser_session(
                driver,
                FakeModel([]),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertFalse(manifest["ok"])
            self.assertEqual(manifest["stopped_reason"], "error")
            self.assertIn("outside allowlist", manifest["error"]["message"])
            trace_text = (out_dir / tub.TRACE_NAME).read_text(encoding="utf-8")
            manifest_text = (out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8")
            for leak in ("bob", "p4ssw0rd", "tok12345"):
                self.assertNotIn(leak, trace_text)
                self.assertNotIn(leak, manifest_text)


class FakeResponse:
    """Ответ навигации для fake Playwright: только поля, которые читает драйвер."""

    def __init__(self, status: int, url: str, *, resource_type: str = "document") -> None:
        self.status = status
        self.url = url
        self.frame = None
        self.request = types.SimpleNamespace(resource_type=resource_type)


class FakePage:
    """Мок Playwright page: детерминированные state/навигация/события."""

    def __init__(self) -> None:
        self.url = FAIN_URL
        self.main_frame = object()
        self.handlers: dict[str, list] = {}
        self.goto_response: FakeResponse | None = FakeResponse(200, FAIN_URL)
        self.click_response: FakeResponse | None = None
        self.back_response: FakeResponse | None = FakeResponse(200, FAIN_URL)
        self.settle_response: FakeResponse | None = None
        self.settle_timeouts: list[int] = []
        self.default_timeout: int | None = None

    def on(self, event: str, handler) -> None:
        self.handlers.setdefault(event, []).append(handler)

    def emit(self, event: str, arg) -> None:
        for handler in self.handlers.get(event, []):
            handler(arg)

    def goto(self, url: str, timeout=None, wait_until=None):
        self.url = url
        return self.goto_response

    def locator(self, selector: str):
        page = self

        class _Locator:
            def click(self, timeout=None):
                if page.click_response is not None:
                    page.emit("response", page.click_response)

        return _Locator()

    def go_back(self, timeout=None):
        return self.back_response

    def screenshot(self) -> bytes:
        return b"\x89PNG-fake"

    def title(self) -> str:
        return "Fain"

    def set_default_timeout(self, ms: int) -> None:
        self.default_timeout = ms

    def wait_for_load_state(self, state: str, timeout=None) -> None:
        self.settle_timeouts.append(timeout if timeout is not None else -1)
        if state == "networkidle" and self.settle_response is not None:
            response, self.settle_response = self.settle_response, None
            self.emit("response", response)

    def wait_for_timeout(self, ms: int) -> None:
        return None

    def evaluate(self, expr: str):
        if "scrollBy" in expr:
            return None
        if "scrollY" in expr:
            return 25
        if "scrollHeight" in expr:
            return 525
        return "Fain feed text"

    def eval_on_selector_all(self, selector: str, script: str):
        return [{"tag": "a", "text": "Settings", "href": "settings.html"}]


class FakeBrowser:
    def __init__(self, page: FakePage) -> None:
        self.page = page
        self.closed = False

    def new_page(self) -> FakePage:
        return self.page

    def close(self) -> None:
        self.closed = True


class FakeChromium:
    def __init__(self, page: FakePage) -> None:
        self.page = page

    def launch(self, headless: bool = True) -> FakeBrowser:
        return FakeBrowser(self.page)


class FakePlaywright:
    def __init__(self, page: FakePage) -> None:
        self.chromium = FakeChromium(page)
        self.stopped = False

    def start(self) -> "FakePlaywright":
        return self

    def stop(self) -> None:
        self.stopped = True


class PlaywrightDriverPageTest(unittest.TestCase):
    """Драйвер на fake page (без живого браузера), детерминированно."""

    def _driver(self, page: FakePage | None = None):
        page = page or FakePage()
        patcher = mock.patch.object(
            tub.PlaywrightDriver,
            "_import_sync_api",
            return_value=lambda: FakePlaywright(page),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        return tub.PlaywrightDriver(timeout_s=5), page

    def test_goto_returns_observation(self) -> None:
        driver, _ = self._driver()
        obs = driver.goto(FAIN_URL)
        self.assertEqual(obs["url"], FAIN_URL)
        self.assertEqual(obs["title"], "Fain")
        self.assertEqual(obs["scroll_y"], 25)
        self.assertEqual(obs["elements"][0]["text"], "Settings")
        self.assertIn("Fain feed text", obs["digest"])
        self.assertEqual(obs["dialogs"], [])

    def test_goto_http_error_is_page_error(self) -> None:
        page = FakePage()
        page.goto_response = FakeResponse(503, FAIN_URL + "down")
        driver, _ = self._driver(page)
        with self.assertRaises(tub.BrowserUserError) as ctx:
            driver.goto(FAIN_URL + "down")
        self.assertEqual(ctx.exception.error_class, "action")
        self.assertEqual(ctx.exception.source, "page")
        self.assertIn("HTTP 503", ctx.exception.message)

    def test_click_navigation_http_error_fails_closed(self) -> None:
        page = FakePage()
        page.click_response = FakeResponse(404, FAIN_URL + "missing.html")
        driver, _ = self._driver(page)
        with self.assertRaises(tub.BrowserUserError) as ctx:
            driver.click("text=Settings")
        self.assertEqual(ctx.exception.source, "page")
        self.assertIn("HTTP 404", ctx.exception.message)

    def test_back_http_error_fails_closed(self) -> None:
        page = FakePage()
        page.back_response = FakeResponse(500, FAIN_URL)
        driver, _ = self._driver(page)
        with self.assertRaises(tub.BrowserUserError) as ctx:
            driver.back()
        self.assertEqual(ctx.exception.source, "page")
        self.assertIn("HTTP 500", ctx.exception.message)

    def test_http_error_during_settle_after_click_is_not_lost(self) -> None:
        """JS/meta redirect во время networkidle: 404 не теряется после settle."""
        page = FakePage()
        page.settle_response = FakeResponse(404, FAIN_URL + "meta-redirect")
        driver, _ = self._driver(page)
        with self.assertRaises(tub.BrowserUserError) as ctx:
            driver.click("text=Settings")
        self.assertEqual(ctx.exception.source, "page")
        self.assertIn("HTTP 404", ctx.exception.message)

    def test_http_error_during_settle_after_goto_is_not_lost(self) -> None:
        page = FakePage()
        page.settle_response = FakeResponse(500, FAIN_URL + "js-redirect")
        driver, _ = self._driver(page)
        with self.assertRaises(tub.BrowserUserError) as ctx:
            driver.goto(FAIN_URL)
        self.assertEqual(ctx.exception.source, "page")
        self.assertIn("HTTP 500", ctx.exception.message)

    def test_page_error_fails_closed(self) -> None:
        driver, page = self._driver()
        page.emit("pageerror", RuntimeError("Cannot read properties of undefined"))
        with self.assertRaises(tub.BrowserUserError) as ctx:
            driver.goto(FAIN_URL)
        self.assertEqual(ctx.exception.source, "page")
        self.assertIn("page error", ctx.exception.message)
        self.assertIn("Cannot read properties", ctx.exception.message)

    def test_dialog_is_dismissed_and_recorded(self) -> None:
        class Dialog:
            message = "Leave page?"

            def __init__(self) -> None:
                self.dismissed = False

            def dismiss(self) -> None:
                self.dismissed = True

        driver, page = self._driver()
        dialog = Dialog()
        page.emit("dialog", dialog)
        obs = driver.goto(FAIN_URL)
        self.assertTrue(dialog.dismissed)
        self.assertEqual(obs["dialogs"], ["Leave page?"])

    def test_missing_chromium_is_unavailable_not_error(self) -> None:
        class MissingChromium:
            def launch(self, headless: bool = True):
                raise RuntimeError(
                    "Executable doesn't exist at /home/runner/.cache/ms-playwright/"
                    "chromium/headless_shell: please run playwright install"
                )

        class Pw:
            chromium = MissingChromium()

            def start(self):
                return self

            def stop(self) -> None:
                pass

        with mock.patch.object(
            tub.PlaywrightDriver, "_import_sync_api", return_value=lambda: Pw()
        ):
            with self.assertRaises(tub.BrowserUnavailable) as ctx:
                tub.PlaywrightDriver()
        self.assertIsInstance(ctx.exception, tub.BrowserUserError)
        self.assertEqual(ctx.exception.error_class, "action")
        self.assertEqual(ctx.exception.source, "runtime")
        self.assertIn("browser runtime unavailable", ctx.exception.message)

    def test_missing_playwright_is_unavailable_with_reason(self) -> None:
        with mock.patch.object(
            tub.PlaywrightDriver,
            "_import_sync_api",
            side_effect=ImportError("no playwright"),
        ):
            with self.assertRaises(tub.BrowserUnavailable) as ctx:
                tub.PlaywrightDriver()
        self.assertEqual(ctx.exception.source, "runtime")
        self.assertIn("playwright is not installed", ctx.exception.message)


class BrowserSkipTest(unittest.TestCase):
    """Нет браузера = явный skip с причиной, а не красный прогон."""

    def test_main_skips_with_reason_when_browser_unavailable(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            stdout, stderr = io.StringIO(), io.StringIO()
            with (
                # Одиночный сеанс: opt-out схемы A/B/C (включена в конфиге).
                mock.patch.dict(
                    os.environ,
                    {"NVIDIA_API_KEY": "k" * 20, "TEST_USER_SCHEME": "0"},
                ),
                mock.patch.object(
                    tub,
                    "PlaywrightDriver",
                    side_effect=tub.BrowserUnavailable(
                        "browser runtime unavailable: chromium is not installed"
                    ),
                ),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                rc = tub.main(["--live-url", FAIN_URL, "--out-dir", tmp])
            self.assertEqual(rc, 0)
            manifest = json.loads(
                (out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["skipped"])
            self.assertEqual(manifest["stopped_reason"], "skipped")
            self.assertIn("chromium is not installed", manifest["skip_reason"])
            self.assertIsNone(manifest["error"])
            self.assertTrue(manifest["ok"])
            self.assertIn("skipped", stderr.getvalue())
            summary = json.loads(stdout.getvalue().strip().splitlines()[-1])
            self.assertTrue(summary["skipped"])
            self.assertEqual(summary["steps"], 0)

    def test_main_normal_run_is_not_skipped(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with (
                # Одиночный сеанс: opt-out схемы A/B/C (включена в конфиге).
                mock.patch.dict(os.environ, {"TEST_USER_SCHEME": "0"}),
                mock.patch.object(tub, "PlaywrightDriver", return_value=FakeDriver()),
                mock.patch.object(
                    tub,
                    "NvidiaDecisionModel",
                    return_value=FakeModel([{"action": "stop", "reason": "done"}]),
                ),
                contextlib.redirect_stdout(stdout),
            ):
                rc = tub.main(["--live-url", FAIN_URL, "--out-dir", tmp])
            self.assertEqual(rc, 0)
            summary = json.loads(stdout.getvalue().strip().splitlines()[-1])
            self.assertFalse(summary["skipped"])
            self.assertTrue(summary["ok"])
            manifest = json.loads(
                (Path(tmp) / tub.MANIFEST_NAME).read_text(encoding="utf-8")
            )
            self.assertFalse(manifest["skipped"])
            self.assertIsNone(manifest["skip_reason"])

    def test_skip_does_not_claim_or_leave_stale_trace(self) -> None:
        """Skip не объявляет trace/steps и не оставляет stale-артефакты."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            stale_trace = out_dir / tub.TRACE_NAME
            stale_trace.write_text('{"step": 9, "action": "stop"}\n', encoding="utf-8")
            stale_shot = out_dir / tub.STEPS_DIR / "step-009.png"
            stale_shot.parent.mkdir(parents=True)
            stale_shot.write_bytes(b"\x89PNG-stale")
            with (
                # Одиночный сеанс: opt-out схемы A/B/C (включена в конфиге).
                mock.patch.dict(
                    os.environ,
                    {"NVIDIA_API_KEY": "k" * 20, "TEST_USER_SCHEME": "0"},
                ),
                mock.patch.object(
                    tub,
                    "PlaywrightDriver",
                    side_effect=tub.BrowserUnavailable(
                        "browser runtime unavailable: chromium is not installed"
                    ),
                ),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                rc = tub.main(["--live-url", FAIN_URL, "--out-dir", tmp])
            self.assertEqual(rc, 0)
            manifest = json.loads(
                (out_dir / tub.MANIFEST_NAME).read_text(encoding="utf-8")
            )
            self.assertIsNone(manifest["trace_path"])
            self.assertIsNone(manifest["steps_dir"])
            self.assertFalse(stale_trace.exists())
            self.assertFalse((out_dir / tub.STEPS_DIR).exists())


class StopPageEventsTest(unittest.TestCase):
    """События страницы на stop не теряются: нет тихого ok."""

    def _run(self, driver, decisions):
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name)
        manifest = tub.run_browser_session(
            driver,
            FakeModel(decisions),
            out_dir,
            live_url=FAIN_URL,
            allowed_prefixes=[FAIN_URL],
            max_steps=4,
        )
        return manifest, read_trace(out_dir)

    def test_page_error_before_stop_is_explicit_error(self) -> None:
        driver = FakeDriver()
        driver.pending_events_data = (["boom"], ["confirm leave?"])
        manifest, steps = self._run(driver, [{"action": "stop", "reason": "done"}])
        self.assertFalse(manifest["ok"])
        self.assertEqual(manifest["stopped_reason"], "error")
        self.assertEqual(manifest["error"]["source"], "page")
        self.assertIn("boom", manifest["error"]["message"])
        stop_step = steps[1]
        self.assertEqual(stop_step["action"], "stop")
        self.assertEqual(stop_step["result"], "error")
        self.assertEqual(stop_step["observation"]["dialogs"], ["confirm leave?"])

    def test_dialogs_on_stop_are_recorded_without_error(self) -> None:
        driver = FakeDriver()
        driver.pending_events_data = ([], ["confirm leave?"])
        manifest, steps = self._run(driver, [{"action": "stop", "reason": "done"}])
        self.assertTrue(manifest["ok"])
        self.assertEqual(steps[1]["observation"]["dialogs"], ["confirm leave?"])


class ArtifactSafetyTest(unittest.TestCase):
    """Скриншот-артефакты: только относительные пути, без base64/URL/секретов."""

    def test_screenshot_refs_are_relative_opaque_paths(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = tub.run_browser_session(
                FakeDriver(),
                FakeModel(
                    [
                        {"action": "scroll", "target": "100", "reason": "down"},
                        {"action": "stop", "reason": "done"},
                    ]
                ),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=5,
            )
            self.assertTrue(manifest["ok"])
            steps = read_trace(out_dir)
            refs = [s["screenshot"] for s in steps]
            self.assertTrue(all(refs))
            for ref in refs:
                self.assertRegex(ref, r"^browser-steps/step-\d{3}\.png$")
                self.assertNotIn("?", ref)
                self.assertNotIn("@", ref)
            text = (out_dir / tub.TRACE_NAME).read_text(
                "utf-8"
            ) + (out_dir / tub.MANIFEST_NAME).read_text("utf-8")
            self.assertNotIn("data:image", text)
            self.assertNotIn("iVBOR", text)  # base64 PNG не встраивается в артефакты
            self.assertNotIn("base64", text)

    def test_error_message_secret_is_scrubbed(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = tub.run_browser_session(
                FakeDriver(),
                FakeModel(
                    [tub.BrowserUserError("action", f"page error: leaked {SECRET}")]
                ),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertFalse(manifest["ok"])
            self.assertNotIn(SECRET, json.dumps(manifest))
            self.assertNotIn(
                SECRET, (out_dir / tub.TRACE_NAME).read_text(encoding="utf-8")
            )

    def test_dialogs_are_scrubbed_in_trace(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            driver = FakeDriver()
            driver.state["dialogs"] = [f"confirm {SECRET}"]
            manifest = tub.run_browser_session(
                driver,
                FakeModel([{"action": "stop", "reason": "done"}]),
                out_dir,
                live_url=FAIN_URL,
                allowed_prefixes=[FAIN_URL],
                max_steps=4,
            )
            self.assertTrue(manifest["ok"])
            text = (out_dir / tub.TRACE_NAME).read_text(encoding="utf-8")
            self.assertIn("dialogs", text)
            self.assertNotIn(SECRET, text)

    def test_nvidia_malformed_choices_types_fail_closed(self) -> None:
        for bad_choices in ([None], 123):
            payload = json.dumps({"choices": bad_choices}).encode("utf-8")

            class FullResp:
                def __init__(self, data: bytes) -> None:
                    self._data = data

                def read(self, amt: int = -1) -> bytes:
                    return self._data if amt < 0 else self._data[:amt]

                def __enter__(self) -> "FullResp":
                    return self

                def __exit__(self, *exc: object) -> bool:
                    return False

            model_full = tub.NvidiaDecisionModel("k" * 20, timeout=5, stream=False)
            with mock.patch.object(
                urllib.request, "urlopen", return_value=FullResp(payload)
            ):
                with self.assertRaises(tub.BrowserUserError) as ctx:
                    model_full.decide({"url": FAIN_URL}, b"")
            self.assertEqual(ctx.exception.error_class, "model")
            self.assertEqual(ctx.exception.source, "provider")

            chunk = b"data: " + payload + b"\n\n"

            class StreamResp:
                def __init__(self, line: bytes) -> None:
                    self._line = line

                def __iter__(self):
                    return iter([self._line])

                def __enter__(self) -> "StreamResp":
                    return self

                def __exit__(self, *exc: object) -> bool:
                    return False

            model_stream = tub.NvidiaDecisionModel("k" * 20, timeout=5, stream=True)
            with mock.patch.object(
                urllib.request, "urlopen", return_value=StreamResp(chunk)
            ):
                with self.assertRaises(tub.BrowserUserError) as ctx2:
                    model_stream.decide({"url": FAIN_URL}, b"")
            self.assertEqual(ctx2.exception.error_class, "model")
            self.assertEqual(ctx2.exception.source, "provider")

    def test_canonicalize_url_malformed_ipv6_raises_browser_user_error(self) -> None:
        broken = "https://bob:p4ssw0rd@[::1/x?token=tok12345"
        with self.assertRaises(tub.BrowserUserError) as ctx:
            tub.canonicalize_url(broken)
        self.assertEqual(ctx.exception.error_class, "action")
        self.assertEqual(ctx.exception.source, "page")
        for leak in ("bob", "p4ssw0rd", "tok12345"):
            self.assertNotIn(leak, ctx.exception.message)



class TaskFileBoundedReadTest(unittest.TestCase):
    """Bound task-file/out-dir candidate reads in the browser driver CLI.

    task.txt/issue.json пишет недоверенный контейнер/issue: гигантский файл
    не читается в память целиком, симлинк не разыменовывается, а лимит
    включительно байт-в-байт сохраняет прежний результат.
    """

    SCHEME_SECTION = {
        "enabled": True,
        "parallel": False,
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
        "confirmation": {"min_evidence_steps": 0},
    }

    def _write_config(self, path: Path) -> Path:
        path.write_text(
            yaml.safe_dump({"test_user": {"harness2": self.SCHEME_SECTION}}),
            encoding="utf-8",
        )
        return path

    def _run_cli(self, tmp: Path, extra_args: list[str]):
        cfg = self._write_config(tmp / "fah.config.yml")
        out_dir = tmp / "out"
        seen_tasks: list[str | None] = []

        class ScriptedModel(tub.DecisionModel):
            def __init__(self) -> None:
                super().__init__()
                self.role = "A"

            def decide(self, observation, screenshot_png) -> str:
                return json.dumps({"action": "stop", "reason": f"{self.role} ok"})

            def finalize(self, prompt: str) -> str:
                return json.dumps(
                    {"confirmed": [], "unconfirmed": [], "rationale": "ok"}
                )

        def fake_model(
            api_key, *, model, timeout, stream, allowed_prefixes,
            prompt_strategy="default", task_text=None, context="",
        ):
            seen_tasks.append(task_text)
            return ScriptedModel()

        stdout, stderr = io.StringIO(), io.StringIO()
        env = {
            "TEST_USER_SCHEME_CONFIG": str(cfg),
            "TEST_USER_SCHEME": "1",
            "NVIDIA_API_KEY": "k" * 20,
        }
        with (
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.object(tub, "PlaywrightDriver", side_effect=lambda: FakeDriver()),
            mock.patch.object(tub, "NvidiaDecisionModel", side_effect=fake_model),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            os.environ.pop("TEST_USER_TASK", None)
            rc = tub.main(
                ["--live-url", FAIN_URL, "--out-dir", str(out_dir), *extra_args]
            )
        manifest = None
        manifest_path = out_dir / tub.MANIFEST_NAME
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        elif (out_dir / "harness2" / "scheme-report.json").is_file():
            manifest = json.loads(
                (out_dir / "harness2" / "scheme-report.json").read_text(
                    encoding="utf-8"
                )
            )
        return rc, manifest, seen_tasks, stdout.getvalue(), stderr.getvalue()

    def test_task_file_oversized_hits_existing_scheme_error_path(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_file = root / "task.txt"
            task_file.write_bytes(b"x" * (tub.MAX_TASK_BYTES + 1))
            rc, manifest, seen, _out, _err = self._run_cli(
                root, ["--task-file", str(task_file)]
            )
            self.assertEqual(rc, 2)
            self.assertEqual(seen, [])
            self.assertIsNotNone(manifest)
            self.assertFalse(manifest["ok"])
            self.assertEqual(manifest["error"]["class"], "action")
            self.assertEqual(manifest["error"]["source"], "config")
            self.assertIn("cannot read task file:", manifest["error"]["message"])
            self.assertIn(str(tub.MAX_TASK_BYTES), manifest["error"]["message"])

    def test_task_file_at_limit_is_accepted_byte_identical(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task = "T" * tub.MAX_TASK_BYTES
            task_file = root / "task.txt"
            task_file.write_bytes(task.encode("utf-8"))
            self.assertEqual(task_file.stat().st_size, tub.MAX_TASK_BYTES)
            rc, manifest, seen, _out, _err = self._run_cli(
                root, ["--task-file", str(task_file)]
            )
            self.assertEqual(rc, 0, manifest)
            self.assertTrue(manifest["ok"])
            # goal-кандидат B получил задание без изменений.
            self.assertIn(task, seen)

    def test_task_file_symlink_is_not_followed(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canary = root / "canary.txt"
            canary.write_text("canary-secret-task", encoding="utf-8")
            link = root / "task-link.txt"
            os.symlink(canary, link)
            rc, manifest, seen, _out, _err = self._run_cli(
                root, ["--task-file", str(link)]
            )
            self.assertEqual(rc, 2)
            self.assertEqual(seen, [])
            self.assertEqual(manifest["error"]["source"], "config")
            self.assertIn("cannot read task file:", manifest["error"]["message"])
            self.assertNotIn("canary-secret-task", json.dumps(manifest))

    def test_out_dir_issue_json_oversized_is_skipped(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            (out_dir / "issue.json").write_bytes(
                b'{"title": "' + b"x" * (tub.MAX_OUT_TASK_BYTES + 1) + b'"}'
            )
            rc, manifest, seen, _out, _err = self._run_cli(root, [])
            self.assertEqual(rc, 2)
            self.assertIsNotNone(manifest)
            self.assertFalse(manifest["ok"])
            self.assertEqual(manifest["error"]["source"], "config")
            for task_text in seen:
                self.assertIn(task_text, (None, ""))

    def test_out_dir_task_txt_symlink_is_not_followed(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            canary = root / "canary.txt"
            canary.write_text("canary-secret-task", encoding="utf-8")
            os.symlink(canary, out_dir / "task.txt")
            rc, manifest, seen, out, err = self._run_cli(root, [])
            self.assertEqual(rc, 2)
            self.assertIsNotNone(manifest)
            self.assertFalse(manifest["ok"])
            for task_text in seen:
                self.assertNotIn("canary-secret-task", str(task_text))
            artifacts = json.dumps(manifest) + out + err
            for path in out_dir.rglob("*"):
                if path.is_file() and not path.is_symlink():
                    artifacts += path.read_text(encoding="utf-8", errors="replace")
            self.assertNotIn("canary-secret-task", artifacts)

    def test_out_dir_issue_json_at_limit_is_read_byte_identical(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            title = "T" * 100
            prefix = f'{{"title": "{title}", "body": "'
            suffix = '"}'
            pad = tub.MAX_OUT_TASK_BYTES - len(prefix) - len(suffix)
            body = "b" * pad
            payload = prefix + body + suffix
            self.assertEqual(len(payload.encode("utf-8")), tub.MAX_OUT_TASK_BYTES)
            (out_dir / "issue.json").write_bytes(payload.encode("utf-8"))
            rc, manifest, seen, _out, _err = self._run_cli(root, [])
            self.assertEqual(rc, 0, manifest)
            expected = f"# {title}\n\n{body}"
            self.assertIn(expected, seen)

    def test_read_bounded_bytes_rejects_non_regular_and_oversize(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(OSError):
                tub._read_bounded_bytes(root, 10, what="dir")
            big = root / "big.bin"
            big.write_bytes(b"y" * 11)
            with self.assertRaises(OSError) as ctx:
                tub._read_bounded_bytes(big, 10, what="big.bin")
            self.assertEqual(ctx.exception.errno, 27)  # EFBIG
            exact = root / "exact.bin"
            exact.write_bytes(b"y" * 10)
            self.assertEqual(
                tub._read_bounded_bytes(exact, 10, what="exact.bin"), b"y" * 10
            )
            link = root / "link.bin"
            os.symlink(exact, link)
            with self.assertRaises(OSError):
                tub._read_bounded_bytes(link, 10, what="link.bin")


if __name__ == "__main__":
    unittest.main()
