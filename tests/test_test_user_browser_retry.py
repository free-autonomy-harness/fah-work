"""Retry/backoff провайдера NVIDIA в browser test-user (scripts/test_user_browser.py).

Живой кейс 2026-12-31 (runs 53052815423/53053471999): NVIDIA отдавал HTTP 429
на решения/vision, и NvidiaDecisionModel сразу конвертировал 429 в
BrowserUserError("transport"), роняя кандидата/шаг. Канон scripts/test_user.py
(RETRYABLE_HTTP_STATUS, Retry-After, _backoff_delay): transient 429/5xx и
таймаут/сетевые ошибки повторяем ограниченно (по умолчанию 2 попытки = один
явный повтор, без плотного retry-loop), с паузой; после исчерпания —
fail-closed BrowserUserError("transport", ...).

Все тесты герметичны: urlopen мокается, tub._sleep патчится (реальных пауз
нет), сеть не используется.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import test_user_browser as tub  # noqa: E402

SECRET = "nvapi-" + "retrysecret1234567890"
OBS = {"url": tub.DEFAULT_ALLOWED_PREFIXES[0]}


def _http_error(
    status: int,
    reason: str = "Too Many Requests",
    headers: dict | None = None,
) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        tub.NVIDIA_URL, status, reason, headers or {}, io.BytesIO(b"")
    )


class _StreamResp:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _stream_ok() -> "_StreamResp":
    return _StreamResp(
        [
            b'data: {"choices":[{"delta":{"content":"{\\"action\\":\\"stop\\"}"}}]}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
            b"data: [DONE]\n\n",
        ]
    )


class _FullResp:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self, amt: int = -1) -> bytes:
        return self._payload if amt < 0 else self._payload[:amt]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _full_ok() -> _FullResp:
    payload = json.dumps(
        {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}
    ).encode("utf-8")
    return _FullResp(payload)


class _FakeSleep:
    """Инжектируемая пауза: копит аргументы, реального time.sleep нет."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


class BrowserProviderRetryTest(unittest.TestCase):
    def _model(self, **kw) -> tub.NvidiaDecisionModel:
        # Паузы в тестах не спят: tub._sleep патчится на _FakeSleep.
        return tub.NvidiaDecisionModel(
            SECRET,
            model="nvidia/nemotron-3-ultra-550b-a55b",
            timeout=5,
            **kw,
        )

    def _run_decide(self, side_effect, *, model=None):
        sleep = _FakeSleep()
        stderr = io.StringIO()
        model = model or self._model()
        with (
            mock.patch.object(tub, "_sleep", sleep),
            mock.patch.object(urllib.request, "urlopen", side_effect=side_effect),
            contextlib.redirect_stderr(stderr),
        ):
            raw = model.decide(OBS, b"")
        return raw, sleep, stderr.getvalue()

    def test_429_then_success_retries_once_with_backoff(self) -> None:
        err = _http_error(429)
        calls = {"n": 0}

        def side_effect(*_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise err
            return _stream_ok()

        raw, sleep, stderr = self._run_decide(side_effect)
        self.assertEqual(tub.parse_decision(raw)["action"], "stop")
        self.assertEqual(calls["n"], 2)
        # Один явный повтор с экспоненциальной паузой от базы (2s).
        self.assertEqual(sleep.calls, [tub.BROWSER_RETRY_BACKOFF_SECONDS])
        self.assertIn("HTTP 429", stderr)
        self.assertNotIn(SECRET, stderr)

    def test_429_exhausts_attempts_then_transport_error(self) -> None:
        err = _http_error(429)
        calls = {"n": 0}

        def side_effect(*_a, **_kw):
            calls["n"] += 1
            raise err

        sleep = _FakeSleep()
        stderr = io.StringIO()
        with (
            mock.patch.object(tub, "_sleep", sleep),
            mock.patch.object(urllib.request, "urlopen", side_effect=side_effect),
            contextlib.redirect_stderr(stderr),
        ):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                self._model().decide(OBS, b"")
        self.assertEqual(ctx.exception.error_class, "transport")
        self.assertEqual(ctx.exception.source, "provider")
        self.assertIn("HTTP 429", ctx.exception.message)
        self.assertEqual(calls["n"], tub.BROWSER_RETRY_ATTEMPTS)
        # Пауз столько, сколько повторов (после последней попытки паузы нет).
        self.assertEqual(len(sleep.calls), tub.BROWSER_RETRY_ATTEMPTS - 1)
        self.assertNotIn(SECRET, stderr.getvalue())

    def test_retry_after_seconds_is_respected_and_capped(self) -> None:
        err = _http_error(429, headers={"Retry-After": "120"})
        calls = {"n": 0}

        def side_effect(*_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise err
            return _stream_ok()

        _raw, sleep, _stderr = self._run_decide(side_effect)
        # Retry-After больше потолка — режется BROWSER_RETRY_BACKOFF_CAP_SECONDS.
        self.assertEqual(sleep.calls, [tub.BROWSER_RETRY_BACKOFF_CAP_SECONDS])

    def test_retry_after_below_cap_used_when_above_backoff(self) -> None:
        err = _http_error(503, "Service Unavailable", headers={"Retry-After": "7"})
        calls = {"n": 0}

        def side_effect(*_a, **_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise err
            return _FullResp(
                json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"content": '{"action":"stop"}'},
                            }
                        ]
                    }
                ).encode("utf-8")
            )

        _raw, sleep, _stderr = self._run_decide(side_effect, model=self._model(stream=False))
        self.assertEqual(sleep.calls, [7.0])

    def test_5xx_is_retryable_in_both_stream_and_non_stream(self) -> None:
        for stream, ok_factory in ((True, _stream_ok), (False, _full_ok)):
            with self.subTest(stream=stream):
                calls = {"n": 0}

                def side_effect(*_a, **_kw):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise _http_error(502, "Bad Gateway")
                    return ok_factory()

                sleep = _FakeSleep()
                model = self._model(stream=stream)
                with (
                    mock.patch.object(tub, "_sleep", sleep),
                    mock.patch.object(urllib.request, "urlopen", side_effect=side_effect),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    if stream:
                        raw = model.decide(OBS, b"")
                        self.assertEqual(tub.parse_decision(raw)["action"], "stop")
                    else:
                        self.assertEqual(model.finalize("hi"), "ok")
                self.assertEqual(calls["n"], 2)
                self.assertEqual(len(sleep.calls), 1)

    def test_timeout_and_network_are_retryable(self) -> None:
        for exc in (TimeoutError("t"), urllib.error.URLError("dns boom")):
            with self.subTest(exc=type(exc).__name__):
                calls = {"n": 0}

                def side_effect(*_a, _exc=exc, **_kw):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise _exc
                    return _stream_ok()

                raw, sleep, _stderr = self._run_decide(side_effect)
                self.assertEqual(tub.parse_decision(raw)["action"], "stop")
                self.assertEqual(calls["n"], 2)
                self.assertEqual(len(sleep.calls), 1)

    def test_permanent_4xx_not_retried(self) -> None:
        for status in (400, 401, 403, 404):
            with self.subTest(status=status):
                calls = {"n": 0}

                def side_effect(*_a, _status=status, **_kw):
                    calls["n"] += 1
                    raise _http_error(_status, "Client Error")

                with self.assertRaises(tub.BrowserUserError) as ctx:
                    self._run_decide(side_effect)
                self.assertEqual(ctx.exception.error_class, "transport")
                self.assertIn(f"HTTP {status}", ctx.exception.message)
                self.assertEqual(calls["n"], 1)

    def test_non_stream_error_not_retried(self) -> None:
        # Обрыв потока без finish_reason — это класс non_stream, не transient
        # HTTP: повтор не делаем (иначе маскируем Inkling-сбой).
        class ShortStream:
            def __iter__(self):
                return iter([b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'])

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        calls = {"n": 0}

        def side_effect(*_a, **_kw):
            calls["n"] += 1
            return ShortStream()

        with self.assertRaises(tub.BrowserUserError) as ctx:
            self._run_decide(side_effect)
        self.assertEqual(ctx.exception.error_class, "non_stream")
        self.assertEqual(calls["n"], 1)

    def test_retry_attempts_can_be_overridden_per_model(self) -> None:
        calls = {"n": 0}

        def side_effect(*_a, **_kw):
            calls["n"] += 1
            raise _http_error(500, "Internal Server Error")

        sleep = _FakeSleep()
        model = self._model(retry_attempts=3, retry_backoff_seconds=0.5)
        with (
            mock.patch.object(tub, "_sleep", sleep),
            mock.patch.object(urllib.request, "urlopen", side_effect=side_effect),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(tub.BrowserUserError) as ctx:
                model.finalize("hi")
        self.assertEqual(ctx.exception.error_class, "transport")
        self.assertEqual(calls["n"], 3)
        # Экспонента 0.5s, 1.0s (без реального сна).
        self.assertEqual(sleep.calls, [0.5, 1.0])


class RetryHelpersTest(unittest.TestCase):
    def test_default_attempts_is_single_explicit_retry(self) -> None:
        # Владелец: «429/free-limit → одна явная замена/повтор, без плотного
        # retry-loop». Дефолт — 2 попытки (первичная + один повтор).
        self.assertEqual(tub.BROWSER_RETRY_ATTEMPTS, 2)
        self.assertIn(429, tub.RETRYABLE_HTTP_STATUS)
        self.assertIn(503, tub.RETRYABLE_HTTP_STATUS)

    def test_retry_delay_is_capped_and_uses_retry_after(self) -> None:
        delay = tub._retry_delay(1, None, base=2.0, cap=10.0)
        self.assertEqual(delay, 2.0)
        self.assertEqual(tub._retry_delay(2, None, base=2.0, cap=10.0), 4.0)
        self.assertEqual(tub._retry_delay(5, None, base=2.0, cap=10.0), 10.0)
        self.assertEqual(tub._retry_delay(1, 7.0, base=2.0, cap=10.0), 7.0)
        self.assertEqual(tub._retry_delay(1, 120.0, base=2.0, cap=10.0), 10.0)
        # Retry-After меньше экспоненты не сокращает паузу.
        self.assertEqual(tub._retry_delay(2, 1.0, base=2.0, cap=10.0), 4.0)

    def test_env_number_ignores_garbage_and_clamps(self) -> None:
        # Канон test_user._env_number: мусор/пустое → дефолт, значение режется
        # в [low, high]; env-имена читаются с алиасом HARNESS_TEST_USER_BROWSER_*.
        with mock.patch.dict(os.environ, {"X_RETRY": "abc"}, clear=False):
            self.assertEqual(
                tub._env_number(("X_RETRY",), 2, low=1, high=5), 2
            )
        with mock.patch.dict(os.environ, {"X_RETRY": "99"}, clear=False):
            self.assertEqual(
                tub._env_number(("X_RETRY",), 2, low=1, high=5), 5.0
            )
        with mock.patch.dict(os.environ, {"X_RETRY": "0.5"}, clear=False):
            self.assertEqual(
                tub._env_number(("X_RETRY",), 2, low=1, high=5), 1.0
            )
        with mock.patch.dict(os.environ, {"X_RETRY": "3"}, clear=False):
            self.assertEqual(
                tub._env_number(("X_RETRY",), 2, low=1, high=5), 3.0
            )

    def test_retry_after_parser_matches_test_user_canon(self) -> None:
        err = _http_error(429, headers={"Retry-After": "3.5"})
        self.assertEqual(tub._retry_after_seconds(err), 3.5)
        self.assertEqual(
            tub._retry_after_seconds(_http_error(429, headers={"Retry-After": "-5"})),
            0.0,
        )
        self.assertIsNone(
            tub._retry_after_seconds(_http_error(429, headers={"Retry-After": "soon"}))
        )
        self.assertIsNone(tub._retry_after_seconds(TimeoutError("t")))


if __name__ == "__main__":
    unittest.main()
