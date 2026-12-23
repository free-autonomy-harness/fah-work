"""Retry/backoff и бюджет review-цепочки test-user (design 2026-12-19).

Все тесты герметичны: fake transport (nvidia_vision_call), fake clock
(_now/_sleep), никаких реальных sleep; сеть только там, где urlopen
preflight явно патчится.
"""
from __future__ import annotations

import io
import http.client
import os
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import test_user as tu  # noqa: E402


def _http_error(
    status: int,
    body: str = "",
    headers: dict | None = None,
) -> urllib.error.HTTPError:
    fp = io.BytesIO(body.encode("utf-8")) if body else None
    return urllib.error.HTTPError(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        status,
        f"HTTP {status}",
        headers or {},
        fp,
    )


class _FakeResponse:
    """Ответ urlopen как контекст-менеджер: read() отдаёт payload или exc."""

    def __init__(self, payload: bytes = b"", exc: BaseException | None = None) -> None:
        self.payload = payload
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> bool:
        return False

    def read(self) -> bytes:
        if self.exc is not None:
            raise self.exc
        return self.payload


class FakeClock:
    """Монотонные часы: sleep двигает время, стоимость вызова задаёт тест."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def now_fn(self) -> float:
        return self.now

    def sleep_fn(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeTransport:
    """side_effect-подобная очередь исходов с записью model/timeout/at."""

    def __init__(self, clock: FakeClock, outcomes: list, cost=None) -> None:
        self.clock = clock
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []
        self.cost = cost  # callable(timeout) -> seconds, двигает часы

    def __call__(
        self, api_key, *, prompt, issue_text, screenshots,
        evidence="", model, timeout=180,
    ):
        self.calls.append({"model": model, "timeout": timeout, "at": self.clock.now})
        if self.cost is not None:
            self.clock.advance(self.cost(timeout))
        value = self.outcomes.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value


class _ReviewChainTestBase(unittest.TestCase):
    """Общие hermetic-фикстуры; breaker по умолчанию выключен (0).

    Circuit breaker проверяется отдельным классом ReviewCircuitBreakerTest,
    чтобы retry/бюджетные тесты не обрывались раньше времени.
    """

    BREAKER_THRESHOLD = 0

    def setUp(self) -> None:
        self.clock = FakeClock()
        self._patchers: list = []
        self._patch("_now", self.clock.now_fn)
        self._patch("_sleep", self.clock.sleep_fn)
        self._patch("ATTEMPT_TIMEOUT_SECONDS", 90)
        self._patch("REVIEW_ATTEMPTS", 2)
        self._patch("BACKOFF_BASE_SECONDS", 2.0)
        self._patch("BACKOFF_CAP_SECONDS", 10.0)
        self._patch("REVIEW_CHAIN_BUDGET_SECONDS", 720)
        self._patch("REVIEW_BREAKER_THRESHOLD", self.BREAKER_THRESHOLD)

    def _patch(self, name: str, value) -> None:
        patcher = mock.patch.object(tu, name, value)
        patcher.start()
        self._patchers.append(patcher)

    def tearDown(self) -> None:
        for patcher in reversed(self._patchers):
            patcher.stop()

    def run_chain(
        self,
        outcomes: list,
        *,
        models: tuple[str, ...] = ("m",),
        budget: float | None = None,
        cost=None,
        is_valid=None,
        preflight: bool = False,
        api_key: str = "key",
    ):
        transport = FakeTransport(self.clock, outcomes, cost)
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=transport):
            result = tu.review_with_fallback(
                api_key, prompt="p", issue_text="i", screenshots=[], html=b"",
                models=list(models), is_valid=is_valid,
                budget_seconds=budget, preflight=preflight,
            )
        return transport, result

    def run_chain_failing(
        self,
        outcomes: list,
        *,
        models: tuple[str, ...] = ("m",),
        budget: float | None = None,
        cost=None,
        is_valid=None,
        api_key: str = "key",
    ):
        transport = FakeTransport(self.clock, outcomes, cost)
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=transport):
            with self.assertRaises(RuntimeError) as ctx:
                tu.review_with_fallback(
                    api_key, prompt="p", issue_text="i", screenshots=[], html=b"",
                    models=list(models), is_valid=is_valid, budget_seconds=budget,
                )
        return transport, ctx.exception


class ReviewRetryTest(_ReviewChainTestBase):
    # 1
    def test_503_retries_same_model_then_succeeds(self) -> None:
        transport, (content, used, errors) = self.run_chain(
            [_http_error(503), "ok"],
        )
        self.assertEqual(content, "ok")
        self.assertEqual(used, "m")
        self.assertEqual([call["model"] for call in transport.calls], ["m", "m"])
        self.assertEqual(self.clock.sleeps, [2.0])
        self.assertEqual(errors, [])

    # 2
    def test_timeout_exhausts_attempts_then_next_model(self) -> None:
        transport, (content, used, errors) = self.run_chain(
            [TimeoutError(), TimeoutError(), "ok"], models=("a", "b"),
        )
        self.assertEqual(used, "b")
        self.assertEqual([call["model"] for call in transport.calls], ["a", "a", "b"])
        self.assertTrue(all(call["timeout"] <= 90 for call in transport.calls))
        self.assertEqual(self.clock.sleeps, [2.0])
        self.assertTrue(any("timeout" in error for error in errors))

    # 3
    def test_410_skips_without_retry_and_retires_duplicate(self) -> None:
        transport, (content, used, errors) = self.run_chain(
            [_http_error(410, '{"detail": "model EOL 2026-12-15"}'), "ok"],
            models=("a", "a", "b"),
        )
        self.assertEqual(used, "b")
        # повторный дубль a после 410 не зовётся
        self.assertEqual([call["model"] for call in transport.calls], ["a", "b"])
        self.assertEqual(self.clock.sleeps, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("410", errors[0])
        self.assertIn("EOL", errors[0])

    # 4
    def test_all_models_failed_is_actionable_and_redacted(self) -> None:
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-supersecret-123"}):
            with self.assertRaises(RuntimeError) as ctx:
                self.run_chain(
                    [
                        _http_error(503),
                        TimeoutError(),
                        _http_error(410, '{"detail": "gone nvapi-supersecret-123"}'),
                        _http_error(429),
                        _http_error(429),
                    ],
                    models=("a", "b", "c"),
                )
        message = str(ctx.exception)
        for model in ("a", "b", "c"):
            self.assertIn(model, message)
        for reason in ("HTTP 503", "timeout", "HTTP 410", "HTTP 429"):
            self.assertIn(reason, message)
        self.assertIn("NVIDIA_API_KEY", message)
        self.assertNotIn("supersecret", message)

    # 5
    def test_chain_budget_is_enforced(self) -> None:
        transport = FakeTransport(
            self.clock, [TimeoutError()] * 20, lambda timeout: timeout,
        )
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=transport):
            with self.assertRaises(RuntimeError) as ctx:
                tu.review_with_fallback(
                    "key", prompt="p", issue_text="i", screenshots=[], html=b"",
                    models=["a", "b", "c", "d"], budget_seconds=200,
                )
        self.assertLessEqual(self.clock.now, 200)
        self.assertTrue(all(call["at"] < 200 for call in transport.calls))
        self.assertLessEqual(sum(self.clock.sleeps), 200)
        self.assertEqual([call["model"] for call in transport.calls], ["a", "a", "b"])
        self.assertIn("budget", str(ctx.exception))

    # 6
    def test_attempt_timeout_shrinks_to_remaining_budget(self) -> None:
        transport, (content, used, errors) = self.run_chain(
            [TimeoutError(), "ok"], budget=120, cost=lambda timeout: timeout,
        )
        self.assertEqual(used, "m")
        self.assertEqual(len(transport.calls), 2)
        self.assertLessEqual(transport.calls[1]["timeout"], 30)

    # 7
    def test_retry_after_is_capped(self) -> None:
        transport, (content, used, errors) = self.run_chain(
            [_http_error(429, headers={"Retry-After": "120"}), "ok"],
        )
        self.assertEqual(used, "m")
        self.assertEqual(self.clock.sleeps, [10.0])

    # 8
    def test_401_is_permanent_and_preflight_401_fails_fast(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            self.run_chain([_http_error(401, '{"detail": "invalid key"}')])
        self.assertIn("NVIDIA_API_KEY", str(ctx.exception))
        with mock.patch.object(
            tu, "preflight_models",
            side_effect=RuntimeError(
                "NVIDIA API key rejected (HTTP 401) by preflight; "
                "check NVIDIA_API_KEY / secret slot / quota"
            ),
        ), mock.patch.object(tu, "nvidia_vision_call") as call:
            with self.assertRaisesRegex(RuntimeError, "key rejected"):
                tu.review_with_fallback(
                    "key", prompt="p", issue_text="i", screenshots=[], html=b"",
                    models=["m"], preflight=True,
                )
            call.assert_not_called()

    # 9
    def test_preflight_fail_open_keeps_chain(self) -> None:
        stderr = io.StringIO()
        with mock.patch.object(
            tu.urllib.request, "urlopen",
            side_effect=urllib.error.URLError("dns boom"),
        ), mock.patch.object(sys, "stderr", stderr):
            transport, (content, used, errors) = self.run_chain(
                ["ok"], preflight=True,
            )
        self.assertEqual(used, "m")
        self.assertEqual(content, "ok")
        preflight_lines = [
            line for line in stderr.getvalue().splitlines() if "preflight" in line
        ]
        self.assertEqual(len(preflight_lines), 1)

    # 10
    def test_success_first_attempt_no_sleep(self) -> None:
        transport, (content, used, errors) = self.run_chain(["ok"])
        self.assertEqual(used, "m")
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(self.clock.sleeps, [])

    # 11
    def test_http_error_detail_extracts_and_redacts(self) -> None:
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-env-secret-value"}):
            detail = tu._http_error_detail(_http_error(
                410,
                '{"detail": "model EOL; auth nvapi-env-secret-value", '
                '"key": "nvapi-body-secret"}',
            ))
        self.assertIn("EOL", detail)
        self.assertNotIn("secret", detail)
        self.assertNotIn("nvapi-body-secret", detail)

    # 12
    def test_url_error_is_retried(self) -> None:
        transport, (content, used, errors) = self.run_chain(
            [
                urllib.error.URLError("boom"),
                urllib.error.URLError("boom"),
                "ok",
            ],
            models=("a", "b"),
        )
        self.assertEqual(used, "b")
        self.assertEqual([call["model"] for call in transport.calls], ["a", "a", "b"])
        self.assertEqual(self.clock.sleeps, [2.0])

    # 13
    def test_review_budget_fits_job_timeout(self) -> None:
        # Худший случай: review-бюджет + скриншоты + live + SPEC merge + API.
        other_steps = 240 + 45 + 240 + 120
        self.assertLess(tu.REVIEW_CHAIN_BUDGET_SECONDS + other_steps, 45 * 60)

    # 14
    def test_http_error_detail_redacts_non_nvapi_env_secret(self) -> None:
        # Секрет не в формате nvapi-…: его ловит только redact(), не regex-маска.
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "sk-live-plain-secret-42"}):
            detail = tu._http_error_detail(_http_error(
                410, '{"detail": "auth failed for sk-live-plain-secret-42"}',
            ))
        self.assertIn("auth failed", detail)
        self.assertNotIn("sk-live-plain-secret-42", detail)

    # 15
    def test_preflight_401_403_fails_closed_via_urlopen(self) -> None:
        # Настоящий preflight_models: HTTPError из urlopen, без патча функции.
        for status in (401, 403):
            with self.subTest(status=status), mock.patch.object(
                tu.urllib.request, "urlopen",
                side_effect=_http_error(status, '{"detail": "invalid key"}'),
            ), mock.patch.object(tu, "nvidia_vision_call") as call:
                with self.assertRaisesRegex(RuntimeError, "key rejected"):
                    tu.review_with_fallback(
                        "key", prompt="p", issue_text="i", screenshots=[], html=b"",
                        models=["m"], preflight=True,
                    )
                call.assert_not_called()

    # 16
    def test_preflight_fail_open_on_broken_models_response(self) -> None:
        # Битый (не-UTF8) и недокачанный ответ /v1/models не должны ронять
        # review: UnicodeDecodeError и HTTPException ловятся, цепочка идёт.
        # Payload без BOM: b"\xff\xfe" -- это UTF-16 BOM, json.loads декодирует
        # его в пустую строку и кидает JSONDecodeError, который ловится и без
        # UnicodeDecodeError в except. b'{"data": "\xff"}' реально падает
        # UnicodeDecodeError на utf-8-декоде тела ответа.
        cases = {
            "unicode": (
                _FakeResponse(payload=b'{"data": "\xff"}'),
                "UnicodeDecodeError",
            ),
            "incomplete": (
                _FakeResponse(exc=http.client.IncompleteRead(b"partial")),
                "IncompleteRead",
            ),
        }
        for name, (response, error_name) in cases.items():
            stderr = io.StringIO()
            with self.subTest(case=name), mock.patch.object(
                tu.urllib.request, "urlopen", return_value=response,
            ), mock.patch.object(sys, "stderr", stderr):
                transport, (content, used, errors) = self.run_chain(
                    ["ok"], preflight=True,
                )
            self.assertEqual((content, used), ("ok", "m"))
            log = stderr.getvalue()
            self.assertIn("continuing (fail-open)", log)
            self.assertIn(error_name, log)


class ReviewCircuitBreakerTest(_ReviewChainTestBase):
    """Fast-fail: breaker ведётся per model (2 сбоя одной модели открывают её)."""

    BREAKER_THRESHOLD = 2

    # 1
    def test_two_consecutive_503_open_only_that_model_and_next_succeeds(self) -> None:
        # Per-model: 2 подряд 503 у a открывают ТОЛЬКО a (её оставшиеся
        # попытки не жжём), цепь идёт к b, успех b даёт вердикт без abort.
        transport, (content, used, errors) = self.run_chain(
            [_http_error(503, '{"detail": "service down"}'), _http_error(503), "ok"],
            models=("a", "b", "c"),
        )
        self.assertEqual((content, used), ("ok", "b"))
        self.assertEqual([call["model"] for call in transport.calls], ["a", "a", "b"])
        self.assertEqual(len(errors), 1)
        self.assertIn("a:", errors[0])
        self.assertIn("HTTP 503", errors[0])
        # Один backoff между попытками a; после открытия breaker'а a sleep нет.
        self.assertEqual(self.clock.sleeps, [2.0])

    # 2
    def test_single_503_keeps_normal_retry_path(self) -> None:
        transport, (content, used, errors) = self.run_chain([_http_error(503), "ok"])
        self.assertEqual((content, used, errors), ("ok", "m", []))
        self.assertEqual([call["model"] for call in transport.calls], ["m", "m"])
        self.assertEqual(self.clock.sleeps, [2.0])

    # 3
    def test_all_models_open_aborts_after_list(self) -> None:
        # Каждая модель получает 2 подряд timeout и открывается; когда
        # открывать больше некого, цепь обрывается глобальным abort'ом.
        transport, exc = self.run_chain_failing(
            [TimeoutError()] * 8,
            models=("a", "b", "c", "d"),
            cost=lambda timeout: 10,
        )
        message = str(exc)
        self.assertEqual(
            [call["model"] for call in transport.calls],
            ["a", "a", "b", "b", "c", "c", "d", "d"],
        )
        self.assertIn("timeout", message)
        self.assertIn("circuit breaker", message)
        self.assertIn("consecutive failures:", message)
        for model in ("a", "b", "c", "d"):
            self.assertIn(f"{model}:", message)
        self.assertNotIn("not tried (circuit breaker open)", message)
        self.assertLess(self.clock.now, tu.REVIEW_CHAIN_BUDGET_SECONDS)

    # 4
    def test_429_is_not_a_breaker_signal(self) -> None:
        transport, (content, used, errors) = self.run_chain(
            [_http_error(429), _http_error(429), "ok"], models=("a", "b"),
        )
        self.assertEqual(used, "b")
        self.assertEqual([call["model"] for call in transport.calls], ["a", "a", "b"])
        self.assertTrue(any("429" in error for error in errors))

    # 5
    def test_410_between_provider_failures_resets_streak(self) -> None:
        transport, (content, used, errors) = self.run_chain(
            [_http_error(503), _http_error(410), "ok"], models=("a", "b"),
        )
        self.assertEqual(used, "b")
        self.assertEqual([call["model"] for call in transport.calls], ["a", "a", "b"])
        self.assertTrue(any("410" in error for error in errors))

    # 6
    def test_breaker_error_redacts_keys(self) -> None:
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "sk-live-plain-secret-42"}):
            _, exc = self.run_chain_failing(
                [
                    _http_error(503, '{"detail": "down for sk-live-plain-secret-42"}'),
                    _http_error(503, '{"detail": "still nvapi-body-secret"}'),
                ],
                models=("a", "b"),
            )
        message = str(exc)
        self.assertIn("HTTP 503", message)
        self.assertNotIn("sk-live-plain-secret-42", message)
        self.assertNotIn("nvapi-body-secret", message)

    # 7
    def test_breaker_disabled_by_zero_threshold(self) -> None:
        with mock.patch.object(tu, "REVIEW_BREAKER_THRESHOLD", 0):
            transport, (content, used, errors) = self.run_chain(
                [_http_error(503), _http_error(503), "ok"], models=("a", "b"),
            )
        self.assertEqual(used, "b")
        self.assertEqual([call["model"] for call in transport.calls], ["a", "a", "b"])

    # 8
    def test_url_error_is_not_a_breaker_signal_and_resets_streak(self) -> None:
        # URLError: retryable, но не 5xx/timeout → breaker не считает и сбрасывает
        # streak. Мутации «network считается» и «streak не сбрасывается» ловятся
        # тем, что второй 503 (модель b) не должен открыть breaker.
        transport, (content, used, errors) = self.run_chain(
            [
                _http_error(503),
                urllib.error.URLError("dns boom"),
                _http_error(503),
                "ok",
            ],
            models=("a", "b"),
        )
        self.assertEqual((content, used), ("ok", "b"))
        self.assertEqual(
            [call["model"] for call in transport.calls], ["a", "a", "b", "b"],
        )
        self.assertTrue(any("network" in error for error in errors))

    # 9
    def test_connection_error_is_not_a_breaker_signal_and_resets_streak(self) -> None:
        # ConnectionError (OSError) классифицируется как permanent, но это
        # по-прежнему не недоступность провайдера: breaker её не считает и
        # сбрасывает streak.
        transport, (content, used, errors) = self.run_chain(
            [
                _http_error(503),
                ConnectionError("connection reset"),
                _http_error(503),
                "ok",
            ],
            models=("a", "b"),
        )
        self.assertEqual((content, used), ("ok", "b"))
        self.assertEqual(
            [call["model"] for call in transport.calls], ["a", "a", "b", "b"],
        )

    # 10
    def test_401_and_403_reset_streak(self) -> None:
        # 401/403: endpoint ответил (ключ отклонён) → streak сброшен, breaker
        # не открывается на следующем 503.
        for status in (401, 403):
            with self.subTest(status=status):
                transport, (content, used, errors) = self.run_chain(
                    [
                        _http_error(503),
                        _http_error(status),
                        _http_error(503),
                        "ok",
                    ],
                    models=("a", "b"),
                )
                self.assertEqual((content, used), ("ok", "b"))
                self.assertEqual(
                    [call["model"] for call in transport.calls],
                    ["a", "a", "b", "b"],
                )

    # 11
    def test_answered_response_with_empty_content_resets_streak(self) -> None:
        # HTTP 200 с пустым content: endpoint ответил → streak сброшен.
        transport, (content, used, errors) = self.run_chain(
            [_http_error(503), "", _http_error(503), "ok"],
            models=("a", "b"),
        )
        self.assertEqual((content, used), ("ok", "b"))
        self.assertTrue(any("empty content" in error for error in errors))

    # 12
    def test_unparseable_verdict_resets_streak(self) -> None:
        transport, (content, used, errors) = self.run_chain(
            [_http_error(503), "garbage", _http_error(503), "ok"],
            models=("a", "b"),
            is_valid=lambda text: text == "ok",
        )
        self.assertEqual((content, used), ("ok", "b"))
        self.assertTrue(any("unparseable verdict" in error for error in errors))

    # 13
    def test_streak_is_per_model_not_shared(self) -> None:
        # Один 5xx от a и один от b НЕ открывают breaker: streak у каждой
        # модели свой. Цепь доходит до c и получает вердикт.
        with mock.patch.object(tu, "REVIEW_ATTEMPTS", 1):
            transport, (content, used, errors) = self.run_chain(
                [_http_error(503), _http_error(503), "ok"],
                models=("a", "b", "c"),
            )
        self.assertEqual((content, used), ("ok", "c"))
        self.assertEqual([call["model"] for call in transport.calls], ["a", "b", "c"])

    # 14
    def test_url_error_with_timeout_reason_trips_breaker_on_single_model_chain(self) -> None:
        # Connect-timeout приходит как URLError(reason=timeout), а не
        # TimeoutError: breaker обязан засчитать его как недоступность.
        # Одноэлементная цепь остаётся fail-closed: 2 сбоя → abort.
        for reason in (TimeoutError("timed out"), "timed out"):
            with self.subTest(reason=reason):
                transport, exc = self.run_chain_failing(
                    [urllib.error.URLError(reason)] * 2 + ["ok"],
                    models=("a",),
                )
                self.assertEqual(
                    [call["model"] for call in transport.calls], ["a", "a"],
                )
                self.assertIn("circuit breaker", str(exc))

    # 15
    def test_breaker_failures_reset_with_streak(self) -> None:
        # Несоседние сбои до сброса streak не должны попадать в
        # "consecutive failures" открывшегося breaker'а.
        scenarios = {
            "429": {
                "outcomes": [
                    _http_error(503), _http_error(429),
                    _http_error(503), _http_error(503),
                ],
            },
            "empty content": {
                "outcomes": [
                    _http_error(503), "",
                    _http_error(503), _http_error(503),
                ],
            },
            "unparseable verdict": {
                "outcomes": [
                    _http_error(503), "garbage",
                    _http_error(503), _http_error(503),
                ],
                "is_valid": lambda text: False,
            },
        }
        for name, kwargs in scenarios.items():
            with self.subTest(case=name):
                _, exc = self.run_chain_failing(models=("a", "b"), **kwargs)
                message = str(exc)
                self.assertIn("circuit breaker", message)
                failures_line = next(
                    line.strip() for line in message.splitlines()
                    if "consecutive failures:" in line
                )
                self.assertEqual(
                    failures_line, "consecutive failures: b: HTTP 503 ×2",
                )

    # 16
    def test_single_model_chain_two_503_abort_as_before(self) -> None:
        # Одноэлементная цепь (живой DEFAULT_MODEL_CHAIN после #104) остаётся
        # fail-closed: 2 сбоя единственной модели → abort, как до per-model.
        transport, exc = self.run_chain_failing(
            [_http_error(503), _http_error(503), "ok"], models=("only",),
        )
        self.assertEqual(
            [call["model"] for call in transport.calls], ["only", "only"],
        )
        self.assertIn("circuit breaker", str(exc))

    # 17
    def test_non_provider_outcome_resets_streak_for_that_model(self) -> None:
        # Дубль модели a в списке: 503, non-provider, 503, 503. Non-provider
        # сбрасывает streak ИМЕННО a, поэтому второй визит открывает a ровно
        # на двух 503 (4 вызова), а не на первом же (3 вызова).
        cases = {
            "429": (_http_error(429), None),
            "network error": (urllib.error.URLError("dns boom"), None),
            "empty content": ("", None),
            "unparseable verdict": ("garbage", lambda text: text == "ok"),
        }
        for name, (outcome, is_valid) in cases.items():
            with self.subTest(case=name):
                transport, exc = self.run_chain_failing(
                    [_http_error(503), outcome, _http_error(503), _http_error(503)],
                    models=("a", "a"),
                    is_valid=is_valid,
                )
                self.assertEqual(
                    [call["model"] for call in transport.calls],
                    ["a", "a", "a", "a"],
                )
                message = str(exc)
                self.assertIn("circuit breaker", message)
                failures_line = next(
                    line.strip() for line in message.splitlines()
                    if "consecutive failures:" in line
                )
                self.assertEqual(
                    failures_line, "consecutive failures: a: HTTP 503 ×2",
                )

    # 18
    def test_chain_budget_not_exceeded_when_model_breakers_open(self) -> None:
        # a открывается после двух timeout, но цепь идёт к b, а не жжёт
        # бюджет на одной модели; общий дедлайн по-прежнему соблюдается.
        transport = FakeTransport(
            self.clock, [TimeoutError()] * 20, lambda timeout: timeout,
        )
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=transport):
            with self.assertRaises(RuntimeError) as ctx:
                tu.review_with_fallback(
                    "key", prompt="p", issue_text="i", screenshots=[], html=b"",
                    models=["a", "b", "c", "d"], budget_seconds=200,
                )
        self.assertLessEqual(self.clock.now, 200)
        self.assertTrue(all(call["at"] < 200 for call in transport.calls))
        self.assertLessEqual(sum(self.clock.sleeps), 200)
        self.assertEqual([call["model"] for call in transport.calls], ["a", "a", "b"])
        self.assertIn("budget", str(ctx.exception))


class ReviewErrorDetailRedactionTest(_ReviewChainTestBase):
    """detail ЛЮБОЙ ошибки, не только HTTPError, не содержит секретов.

    Раньше redact() применялся только к телу HTTPError: reason у URLError и
    текст произвольного исключения уходили в лог и в итоговую ошибку как есть.
    """

    def _run_and_capture(self, outcomes, **kwargs):
        stderr = io.StringIO()
        with mock.patch.object(sys, "stderr", stderr):
            _, exc = self.run_chain_failing(outcomes, **kwargs)
        return exc, stderr.getvalue()

    def test_url_error_reason_redacts_env_secret(self) -> None:
        secret = "sk-live-urlerror-secret-0123456789"
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}):
            exc, log = self._run_and_capture(
                [urllib.error.URLError(f"proxy auth failed: {secret}")],
            )
        self.assertIn("network:", str(exc))
        self.assertNotIn(secret, str(exc))
        self.assertNotIn(secret, log)

    def test_generic_exception_redacts_api_key_argument(self) -> None:
        # Ключ мог прийти из secret slot, а не из env: он передаётся в redact
        # явно (extra_secrets), поэтому маскируется без env.
        secret = "sk-live-generic-secret-0123456789"
        with mock.patch.dict(os.environ, {}, clear=True):
            exc, log = self._run_and_capture(
                [ValueError(f"bad value {secret}")], api_key=secret,
            )
        self.assertIn("ValueError", str(exc))
        self.assertNotIn(secret, str(exc))
        self.assertNotIn(secret, log)

    def test_memory_error_and_multiline_secret_not_leaked(self) -> None:
        secret = "line-one\nMULTILINE-SECRET-42\nline-three"
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": secret}):
            exc, log = self._run_and_capture([MemoryError(f"oom {secret}")])
        self.assertIn("MemoryError", str(exc))
        self.assertNotIn("MULTILINE-SECRET-42", str(exc))
        self.assertNotIn("MULTILINE-SECRET-42", log)


class PreflightFailOpenTest(_ReviewChainTestBase):
    """preflight /v1/models никогда не роняет review: любой сбой -> fail-open."""

    def test_malformed_models_payload_fails_open(self) -> None:
        for payload in (b"[]", b'"str"', b"null", b"123", b'{"data": 5}', b'{"data": "abc"}'):
            with self.subTest(payload=payload), mock.patch.object(
                tu.urllib.request, "urlopen", return_value=_FakeResponse(payload=payload),
            ):
                self.assertIsNone(tu.preflight_models("key"))

    def test_hostile_read_errors_fail_open(self) -> None:
        for exc in (MemoryError("oom"), RecursionError("deep"), ValueError("closed")):
            stderr = io.StringIO()
            with self.subTest(exc=type(exc).__name__), mock.patch.object(
                tu.urllib.request, "urlopen", return_value=_FakeResponse(exc=exc),
            ), mock.patch.object(sys, "stderr", stderr):
                self.assertIsNone(tu.preflight_models("key"))
            self.assertIn("continuing (fail-open)", stderr.getvalue())

    def test_chain_continues_after_malformed_models_payload(self) -> None:
        with mock.patch.object(
            tu.urllib.request, "urlopen", return_value=_FakeResponse(payload=b'{"data": 5}'),
        ):
            transport, (content, used, errors) = self.run_chain(["ok"], preflight=True)
        self.assertEqual((content, used), ("ok", "m"))
        self.assertEqual(len(transport.calls), 1)


if __name__ == "__main__":
    unittest.main()
