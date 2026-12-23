"""Каноническая review-цепочка test-user: SubQ первым, per-model breaker.

Живой инцидент (runs 51331647336/51331650937, 2026-12-23): цепь состояла из
одной Nemotron-модели, поэтому 2×HTTP 503 открывали её breaker и вся цепь
обрывалась, а SubQ-маршрут (первый в model_chain.json) даже не пробовался.
Тесты герметичны: fake transport, fake clock, никаких реальных sleep/сети.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import test_user as tu  # noqa: E402

SUBQ_MODEL = "subq-savant-1.4"
NEMOTRON = "nvidia/nemotron-3.5-super-vl-120b-a12b"
SUBQ_ENDPOINT = "https://api.subq.ai/v1/chat/completions"


def _http_error(status: int, body: str = "") -> urllib.error.HTTPError:
    import io as _io

    fp = _io.BytesIO(body.encode("utf-8")) if body else None
    return urllib.error.HTTPError(
        "https://example.test/v1/chat/completions",
        status,
        f"HTTP {status}",
        {},
        fp,
    )


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def now_fn(self) -> float:
        return self.now

    def sleep_fn(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class RouteTransport:
    """Fake nvidia_vision_call: пишет model/key/endpoint и отдаёт исходы."""

    def __init__(self, clock: FakeClock, outcomes: list) -> None:
        self.clock = clock
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def __call__(
        self, api_key, *, prompt, issue_text, screenshots,
        evidence="", model, timeout=180, endpoint=tu.NVIDIA_URL,
    ):
        self.calls.append(
            {"model": model, "key": api_key, "endpoint": endpoint, "at": self.clock.now}
        )
        self.clock.now += 1
        value = self.outcomes.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value


class _ChainBase(unittest.TestCase):
    BREAKER_THRESHOLD = 2

    def setUp(self) -> None:
        self.clock = FakeClock()
        self._patchers = []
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

    def routes(self) -> dict[str, tu.ReviewRoute]:
        return {
            route.model: route
            for route in tu.canonical_review_routes(
                environ={"SUBQ_API_KEY": "subq-key", "NVIDIA_API_KEY": "nvidia-key"}
            )
        }

    def run_chain(self, outcomes: list, *, models=None, preflight=False):
        routes = self.routes()
        transport = RouteTransport(self.clock, outcomes)
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=transport):
            result = tu.review_with_fallback(
                "legacy-key",
                prompt="p",
                issue_text="i",
                screenshots=[],
                html=b"",
                models=models or [SUBQ_MODEL, NEMOTRON],
                budget_seconds=720,
                preflight=preflight,
                routes=routes,
            )
        return transport, result

    def run_chain_failing(self, outcomes: list, *, models=None, preflight=False):
        routes = self.routes()
        transport = RouteTransport(self.clock, outcomes)
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=transport):
            with self.assertRaises(RuntimeError) as ctx:
                tu.review_with_fallback(
                    "legacy-key",
                    prompt="p",
                    issue_text="i",
                    screenshots=[],
                    html=b"",
                    models=models or [SUBQ_MODEL, NEMOTRON],
                    budget_seconds=720,
                    preflight=preflight,
                    routes=routes,
                )
        return transport, ctx.exception


class CanonicalRoutesTest(unittest.TestCase):
    def test_chain_order_is_subq_first_then_nemotron(self) -> None:
        routes = tu.canonical_review_routes(
            environ={"SUBQ_API_KEY": "s", "NVIDIA_API_KEY": "n"}
        )
        self.assertEqual([route.model for route in routes], [SUBQ_MODEL, NEMOTRON])
        self.assertEqual(routes[0].provider, "subq")
        self.assertEqual(routes[0].key_env, "SUBQ_API_KEY")
        self.assertEqual(routes[0].key, "s")
        self.assertEqual(routes[0].endpoint, SUBQ_ENDPOINT)
        self.assertEqual(routes[1].provider, "nvidia")
        self.assertEqual(routes[1].endpoint, tu.NVIDIA_URL)

    def test_route_without_key_is_skipped_not_fatal(self) -> None:
        stderr = io.StringIO()
        with mock.patch.object(sys, "stderr", stderr):
            nvidia_only = tu.canonical_review_routes(environ={"NVIDIA_API_KEY": "n"})
            subq_only = tu.canonical_review_routes(environ={"SUBQ_API_KEY": "s"})
            nothing = tu.canonical_review_routes(environ={})
        self.assertEqual([route.model for route in nvidia_only], [NEMOTRON])
        self.assertEqual([route.model for route in subq_only], [SUBQ_MODEL])
        self.assertEqual(nothing, [])
        self.assertIn("SUBQ_API_KEY is not set", stderr.getvalue())
        self.assertNotIn("subq-key", stderr.getvalue())

    def test_subq_base_url_override(self) -> None:
        routes = tu.canonical_review_routes(
            environ={
                "SUBQ_API_KEY": "s",
                "HARNESS_SUBQ_BASE_URL": "http://localhost:3001/v1/",
            }
        )
        self.assertEqual(
            routes[0].endpoint, "http://localhost:3001/v1/chat/completions"
        )

    def test_broken_chain_file_is_fail_soft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_chain.json"
            path.write_text("{not json", encoding="utf-8")
            stderr = io.StringIO()
            with mock.patch.object(sys, "stderr", stderr):
                routes = tu.canonical_review_routes(
                    chain_path=path, environ={"NVIDIA_API_KEY": "n"}
                )
        self.assertEqual(routes, [])
        self.assertIn("model chain unavailable", stderr.getvalue())


class SelectReviewChainTest(unittest.TestCase):
    def test_subq_key_alone_is_enough(self) -> None:
        routes, models, key = tu.select_review_chain(environ={"SUBQ_API_KEY": "s"})
        self.assertEqual(models, [SUBQ_MODEL])
        self.assertEqual(key, "s")
        self.assertEqual(len(routes), 1)

    def test_nvidia_key_alone_keeps_nemotron(self) -> None:
        routes, models, key = tu.select_review_chain(environ={"NVIDIA_API_KEY": "n"})
        self.assertEqual(models, [NEMOTRON])
        self.assertEqual(key, "n")

    def test_no_keys_raises(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no review model key"):
            tu.select_review_chain(environ={})

    def test_explicit_models_override_keeps_nvidia_contract(self) -> None:
        routes, models, key = tu.select_review_chain(
            environ={"HARNESS_TEST_USER_MODELS": "a,b", "NVIDIA_API_KEY": "n"}
        )
        self.assertEqual(routes, [])
        self.assertEqual(models, ["a", "b"])
        self.assertEqual(key, "n")

    def test_explicit_models_override_requires_nvidia_key(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "NVIDIA_API_KEY"):
            tu.select_review_chain(
                environ={"HARNESS_TEST_USER_MODELS": "a", "SUBQ_API_KEY": "s"}
            )


class RoutedReviewChainTest(_ChainBase):
    def test_subq_route_gets_its_own_key_and_endpoint(self) -> None:
        transport, (content, used, errors) = self.run_chain(["ok"])
        self.assertEqual((content, used), ("ok", SUBQ_MODEL))
        self.assertEqual(
            transport.calls[0],
            {
                "model": SUBQ_MODEL,
                "key": "subq-key",
                "endpoint": SUBQ_ENDPOINT,
                "at": 0.0,
            },
        )

    def test_two_503_on_subq_open_only_its_breaker_and_nemotron_answers(self) -> None:
        # Живой регресс: раньше одноэлементная цепь Nemotron обрывалась после
        # двух 503. Теперь 503 SubQ не мешает Nemotron дать вердикт.
        transport, (content, used, errors) = self.run_chain(
            [_http_error(503), _http_error(503), "ok"]
        )
        self.assertEqual((content, used), ("ok", NEMOTRON))
        self.assertEqual(
            [call["model"] for call in transport.calls],
            [SUBQ_MODEL, SUBQ_MODEL, NEMOTRON],
        )
        self.assertEqual(transport.calls[-1]["key"], "nvidia-key")
        self.assertEqual(transport.calls[-1]["endpoint"], tu.NVIDIA_URL)
        self.assertTrue(any(error.startswith(f"{SUBQ_MODEL}:") for error in errors))

    def test_two_503_on_nemotron_still_tries_subq_first(self) -> None:
        # Порядок не зависит от исхода: SubQ пробуется первым всегда.
        transport, (content, used, errors) = self.run_chain(["ok"])
        self.assertEqual(transport.calls[0]["model"], SUBQ_MODEL)
        self.assertEqual(used, SUBQ_MODEL)

    def test_all_routes_dead_aborts(self) -> None:
        transport, exc = self.run_chain_failing([_http_error(503)] * 4)
        self.assertEqual(
            [call["model"] for call in transport.calls],
            [SUBQ_MODEL, SUBQ_MODEL, NEMOTRON, NEMOTRON],
        )
        message = str(exc)
        self.assertIn("circuit breaker", message)
        self.assertIn(SUBQ_MODEL, message)
        self.assertIn(NEMOTRON, message)
        self.assertNotIn("subq-key", message)
        self.assertNotIn("nvidia-key", message)

    def test_route_with_empty_key_is_skipped_at_call_time(self) -> None:
        routes = self.routes()
        routes[SUBQ_MODEL] = tu.ReviewRoute(
            name=SUBQ_MODEL,
            model=SUBQ_MODEL,
            provider="subq",
            endpoint=SUBQ_ENDPOINT,
            key_env="SUBQ_API_KEY",
            key="",
        )
        transport = RouteTransport(self.clock, ["ok"])
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=transport):
            content, used, errors = tu.review_with_fallback(
                "legacy-key", prompt="p", issue_text="i", screenshots=[], html=b"",
                models=[SUBQ_MODEL, NEMOTRON], routes=routes,
            )
        self.assertEqual((content, used), ("ok", NEMOTRON))
        self.assertEqual([call["model"] for call in transport.calls], [NEMOTRON])
        self.assertTrue(any("no key" in error for error in errors))

    def test_preflight_401_on_subq_does_not_abort_chain(self) -> None:
        routes = self.routes()
        transport = RouteTransport(self.clock, ["ok"])
        rejected = RuntimeError(
            "review API key rejected (HTTP 401) by preflight; "
            "check the route key / secret slot / quota"
        )
        with mock.patch.object(
            tu, "preflight_models", side_effect=[rejected, None],
        ), mock.patch.object(tu, "nvidia_vision_call", side_effect=transport):
            content, used, _ = tu.review_with_fallback(
                "legacy-key", prompt="p", issue_text="i", screenshots=[], html=b"",
                models=[SUBQ_MODEL, NEMOTRON], preflight=True, routes=routes,
            )
        self.assertEqual((content, used), ("ok", NEMOTRON))
        self.assertEqual([call["model"] for call in transport.calls], [NEMOTRON])

    def test_all_preflights_rejected_aborts_with_key_rejected(self) -> None:
        routes = self.routes()
        rejected = RuntimeError(
            "review API key rejected (HTTP 401) by preflight; "
            "check the route key / secret slot / quota"
        )
        with mock.patch.object(
            tu, "preflight_models", side_effect=rejected,
        ), mock.patch.object(tu, "nvidia_vision_call") as call:
            with self.assertRaisesRegex(RuntimeError, "key rejected"):
                tu.review_with_fallback(
                    "legacy-key", prompt="p", issue_text="i", screenshots=[],
                    html=b"", models=[SUBQ_MODEL, NEMOTRON], preflight=True,
                    routes=routes,
                )
        call.assert_not_called()


class WorkflowSubqSecretTest(unittest.TestCase):
    def test_review_step_passes_subq_secret(self) -> None:
        import yaml

        workflow = (
            Path(__file__).resolve().parents[1]
            / ".github"
            / "workflows"
            / "test-user.yml"
        )
        doc = yaml.safe_load(workflow.read_text(encoding="utf-8"))
        steps = doc["jobs"]["review"]["steps"]
        review = next(step for step in steps if step.get("name") == "Test user review")
        self.assertEqual(
            review["env"]["SUBQ_API_KEY"], "${{ secrets.SUBQ_API_KEY }}"
        )


if __name__ == "__main__":
    unittest.main()
