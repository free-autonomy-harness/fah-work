"""Digest в text-only payload и text-only повтор после image-503 (NVIDIA).

Живой root cause daily `work / test-user` (2026-12-19..29): NVIDIA hosted API
отвечает HTTP 503 ``{"error":{"message":"content safety screening is
temporarily unavailable"}}`` на КАЖДЫЙ запрос с image_url (скриншотом);
text-only запросы к той же модели работают.

Регрессия для текущего main: дефолтный маршрут (Nemotron Ultra без ".vl")
скриншоты не шлёт, но если в цепочку снова сконфигурирована VL-модель
(env HARNESS_TEST_USER_MODELS / DEFAULT_MODEL_CHAIN), image-503 не должен
ронять ревью: один text-only повтор той же модели с HTML-дайджестом.

Покрывает:
- nvidia_vision_call: digest реально попадает в text-часть для текстовой
  модели, для VL без скриншотов/при снятых картинках (attach_images=False);
- review_with_fallback передаёт digest в каждый вызов;
- 503 на запросе с картинками -> ОДИН text-only повтор той же модели без
  image_url, с digest -> успех; breaker НЕ открывается (порог 2: три
  успешных повтора подряд не открывают breaker и не жгут retry/backoff);
- 503 на картинках + 503 на text-only -> обычная ошибка (retry/backoff/
  breaker как раньше), модель в итоге открывается/падает;
- 503 у текстовой модели (без картинок) image fallback не запускает;
- knob image_fallback=False отключает повтор; ошибка не-503 (410/400/401)
  с картинками text-only не ретраится;
- «content safety screening» в теле ошибки — тоже повод для text-only;
- секреты не утекают в лог повтора.
"""
from __future__ import annotations

import contextlib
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
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import test_user as tu  # noqa: E402

# Синтетический VL-id: предикат _is_vision_model ищет ".vl"/"vl-".
# В тесте не фиксируем боевые имена моделей (C0).
VL_MODEL = "fake-org/demo-vl-1"
TEXT_MODEL = "plain-text-model"
VERDICT = '{"verdict": "done", "good": [], "broken": [], "tasks": []}'
SCREENING_BODY = json.dumps({
    "error": {
        "message": "content safety screening is temporarily unavailable",
        "type": "service_unavailable",
        "code": 503,
    }
})


def _http_error(status: int, body: str = "") -> urllib.error.HTTPError:
    fp = io.BytesIO(body.encode("utf-8")) if body else None
    return urllib.error.HTTPError(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        status,
        f"HTTP {status}",
        {},
        fp,
    )


class _FakeResp:
    def __init__(self, content: str = VERDICT) -> None:
        self._payload = json.dumps({
            "choices": [
                {"message": {"content": content}, "finish_reason": "stop"},
            ],
        }).encode("utf-8")

    def __enter__(self) -> "_FakeResp":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._payload


def _shot(tmp: str, name: str = "shot.png") -> Path:
    path = Path(tmp) / name
    path.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-bytes")
    return path


def _text_part(payload: dict) -> str:
    content = payload["messages"][0]["content"]
    return content[0]["text"]


def _has_image_part(payload: dict) -> bool:
    return any(
        part.get("type") == "image_url"
        for part in payload["messages"][0]["content"]
    )


class VisionCallDigestTest(unittest.TestCase):
    """nvidia_vision_call: digest в text-части, payload без картинок."""

    HTML = (
        b"<html><head><title>Fain Chat</title></head><body>"
        b"<h1>Welcome</h1><button>Send</button><p>Hello world</p></body></html>"
    )

    def _capture(self, **kwargs) -> dict:
        captured: list[dict] = []

        def fake_urlopen(req, timeout=180):
            captured.append(json.loads(req.data.decode("utf-8")))
            return _FakeResp()

        with mock.patch.object(tu.urllib.request, "urlopen", fake_urlopen):
            content = tu.nvidia_vision_call(
                "key", prompt="РУБРИКА", issue_text="Текст ишью", **kwargs
            )
        self.assertEqual(content, VERDICT)
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_text_model_payload_includes_digest_and_no_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shot = _shot(tmp)
            payload = self._capture(
                screenshots=[shot], evidence="",
                digest=tu.html_digest(self.HTML), model=TEXT_MODEL,
            )
        self.assertFalse(_has_image_part(payload))
        text = _text_part(payload)
        self.assertIn("page title: Fain Chat", text)
        self.assertIn("h1: Welcome", text)
        self.assertIn("button: Send", text)
        self.assertIn("Hello world", text)
        self.assertIn("выжимке HTML", text)

    def test_vl_model_without_screenshots_gets_digest(self) -> None:
        payload = self._capture(
            screenshots=[], evidence="",
            digest=tu.html_digest(self.HTML), model=VL_MODEL,
        )
        self.assertFalse(_has_image_part(payload))
        text = _text_part(payload)
        self.assertIn("page title: Fain Chat", text)
        self.assertIn("Hello world", text)

    def test_vl_model_with_images_dropped_gets_digest_and_no_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shot = _shot(tmp)
            payload = self._capture(
                screenshots=[shot], evidence="",
                digest=tu.html_digest(self.HTML), model=VL_MODEL,
                attach_images=False,
            )
        self.assertFalse(_has_image_part(payload))
        text = _text_part(payload)
        self.assertIn("page title: Fain Chat", text)
        self.assertIn("text-only повтор", text)

    def test_vl_model_with_attached_image_does_not_need_digest_in_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shot = _shot(tmp)
            payload = self._capture(
                screenshots=[shot], evidence="",
                digest=tu.html_digest(self.HTML), model=VL_MODEL,
            )
        self.assertTrue(_has_image_part(payload))
        self.assertEqual(
            sum(1 for part in payload["messages"][0]["content"]
                if part["type"] == "image_url"),
            1,
        )

    def test_missing_digest_is_explicit_in_text_only_prompt(self) -> None:
        payload = self._capture(
            screenshots=[], evidence="", digest="", model=TEXT_MODEL,
        )
        self.assertIn("выжимка HTML недоступна", _text_part(payload))


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def now_fn(self) -> float:
        return self.now

    def sleep_fn(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _ScriptedCall:
    """Fake nvidia_vision_call: пишет payload-параметры, отдаёт исходы по очереди."""

    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def __call__(
        self, api_key, *, prompt, issue_text, screenshots, evidence="", digest="",
        model, timeout=180, attach_images=True,
    ):
        self.calls.append({
            "model": model,
            "screenshots": list(screenshots),
            "digest": digest,
            "attach_images": attach_images,
            "timeout": timeout,
        })
        value = self.outcomes.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value


class _ChainTestBase(unittest.TestCase):
    BREAKER_THRESHOLD = 2

    def setUp(self) -> None:
        self.clock = _FakeClock()
        self._patchers: list = []
        self._patch("_now", self.clock.now_fn)
        self._patch("_sleep", self.clock.sleep_fn)
        self._patch("ATTEMPT_TIMEOUT_SECONDS", 90)
        self._patch("REVIEW_ATTEMPTS", 2)
        self._patch("BACKOFF_BASE_SECONDS", 2.0)
        self._patch("BACKOFF_CAP_SECONDS", 10.0)
        self._patch("REVIEW_CHAIN_BUDGET_SECONDS", 720)
        self._patch("REVIEW_BREAKER_THRESHOLD", self.BREAKER_THRESHOLD)
        self._patch("BREAKER_COOLDOWN_SECONDS", 30.0)
        self._patch("BREAKER_COOLDOWN_CAP_SECONDS", 300.0)
        self._patch_random(0.0)

    def _patch(self, name: str, value) -> None:
        patcher = mock.patch.object(tu, name, value)
        patcher.start()
        self._patchers.append(patcher)

    def _patch_random(self, value: float) -> None:
        patcher = mock.patch.object(tu.random, "random", return_value=value)
        patcher.start()
        self._patchers.append(patcher)

    def tearDown(self) -> None:
        for patcher in reversed(self._patchers):
            patcher.stop()

    def run_chain(
        self,
        outcomes: list,
        *,
        models: tuple[str, ...] = (VL_MODEL,),
        screenshots: list[Path] | None = None,
        html: bytes = b"<html><head><title>T</title></head><body><p>Body</p></body></html>",
        image_fallback: bool | None = True,
        budget: float | None = None,
    ):
        call = _ScriptedCall(outcomes)
        shots = list(screenshots or [])
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=call):
            result = tu.review_with_fallback(
                "key", prompt="p", issue_text="i", screenshots=shots, html=html,
                models=list(models), is_valid=tu.verdict_is_parseable,
                budget_seconds=budget, image_fallback=image_fallback,
            )
        return call, result

    def run_chain_failing(
        self,
        outcomes: list,
        *,
        models: tuple[str, ...] = (VL_MODEL,),
        screenshots: list[Path] | None = None,
        html: bytes = b"<html><head><title>T</title></head><body><p>Body</p></body></html>",
        image_fallback: bool | None = True,
        budget: float | None = None,
    ):
        call = _ScriptedCall(outcomes)
        shots = list(screenshots or [])
        with mock.patch.object(tu, "nvidia_vision_call", side_effect=call):
            with self.assertRaises(RuntimeError) as ctx:
                tu.review_with_fallback(
                    "key", prompt="p", issue_text="i", screenshots=shots,
                    html=html, models=list(models),
                    is_valid=tu.verdict_is_parseable,
                    budget_seconds=budget, image_fallback=image_fallback,
                )
        return call, ctx.exception


class Image503FallbackTest(_ChainTestBase):
    def test_503_with_images_retries_same_model_text_only_with_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shot = _shot(tmp)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                call, (content, used, errors) = self.run_chain(
                    [_http_error(503, SCREENING_BODY), VERDICT],
                    screenshots=[shot],
                )
        self.assertEqual((content, used, errors), (VERDICT, VL_MODEL, []))
        self.assertEqual([c["model"] for c in call.calls], [VL_MODEL, VL_MODEL])
        self.assertEqual(call.calls[0]["screenshots"], [shot])
        self.assertTrue(call.calls[0]["attach_images"])
        self.assertEqual(call.calls[1]["screenshots"], [])
        self.assertFalse(call.calls[1]["attach_images"])
        # digest передан и в первый, и в text-only повтор
        for seen in call.calls:
            self.assertIn("page title: T", seen["digest"])
            self.assertIn("Body", seen["digest"])
        # text-only повтор успешен: ни retry-backoff, ни breaker'а
        self.assertEqual(self.clock.sleeps, [])
        log = stderr.getvalue()
        self.assertIn("image request", log)
        self.assertIn("text-only retry succeeded", log)
        self.assertNotIn("breaker open", log)

    def test_three_image_503_then_text_ok_never_opens_breaker(self) -> None:
        # BREAKER_THRESHOLD=2, REVIEW_ATTEMPTS=2: 3 пары image-503 -> text OK
        # в разных вызовах review не должны открыть breaker.
        with tempfile.TemporaryDirectory() as tmp:
            shot = _shot(tmp)
            for _ in range(3):
                call, (content, used, _) = self.run_chain(
                    [_http_error(503, SCREENING_BODY), VERDICT],
                    screenshots=[shot],
                )
                self.assertEqual((content, used), (VERDICT, VL_MODEL))
                self.assertEqual(len(call.calls), 2)
        self.assertEqual(self.clock.sleeps, [])

    def test_image_503_then_text_503_is_normal_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            tu, "REVIEW_BREAKER_THRESHOLD", 0,
        ):
            shot = _shot(tmp)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                call, exc = self.run_chain_failing(
                    [
                        _http_error(503, SCREENING_BODY),  # попытка 1: image 503
                        _http_error(503, SCREENING_BODY),  # text-only повтор 1
                        _http_error(503, SCREENING_BODY),  # попытка 2: text-only
                    ],
                    screenshots=[shot],
                    budget=200,
                )
        message = str(exc)
        # попытка 1: image + text-only; после text-503 модель помечена
        # images_failed -> попытка 2 идёт сразу text-only (итого 3 вызова).
        self.assertEqual(len(call.calls), 3)
        self.assertEqual(call.calls[0]["screenshots"], [shot])
        self.assertTrue(call.calls[0]["attach_images"])
        self.assertEqual(call.calls[1]["screenshots"], [])
        self.assertFalse(call.calls[1]["attach_images"])
        self.assertEqual(call.calls[2]["screenshots"], [])
        self.assertFalse(call.calls[2]["attach_images"])
        self.assertEqual(self.clock.sleeps, [2.0])
        self.assertIn("all review models failed", message)
        self.assertIn("HTTP 503 ×2", message)
        log = stderr.getvalue()
        self.assertIn("text-only retry failed", log)

    def test_screening_message_with_non_503_status_also_falls_back(self) -> None:
        # Классификатор ловит текст «content safety screening» и без 503.
        with tempfile.TemporaryDirectory() as tmp:
            shot = _shot(tmp)
            call, (content, used, errors) = self.run_chain(
                [_http_error(400, SCREENING_BODY), VERDICT],
                screenshots=[shot],
            )
        self.assertEqual((content, used, errors), (VERDICT, VL_MODEL, []))
        self.assertEqual(len(call.calls), 2)
        self.assertFalse(call.calls[1]["attach_images"])

    def test_non_503_error_with_images_does_not_text_retry(self) -> None:
        for status in (400, 401, 410, 429):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                shot = _shot(tmp)
                outcomes = [_http_error(status, '{"detail": "nope"}')]
                if status == 429:
                    outcomes.append(_http_error(status, '{"detail": "nope"}'))
                call = _ScriptedCall(outcomes)
                with mock.patch.object(tu, "nvidia_vision_call", side_effect=call):
                    with self.assertRaises(RuntimeError):
                        tu.review_with_fallback(
                            "key", prompt="p", issue_text="i",
                            screenshots=[shot], html=b"<html></html>",
                            models=[VL_MODEL], image_fallback=True,
                            budget_seconds=200,
                        )
                # 429 — штатный retry с картинками (REVIEW_ATTEMPTS=2), не text-only
                expected = 2 if status == 429 else 1
                self.assertEqual(len(call.calls), expected)
                self.assertTrue(all(c["screenshots"] == [shot] for c in call.calls))
                self.assertTrue(all(c["attach_images"] for c in call.calls))

    def test_503_without_images_is_not_double_retried(self) -> None:
        # VL без скриншотов: первый 503 — обычный retry/backoff, не text-fallback.
        call, (content, used, errors) = self.run_chain(
            [_http_error(503, SCREENING_BODY), VERDICT],
            screenshots=[], models=(VL_MODEL,),
        )
        self.assertEqual((content, used, errors), (VERDICT, VL_MODEL, []))
        self.assertEqual(len(call.calls), 2)
        self.assertEqual(call.calls[0]["screenshots"], [])
        self.assertEqual(call.calls[1]["screenshots"], [])
        self.assertEqual(self.clock.sleeps, [2.0])

    def test_failed_text_retry_is_counted_in_attempts_total(self) -> None:
        # Неудачный text-only повтор учитывается в attempts_total (статистика
        # chain exhausted): image 503 -> text 503 -> 2 attempts при 1 попытке.
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            tu, "REVIEW_BREAKER_THRESHOLD", 0,
        ), mock.patch.object(tu, "REVIEW_ATTEMPTS", 1):
            shot = _shot(tmp)
            call, exc = self.run_chain_failing(
                [_http_error(503), _http_error(503)],
                screenshots=[shot],
            )
        self.assertEqual(len(call.calls), 2)
        self.assertIn("(2 attempts, 1 models", str(exc))

    def test_text_model_503_does_not_trigger_image_fallback(self) -> None:
        call, (content, used, errors) = self.run_chain(
            [_http_error(503), VERDICT],
            screenshots=[], models=(TEXT_MODEL,),
        )
        self.assertEqual((content, used, errors), (VERDICT, TEXT_MODEL, []))
        self.assertEqual(len(call.calls), 2)
        self.assertEqual(self.clock.sleeps, [2.0])

    def test_text_model_with_screenshots_never_sends_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shot = _shot(tmp)
            call, (content, used, _) = self.run_chain(
                [VERDICT], screenshots=[shot], models=(TEXT_MODEL,),
            )
        self.assertEqual((content, used), (VERDICT, TEXT_MODEL))
        self.assertEqual(len(call.calls), 1)
        self.assertFalse(call.calls[0]["attach_images"])
        self.assertIn("page title: T", call.calls[0]["digest"])

    def test_knob_disabled_skips_text_only_retry(self) -> None:
        # image_fallback=False: 503 с картинками — обычный retry с картинками.
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            tu, "REVIEW_BREAKER_THRESHOLD", 0,
        ):
            shot = _shot(tmp)
            call = _ScriptedCall([
                _http_error(503, SCREENING_BODY), _http_error(503),
            ])
            with mock.patch.object(tu, "nvidia_vision_call", side_effect=call):
                with self.assertRaises(RuntimeError):
                    tu.review_with_fallback(
                        "key", prompt="p", issue_text="i", screenshots=[shot],
                        html=b"<html></html>", models=[VL_MODEL],
                        image_fallback=False, budget_seconds=200,
                    )
        self.assertEqual(len(call.calls), 2)
        self.assertTrue(all(c["screenshots"] == [shot] for c in call.calls))
        self.assertTrue(all(c["attach_images"] for c in call.calls))

    def test_image_fallback_logs_do_not_leak_secret(self) -> None:
        # Секрет собирается в runtime: gitleaks-гейт не должен видеть литерал.
        secret = "nvapi-" + "x" * 24
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"NVIDIA_API_KEY": secret},
        ):
            shot = _shot(tmp)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                call, (content, _, _) = self.run_chain(
                    [
                        _http_error(503, json.dumps({
                            "error": {"message": f"screening down for {secret}"},
                        })),
                        VERDICT,
                    ],
                    screenshots=[shot],
                )
        self.assertEqual(content, VERDICT)
        log = stderr.getvalue()
        self.assertIn("image request", log)
        self.assertNotIn(secret, log)
        self.assertIn("***", log)

    def test_image_503_then_text_empty_content_is_invalid_outcome(self) -> None:
        # text-only повтор ответил 200 пустым content -> пустой content, не breaker.
        with tempfile.TemporaryDirectory() as tmp:
            shot = _shot(tmp)
            call, (content, used, errors) = self.run_chain(
                [_http_error(503, SCREENING_BODY), "", VERDICT],
                screenshots=[shot], models=(VL_MODEL, TEXT_MODEL),
            )
        self.assertEqual((content, used), (VERDICT, TEXT_MODEL))
        self.assertEqual([c["model"] for c in call.calls], [VL_MODEL, VL_MODEL, TEXT_MODEL])
        self.assertTrue(any("empty content" in e for e in errors))
        self.assertFalse(any("HTTP 503" in e for e in errors))

    def test_half_open_text_only_fallback_succeeds(self) -> None:
        # 503 с картинками и text-only повтор тоже 503 -> breaker открывается
        # на 2 попытках; модель помечена images_failed, поэтому half-open идёт
        # сразу text-only (без повторного image-503) и получает вердикт.
        with tempfile.TemporaryDirectory() as tmp:
            shot = _shot(tmp)
            call, (content, used, errors) = self.run_chain(
                [
                    _http_error(503, SCREENING_BODY), _http_error(503),  # попытка 1
                    _http_error(503, SCREENING_BODY), _http_error(503),  # попытка 2
                    VERDICT,                                             # half-open
                ],
                screenshots=[shot], models=(VL_MODEL,), budget=200,
            )
        self.assertEqual((content, used), (VERDICT, VL_MODEL))
        self.assertEqual(len(call.calls), 5)
        self.assertFalse(call.calls[-1]["attach_images"])
        self.assertEqual(call.calls[-1]["screenshots"], [])
        # retry-backoff 2s + half-open cooldown 30s (неудачный half-open ->
        # cooldown вырос до 60s) -> успешный text-only ответ
        self.assertEqual(self.clock.sleeps, [2.0, 30.0, 60.0])

    def test_digest_passed_to_call_when_no_html(self) -> None:
        call, _ = self.run_chain([VERDICT], html=b"", models=(TEXT_MODEL,))
        self.assertEqual(call.calls[0]["digest"], "")

    def test_image_fallback_default_comes_from_loader(self) -> None:
        # image_fallback=None -> load_image_fallback(): env=0 отключает повтор.
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"HARNESS_TEST_USER_IMAGE_FALLBACK": "0"},
        ), mock.patch.object(tu, "REVIEW_BREAKER_THRESHOLD", 0):
            shot = _shot(tmp)
            call = _ScriptedCall([
                _http_error(503, SCREENING_BODY),
                _http_error(503, SCREENING_BODY),
            ])
            with mock.patch.object(tu, "nvidia_vision_call", side_effect=call):
                with self.assertRaises(RuntimeError):
                    tu.review_with_fallback(
                        "key", prompt="p", issue_text="i", screenshots=[shot],
                        html=b"<html></html>", models=[VL_MODEL],
                        budget_seconds=200,
                    )
        # без text-повтора: REVIEW_ATTEMPTS=2 -> 2 image-вызова
        self.assertEqual(len(call.calls), 2)
        self.assertTrue(all(c["screenshots"] == [shot] for c in call.calls))
        self.assertTrue(all(c["attach_images"] for c in call.calls))


if __name__ == "__main__":
    unittest.main()
