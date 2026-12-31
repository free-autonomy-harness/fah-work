"""Bounded HTTP reads in test_user.py (P3: unbounded resp.read()/exc.read()).

Покрытие: _read_http_body (лимит MAX_PAGE_BYTES), _read_error_body
(MAX_ERROR_BYTES, обрезка без чтения всего тела), nvidia_vision_call,
preflight_models (fail-open), GitHub._request (fail-closed). Нормальные
ответы читаются байт-в-байт; превышение лимита не материализует тело целиком.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import test_user as tu  # noqa: E402


class TrackingStream:
    """Поток как HTTPResponse: read(amt) отдаёт не больше amt байт.

    ``chunk`` ограничивает размер порции сверху (эмуляция коротких чтений);
    ``pos`` — сколько байт реально отдано потоку (для проверки капа).
    """

    def __init__(self, payload: bytes, chunk: int | None = None) -> None:
        self.payload = payload
        self.chunk = chunk
        self.pos = 0
        self.calls: list[int | None] = []

    def read(self, amt: int = -1) -> bytes:
        self.calls.append(amt)
        remaining = len(self.payload) - self.pos
        if remaining <= 0:
            return b""
        if amt is None or amt < 0:
            size = remaining
        else:
            size = min(amt, remaining)
        if self.chunk is not None:
            size = min(size, self.chunk)
        chunk = self.payload[self.pos : self.pos + size]
        self.pos += len(chunk)
        return chunk

    def close(self) -> None:
        pass


class FakeResp:
    """Контекст-менеджер urlopen вокруг TrackingStream."""

    def __init__(self, payload: bytes = b"", *, stream=None, exc=None) -> None:
        self.stream = stream if stream is not None else TrackingStream(payload)
        self.exc = exc

    def __enter__(self) -> "FakeResp":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self, amt: int = -1) -> bytes:
        if self.exc is not None:
            raise self.exc
        return self.stream.read(amt)


class LegacyNoArgStream:
    """Ответ, чей read() не принимает amt (TypeError-fallback)."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def read(self) -> bytes:
        return self.payload


class BoundedReadHelperTest(unittest.TestCase):
    def test_default_caps_constants(self) -> None:
        self.assertEqual(tu.MAX_PAGE_BYTES, 2_000_000)
        self.assertEqual(tu.MAX_ERROR_BYTES, 64 * 1024)

    def test_normal_response_is_byte_identical(self) -> None:
        payload = b'{"ok": true, "text": "hello"}'
        stream = TrackingStream(payload)
        self.assertEqual(tu._read_http_body(stream, 1024), payload)
        self.assertEqual(stream.pos, len(payload))

    def test_exact_limit_passes(self) -> None:
        payload = b"x" * 100
        stream = TrackingStream(payload)
        self.assertEqual(tu._read_http_body(stream, 100), payload)
        self.assertEqual(stream.pos, 100)

    def test_over_limit_fails_closed_without_reading_all(self) -> None:
        payload = b"x" * 10_000
        stream = TrackingStream(payload)
        with self.assertRaisesRegex(RuntimeError, "exceeds 100 bytes"):
            tu._read_http_body(stream, 100)
        # Прочитано ровно limit+1, а не всё 10-килобайтное тело.
        self.assertEqual(stream.pos, 101)

    def test_over_limit_with_short_chunks_still_capped(self) -> None:
        payload = b"y" * 5000
        stream = TrackingStream(payload, chunk=7)
        with self.assertRaisesRegex(RuntimeError, "exceeds 100 bytes"):
            tu._read_http_body(stream, 100)
        self.assertEqual(stream.pos, 101)

    def test_legacy_read_without_amt_is_still_capped_by_length(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "exceeds 100 bytes"):
            tu._read_http_body(LegacyNoArgStream(b"z" * 150), 100)
        self.assertEqual(
            tu._read_http_body(LegacyNoArgStream(b"z" * 100), 100), b"z" * 100
        )


def _http_error_with_stream(
    stream: TrackingStream, status: int = 500, reason: str = "err"
) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://integrate.api.nvidia.com/v1/chat/completions",
        status,
        reason,
        {},
        stream,
    )


class ErrorDetailBoundedTest(unittest.TestCase):
    def test_small_error_body_extracted_unchanged(self) -> None:
        body = b'{"detail": "model EOL"}'
        stream = TrackingStream(body)
        exc = _http_error_with_stream(stream, 410, "Gone")
        try:
            detail = tu._http_error_detail(exc)
        finally:
            exc.close()
        self.assertEqual(detail, "model EOL")
        self.assertEqual(stream.pos, len(body))

    def test_huge_error_body_is_truncated_before_json(self) -> None:
        body = b'{"detail": "boom"}' + b" " * (tu.MAX_ERROR_BYTES * 4)
        stream = TrackingStream(body)
        exc = _http_error_with_stream(stream)
        try:
            detail = tu._http_error_detail(exc)
        finally:
            exc.close()
        self.assertEqual(detail, "boom")
        self.assertLessEqual(stream.pos, tu.MAX_ERROR_BYTES)

    def test_non_json_huge_body_reads_at_most_cap(self) -> None:
        body = b"x" * (tu.MAX_ERROR_BYTES * 5)
        stream = TrackingStream(body)
        exc = _http_error_with_stream(stream, 503, "Unavailable")
        try:
            detail = tu._http_error_detail(exc)
        finally:
            exc.close()
        self.assertEqual(detail, "503 Unavailable")
        self.assertEqual(stream.pos, tu.MAX_ERROR_BYTES)

    def test_error_body_at_max_bytes_preserved(self) -> None:
        prefix = b'{"detail": "'
        suffix = b'"}'
        filler = b"a" * (tu.MAX_ERROR_BYTES - len(prefix) - len(suffix))
        body = prefix + filler + suffix
        self.assertEqual(len(body), tu.MAX_ERROR_BYTES)
        stream = TrackingStream(body + b"trailing")
        exc = _http_error_with_stream(stream)
        try:
            detail = tu._http_error_detail(exc)
        finally:
            exc.close()
        self.assertIn("aaaa", detail)
        self.assertLessEqual(stream.pos, tu.MAX_ERROR_BYTES)


class VisionCallBoundedTest(unittest.TestCase):
    def _payload(self) -> bytes:
        return json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": '{"verdict": "done"}'},
                        "finish_reason": "stop",
                    }
                ]
            }
        ).encode("utf-8")

    def test_normal_response_returns_content(self) -> None:
        payload = self._payload()
        stream = TrackingStream(payload)
        with mock.patch.object(
            tu.urllib.request, "urlopen", return_value=FakeResp(stream=stream)
        ):
            content = tu.nvidia_vision_call(
                "key", prompt="p", issue_text="i", screenshots=[], model="plain-model"
            )
        self.assertEqual(content, '{"verdict": "done"}')
        self.assertEqual(stream.pos, len(payload))

    def test_response_exactly_at_limit_passes(self) -> None:
        payload = self._payload()
        stream = TrackingStream(payload)
        with mock.patch.object(tu, "MAX_PAGE_BYTES", len(payload)), mock.patch.object(
            tu.urllib.request, "urlopen", return_value=FakeResp(stream=stream)
        ):
            content = tu.nvidia_vision_call(
                "key", prompt="p", issue_text="i", screenshots=[], model="plain-model"
            )
        self.assertEqual(content, '{"verdict": "done"}')
        self.assertEqual(stream.pos, len(payload))

    def test_oversized_response_fails_closed_and_bounded(self) -> None:
        payload = self._payload() + b" " * 5000
        stream = TrackingStream(payload)
        with mock.patch.object(tu, "MAX_PAGE_BYTES", 128), mock.patch.object(
            tu.urllib.request, "urlopen", return_value=FakeResp(stream=stream)
        ):
            with self.assertRaisesRegex(RuntimeError, "NVIDIA response exceeds 128"):
                tu.nvidia_vision_call(
                    "key", prompt="p", issue_text="i", screenshots=[], model="plain-model"
                )
        self.assertEqual(stream.pos, 129)


class PreflightBoundedTest(unittest.TestCase):
    def _payload(self) -> bytes:
        return json.dumps(
            {"data": [{"id": "nvidia/model-a"}, {"id": "nvidia/model-b"}]}
        ).encode("utf-8")

    def test_normal_response_returns_advertised(self) -> None:
        payload = self._payload()
        stream = TrackingStream(payload)
        with mock.patch.object(
            tu.urllib.request, "urlopen", return_value=FakeResp(stream=stream)
        ):
            advertised = tu.preflight_models("key")
        self.assertEqual(advertised, {"nvidia/model-a", "nvidia/model-b"})
        self.assertEqual(stream.pos, len(payload))

    def test_oversized_response_fails_open_and_bounded(self) -> None:
        payload = self._payload() + b" " * 5000
        stream = TrackingStream(payload)
        stderr = io.StringIO()
        with mock.patch.object(tu, "MAX_PAGE_BYTES", 128), mock.patch.object(
            tu.urllib.request, "urlopen", return_value=FakeResp(stream=stream)
        ), contextlib.redirect_stderr(stderr):
            advertised = tu.preflight_models("key")
        self.assertIsNone(advertised)
        log = stderr.getvalue()
        self.assertIn("continuing (fail-open)", log)
        self.assertIn("RuntimeError", log)
        self.assertEqual(stream.pos, 129)


class GitHubRequestBoundedTest(unittest.TestCase):
    def test_normal_response_returns_json(self) -> None:
        payload = json.dumps({"number": 13, "title": "t"}).encode("utf-8")
        stream = TrackingStream(payload)
        with mock.patch.object(
            tu.urllib.request, "urlopen", return_value=FakeResp(stream=stream)
        ):
            issue = tu.GitHub("tok").get_issue("o/core", 13)
        self.assertEqual(issue, {"number": 13, "title": "t"})
        self.assertEqual(stream.pos, len(payload))

    def test_empty_body_returns_none(self) -> None:
        stream = TrackingStream(b"")
        with mock.patch.object(
            tu.urllib.request, "urlopen", return_value=FakeResp(stream=stream)
        ):
            self.assertIsNone(tu.GitHub("tok")._request("POST", "/x", {"a": 1}))

    def test_oversized_response_fails_closed_and_bounded(self) -> None:
        payload = b'{"x": "' + b"a" * 5000 + b'"}'
        stream = TrackingStream(payload)
        with mock.patch.object(tu, "MAX_PAGE_BYTES", 256), mock.patch.object(
            tu.urllib.request, "urlopen", return_value=FakeResp(stream=stream)
        ):
            with self.assertRaisesRegex(RuntimeError, "GitHub response exceeds 256"):
                tu.GitHub("tok").get_issue("o/core", 13)
        self.assertEqual(stream.pos, 257)

    def test_response_exactly_at_limit_passes(self) -> None:
        payload = json.dumps({"number": 13}).encode("utf-8")
        stream = TrackingStream(payload)
        with mock.patch.object(tu, "MAX_PAGE_BYTES", len(payload)), mock.patch.object(
            tu.urllib.request, "urlopen", return_value=FakeResp(stream=stream)
        ):
            issue = tu.GitHub("tok").get_issue("o/core", 13)
        self.assertEqual(issue, {"number": 13})



class BoundedLocalReadsTest(unittest.TestCase):
    """P3: локальные чтения конфига/скриншота/артефактов в test_user.py."""

    def test_limits_aligned_with_gitleaks_meta(self) -> None:
        self.assertEqual(tu.MAX_CONFIG_BYTES, 1024 * 1024)
        self.assertEqual(tu.MAX_JSON_BYTES, 1024 * 1024)

    def test_bounded_bytes_at_limit_and_oversize(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.json"
            path.write_bytes(b"x" * 100)
            self.assertEqual(
                tu._read_bounded_bytes(path, 100, what="f.json"), b"x" * 100
            )
            with self.assertRaises(OSError) as ctx:
                tu._read_bounded_bytes(path, 99, what="f.json")
            self.assertEqual(ctx.exception.errno, 27)  # EFBIG

    def test_bounded_bytes_rejects_symlink_and_non_regular(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "target.json"
            target.write_bytes(b"{}")
            link = Path(tmp) / "link.json"
            link.symlink_to(target)
            with self.assertRaises(OSError):
                tu._read_bounded_bytes(link, 100, what="link.json")
            with self.assertRaises(OSError):
                tu._read_bounded_bytes(Path(tmp), 100, what="dir")
            # no_follow=False (операторский конфиг) сохраняет разыменование.
            self.assertEqual(
                tu._read_bounded_bytes(
                    link, 100, what="link.json", no_follow=False
                ),
                b"{}",
            )

    def test_rename_pairs_normal_and_oversized(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "pairs.yml"
            good.write_text(
                "version: 1\npairs:\n  - old: https://old.test/\n"
                "    new: https://new.test/\n",
                encoding="utf-8",
            )
            self.assertEqual(
                tu.load_rename_pairs(good),
                [{"old": "https://old.test/", "new": "https://new.test/"}],
            )
            big = Path(tmp) / "big.yml"
            big.write_text("x" * (tu.MAX_CONFIG_BYTES + 10), encoding="utf-8")
            self.assertEqual(tu.load_rename_pairs(big), [])
            # Операторский конфиг: симлинк по-прежнему разыменовывается.
            link = Path(tmp) / "link.yml"
            link.symlink_to(good)
            self.assertEqual(
                tu.load_rename_pairs(link),
                [{"old": "https://old.test/", "new": "https://new.test/"}],
            )

    def test_image_data_url_exact_limit_and_symlink(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shot.png"
            path.write_bytes(b"x")
            with mock.patch.object(tu, "MAX_IMAGE_BYTES", 1):
                self.assertIsNotNone(tu.image_data_url(path))
                path.write_bytes(b"xx")
                self.assertIsNone(tu.image_data_url(path))
            target = Path(tmp) / "out.png"
            target.write_bytes(b"\x89PNG")
            link = Path(tmp) / "link.png"
            link.symlink_to(target)
            self.assertIsNone(tu.image_data_url(link))

    def test_browser_findings_oversized_and_symlink_ignored(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            target = out / "real.json"
            target.write_text('{"confirmed": ["y"]}', encoding="utf-8")
            link = out / tu.BROWSER_FINDINGS_NAME
            link.symlink_to(target)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                findings, meta = tu.load_browser_findings(out)
            self.assertEqual(findings, [])
            self.assertEqual(meta, {})
            self.assertIn("OSError", stderr.getvalue())
            link.unlink()
            link.write_text(
                '{"confirmed": ["' + "x" * (tu.MAX_JSON_BYTES + 10) + '"]}',
                encoding="utf-8",
            )
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                findings, meta = tu.load_browser_findings(out)
            self.assertEqual(findings, [])
            self.assertEqual(meta, {})
            self.assertIn("OSError", stderr.getvalue())

    def test_ingest_browser_only_oversized_and_symlink_verdict(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            real = out / "real-verdict.json"
            real.write_text('{"verdict": "done"}', encoding="utf-8")
            (out / "verdict.json").symlink_to(real)
            (out / "test-user-findings.json").write_text(
                '{"findings": []}' + " " * (tu.MAX_JSON_BYTES + 10),
                encoding="utf-8",
            )
            args = mock.Mock(issue_repo="o/core", out_dir=out)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(
                io.StringIO()
            ):
                rc = tu.ingest_browser_only(args)
            self.assertEqual(rc, 0)
            verdict = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
            self.assertEqual(verdict["verdict"], "")  # симлинк не прочитан
            self.assertEqual(verdict["findings"], [])  # oversize пропущен
            self.assertIn("verdict.json unreadable", stderr.getvalue())
            self.assertIn("existing findings unreadable", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
