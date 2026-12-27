"""Регрессия P2 №8: redact и капы HTTP-ответов extract_lesson.

- GitHubAPI._request: тело HTTP-ошибки капается (64K) и редактируется ДО
  среза [:300]; URLError.reason и invalid JSON тоже редактируются.
- post_json (NVIDIA): тело HTTP-ошибки капается и редактируется ДО среза.
- main: stderr `error:` редактируется.
- Не-raw JSON ответы GitHub и NIM читаются через _read_limited (кап), а не
  безлимитным resp.read().
- Граница 300: секрет, пересекающий срез, не должен утекать частично.
- Нормальный путь не меняется: JSON и тело артефакта читаются целиком.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import extract_lesson as extractor  # noqa: E402

GH_TOKEN = "ghp_" + "A" * 30


class _CountingBody(io.BytesIO):
    """Тело ошибки со счётчиком прочитанных байт (проверка капа чтения)."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.bytes_read = 0

    def read(self, n: int = -1) -> bytes:
        chunk = super().read(n)
        self.bytes_read += len(chunk)
        return chunk


def _http_error(
    url: str, code: int, body: bytes
) -> tuple[urllib.error.HTTPError, _CountingBody]:
    stream = _CountingBody(body)
    return (
        urllib.error.HTTPError(
            url, code, "err", {"Content-Length": str(len(body))}, stream
        ),
        stream,
    )


class _Opener:
    """Подмена _opener: отдаёт заранее заданный результат/исключение."""

    def __init__(self, result):
        self.result = result
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


class _FakeResponse:
    """Потоковый ответ: отдаёт body порциями, помнит максимальный read()."""

    def __init__(self, body: bytes, content_length: int | None = None) -> None:
        self._body = io.BytesIO(body)
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)
        self.max_read_request: int | None = None

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            self.max_read_request = -1
        else:
            self.max_read_request = max(self.max_read_request or 0, n)
        return self._body.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _with_opener(test: unittest.TestCase, opener: _Opener):
    old = extractor._opener
    extractor._opener = opener
    test.addCleanup(setattr, extractor, "_opener", old)


class GitHubHttpRedactTest(unittest.TestCase):
    def test_401_error_body_token_redacted(self) -> None:
        body = json.dumps({"message": f"Bad credentials {GH_TOKEN}"}).encode()
        err, _stream = _http_error("https://api.github.com/x", 401, body)
        _with_opener(self, _Opener(err))
        client = extractor.GitHubAPI("")
        with self.assertRaises(extractor.ExtractError) as ctx:
            client.get_run("repo/x", "1")
        msg = str(ctx.exception)
        self.assertNotIn(GH_TOKEN, msg)
        self.assertNotIn("ghp_", msg)
        self.assertIn("401", msg)
        self.assertIn("***", msg)

    def test_300_boundary_redact_before_slice(self) -> None:
        # Секрет начинается до 300 и продолжается за 300: срез [:300] ДО
        # redact оставил бы "ghp_AAAA..." частично нераспознанным.
        body = ("x" * 280 + " " + GH_TOKEN + " tail").encode()
        err, _stream = _http_error("https://api.github.com/x", 401, body)
        _with_opener(self, _Opener(err))
        client = extractor.GitHubAPI("")
        with self.assertRaises(extractor.ExtractError) as ctx:
            client.get_run("repo/x", "1")
        msg = str(ctx.exception)
        self.assertNotIn("ghp_", msg)
        self.assertNotIn("AAAA", msg)
        self.assertIn("***", msg)
        # detail после redact всё ещё срезается до 300.
        self.assertLessEqual(len(msg), 80 + 300)

    def test_error_body_read_is_capped(self) -> None:
        # Тело ошибки 200K: читаем не больше 64K, статус сохраняется.
        body = b"x" * (extractor.MAX_HTTP_ERROR_BYTES + 100_000) + GH_TOKEN.encode()
        err, stream = _http_error("https://api.github.com/x", 500, body)
        _with_opener(self, _Opener(err))
        client = extractor.GitHubAPI("")
        with self.assertRaises(extractor.ExtractError) as ctx:
            client.get_run("repo/x", "1")
        msg = str(ctx.exception)
        self.assertIn("500", msg)
        self.assertNotIn(GH_TOKEN, msg)
        self.assertLessEqual(len(msg), 100 + 300)
        self.assertLessEqual(stream.bytes_read, extractor.MAX_HTTP_ERROR_BYTES)

    def test_urlerror_reason_redacted(self) -> None:
        err = urllib.error.URLError(f"proxy auth failed {GH_TOKEN}")
        _with_opener(self, _Opener(err))
        client = extractor.GitHubAPI("")
        with self.assertRaises(extractor.ExtractError) as ctx:
            client.get_run("repo/x", "1")
        self.assertNotIn("ghp_", str(ctx.exception))

    def test_invalid_json_body_redacted(self) -> None:
        resp = _FakeResponse(f"not json {GH_TOKEN}".encode())
        _with_opener(self, _Opener(resp))
        client = extractor.GitHubAPI("")
        with self.assertRaises(extractor.ExtractError) as ctx:
            client.get_run("repo/x", "1")
        self.assertNotIn("ghp_", str(ctx.exception))

    def test_non_raw_json_response_capped(self) -> None:
        resp = _FakeResponse(b"{" + b" " * extractor.MAX_HTTP_BODY_BYTES + b"}")
        _with_opener(self, _Opener(resp))
        client = extractor.GitHubAPI("")
        with self.assertRaises(extractor.ExtractError) as ctx:
            client.list_run_artifacts("repo/x", "1")
        self.assertIn("exceeds", str(ctx.exception))
        # Безлимитный read() (n=-1) не вызывается.
        self.assertNotEqual(resp.max_read_request, -1)

    def test_non_raw_json_content_length_over_cap_rejected(self) -> None:
        resp = _FakeResponse(
            b"{}", content_length=extractor.MAX_HTTP_BODY_BYTES + 1
        )
        _with_opener(self, _Opener(resp))
        client = extractor.GitHubAPI("")
        with self.assertRaises(extractor.ExtractError) as ctx:
            client.list_run_artifacts("repo/x", "1")
        self.assertIn("declares", str(ctx.exception))

    def test_normal_json_path_unchanged(self) -> None:
        payload = {"id": 42, "name": "agent work issue-1", "conclusion": "success"}
        resp = _FakeResponse(json.dumps(payload).encode())
        _with_opener(self, _Opener(resp))
        client = extractor.GitHubAPI("")
        self.assertEqual(client.get_run("repo/x", "42"), payload)

    def test_raw_zip_path_still_works(self) -> None:
        body = b"PK\x03\x04zipbytes"
        resp = _FakeResponse(body, content_length=len(body))
        _with_opener(self, _Opener(resp))
        client = extractor.GitHubAPI("")
        data = client._request("GET", "/zip", raw=True)
        self.assertEqual(data, body)


class NvidiaHttpRedactTest(unittest.TestCase):
    def _with_env(self, name: str, value: str):
        old = os.environ.get(name)
        os.environ[name] = value
        def restore():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old
        self.addCleanup(restore)

    def test_500_body_token_redacted(self) -> None:
        body = json.dumps({"error": f"upstream error token={GH_TOKEN}"}).encode()
        err, _stream = _http_error(extractor.NVIDIA_URL, 500, body)
        _with_opener(self, _Opener(err))
        with self.assertRaises(extractor.ExtractError) as ctx:
            extractor.post_json(extractor.NVIDIA_URL, {}, {}, 10)
        msg = str(ctx.exception)
        self.assertNotIn("ghp_", msg)
        self.assertIn("500", msg)
        self.assertIn("***", msg)

    def test_500_body_env_secret_redacted(self) -> None:
        secret = "plainSecretValue123456"
        self._with_env("NIM_API_KEY", secret)
        body = f"denied for key {secret}".encode()
        err, _stream = _http_error(extractor.NVIDIA_URL, 500, body)
        _with_opener(self, _Opener(err))
        with self.assertRaises(extractor.ExtractError) as ctx:
            extractor.post_json(extractor.NVIDIA_URL, {}, {}, 10)
        msg = str(ctx.exception)
        self.assertNotIn(secret, msg)
        self.assertIn("***", msg)

    def test_300_boundary_redact_before_slice(self) -> None:
        body = ("x" * 280 + " " + GH_TOKEN + " tail").encode()
        err, _stream = _http_error(extractor.NVIDIA_URL, 500, body)
        _with_opener(self, _Opener(err))
        with self.assertRaises(extractor.ExtractError) as ctx:
            extractor.post_json(extractor.NVIDIA_URL, {}, {}, 10)
        msg = str(ctx.exception)
        self.assertNotIn("ghp_", msg)
        self.assertNotIn("AAAA", msg)
        self.assertIn("***", msg)
        self.assertLessEqual(len(msg), 40 + 300)

    def test_error_body_read_is_capped(self) -> None:
        body = b"x" * (extractor.MAX_HTTP_ERROR_BYTES + 100_000)
        err, stream = _http_error(extractor.NVIDIA_URL, 500, body)
        _with_opener(self, _Opener(err))
        with self.assertRaises(extractor.ExtractError) as ctx:
            extractor.post_json(extractor.NVIDIA_URL, {}, {}, 10)
        msg = str(ctx.exception)
        self.assertIn("500", msg)
        self.assertLessEqual(len(msg), 40 + 300)
        self.assertLessEqual(stream.bytes_read, extractor.MAX_HTTP_ERROR_BYTES)

    def test_urlerror_reason_redacted(self) -> None:
        err = urllib.error.URLError(f"tls failed {GH_TOKEN}")
        _with_opener(self, _Opener(err))
        with self.assertRaises(extractor.ExtractError) as ctx:
            extractor.post_json(extractor.NVIDIA_URL, {}, {}, 10)
        self.assertNotIn("ghp_", str(ctx.exception))

    def test_response_capped(self) -> None:
        resp = _FakeResponse(b"{" + b" " * extractor.MAX_NIM_BODY_BYTES + b"}")
        _with_opener(self, _Opener(resp))
        with self.assertRaises(extractor.ExtractError) as ctx:
            extractor.post_json(extractor.NVIDIA_URL, {}, {}, 10)
        self.assertIn("exceeds", str(ctx.exception))
        self.assertNotEqual(resp.max_read_request, -1)

    def test_normal_json_path_unchanged(self) -> None:
        payload = {"choices": [{"message": {"content": "ok"}}]}
        resp = _FakeResponse(json.dumps(payload).encode())
        _with_opener(self, _Opener(resp))
        self.assertEqual(
            extractor.post_json(extractor.NVIDIA_URL, {"a": 1}, {}, 10), payload
        )


class MainStderrRedactTest(unittest.TestCase):
    def test_main_stderr_401_redacts_token(self) -> None:
        body = json.dumps({"message": f"Bad credentials {GH_TOKEN}"}).encode()
        err, _stream = _http_error("https://api.github.com/x", 401, body)
        opener = _Opener(err)
        old_opener = extractor._opener
        extractor._opener = opener
        try:
            with tempfile.TemporaryDirectory() as tmp:
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    rc = extractor.main(
                        [
                            "--run-id",
                            "1",
                            "--work-repo",
                            "repo/x",
                            "--out",
                            str(Path(tmp) / "draft.json"),
                            "--quarantine",
                            str(Path(tmp) / "quarantine"),
                        ]
                    )
        finally:
            extractor._opener = old_opener
        self.assertEqual(rc, 1)
        text = stderr.getvalue()
        self.assertIn("error:", text)
        self.assertNotIn("ghp_", text)
        self.assertNotIn(GH_TOKEN, text)
        self.assertNotIn("Traceback", text)

    def test_main_stderr_redacts_error_raised_elsewhere(self) -> None:
        # Даже если ExtractError пришёл не из HTTP-слоя, main его редактирует.
        def boom(**kwargs):
            raise extractor.ExtractError(f"failure token {GH_TOKEN}")

        old = extractor.extract_lesson
        extractor.extract_lesson = boom
        try:
            with tempfile.TemporaryDirectory() as tmp:
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    rc = extractor.main(
                        [
                            "--run-id",
                            "1",
                            "--out",
                            str(Path(tmp) / "draft.json"),
                            "--quarantine",
                            str(Path(tmp) / "quarantine"),
                        ]
                    )
        finally:
            extractor.extract_lesson = old
        self.assertEqual(rc, 1)
        self.assertNotIn("ghp_", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
