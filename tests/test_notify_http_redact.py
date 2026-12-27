"""P2 №7: HTTPError-ветки notify не печатают сырое тело/секрет в stderr.

Дыры, закрытые этим файлом:
- integrations_dispatch() HTTPError печатал тело ответа без redact;
- api()/integrations_dispatch() делали срез ДО redact: секрет на границе
  среза (500/300) утекал частичным префиксом.

Сентинелы собираются в runtime из частей: gitleaks сканирует added lines.
"""
from __future__ import annotations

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
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import notify  # noqa: E402


def http_error(code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://api.github.com/repos/o/fah-connection/dispatches",
        code,
        "Forbidden" if code == 403 else "Error",
        None,
        io.BytesIO(body),
    )


class IntegrationsHttpErrorRedactTest(unittest.TestCase):
    TOKEN_LIKE = "ghp_" + "x" * 36
    ENV_SECRET = "env-" + "s" * 20

    def test_integrations_http_error_body_with_ghp_token_is_redacted(self) -> None:
        body = json.dumps({"message": f"bad credential {self.TOKEN_LIKE}"}).encode()
        error = http_error(403, body)
        env = {"GH_TOKEN": self.TOKEN_LIKE}
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with mock.patch.dict(os.environ, env, clear=False):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    self.assertFalse(
                        notify.integrations_dispatch(
                            "o/fah-connection", "t", {"event_type": "harness-event"}
                        )
                    )
        stderr = fake_err.getvalue()
        self.assertIn("[notify] integrations dispatch failed: 403", stderr)
        self.assertIn("***", stderr)
        self.assertNotIn(self.TOKEN_LIKE, stderr)

    def test_integrations_http_error_body_with_env_secret_is_redacted(self) -> None:
        body = json.dumps({"message": f"leak {self.ENV_SECRET}"}).encode()
        error = http_error(403, body)
        env = {"INTEGRATIONS_SECRET_KEY": self.ENV_SECRET}
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with mock.patch.dict(os.environ, env, clear=False):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    self.assertFalse(
                        notify.integrations_dispatch(
                            "o/fah-connection", "t", {"event_type": "harness-event"}
                        )
                    )
        stderr = fake_err.getvalue()
        self.assertIn("***", stderr)
        self.assertNotIn(self.ENV_SECRET, stderr)

    def test_integrations_http_error_redacts_passed_token(self) -> None:
        """Токен аргумента не обязан лежать в env — передаём extra_secrets."""
        token = "ghp_" + "t" * 36
        body = json.dumps({"message": f"token {token} rejected"}).encode()
        error = http_error(403, body)
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with mock.patch.dict(os.environ, {}, clear=False):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    self.assertFalse(
                        notify.integrations_dispatch(
                            "o/fah-connection", token, {"event_type": "harness-event"}
                        )
                    )
        stderr = fake_err.getvalue()
        self.assertNotIn(token, stderr)
        self.assertIn("***", stderr)

    def test_integrations_http_error_clean_body_preserved(self) -> None:
        body = json.dumps({"message": "Resource not accessible by integration"}).encode()
        error = http_error(403, body)
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with mock.patch.dict(os.environ, {"GH_TOKEN": "x" * 12}, clear=False):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    self.assertFalse(
                        notify.integrations_dispatch(
                            "o/fah-connection", "t", {"event_type": "harness-event"}
                        )
                    )
        stderr = fake_err.getvalue()
        self.assertIn(
            '[notify] integrations dispatch failed: 403 {"message": '
            '"Resource not accessible by integration"} (не влияет на цикл)',
            stderr,
        )

    def test_integrations_boundary_300_secret_not_leaked(self) -> None:
        """Секрет на границе среза 300 не утекает частичным префиксом."""
        secret = "ghp_" + "b" * 36
        body = ("a" * 295 + secret).encode()
        error = http_error(403, body)
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    self.assertFalse(
                        notify.integrations_dispatch(
                            "o/fah-connection", "t", {"event_type": "harness-event"}
                        )
                    )
        stderr = fake_err.getvalue()
        self.assertNotIn("ghp_b", stderr)
        self.assertNotIn(secret[:5], stderr)
        self.assertIn("a" * 295 + "***", stderr)


class ApiBoundaryRedactTest(unittest.TestCase):
    def test_api_boundary_500_secret_not_leaked(self) -> None:
        """api(): секрет на границе 500 режется целиком в ***, без префикса."""
        secret = "ghp_" + "c" * 36
        # 496 + 36 = 532 > 500: срез до redact утёк бы префиксом "ghp_".
        body = ("p" * 496 + secret).encode()
        error = http_error(403, body)
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with mock.patch.dict(os.environ, {"GH_TOKEN": secret}, clear=False):
                with mock.patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                    self.assertIsNone(notify.api("GET", "/repos/o/x", "t"))
        stderr = fake_err.getvalue()
        self.assertNotIn("ghp_c", stderr)
        self.assertNotIn(secret[:5], stderr)
        self.assertIn("p" * 496 + "***", stderr)


if __name__ == "__main__":
    unittest.main()
