from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.redact import redact  # noqa: E402


class RedactTest(unittest.TestCase):
    def test_redacts_supported_env_suffixes(self) -> None:
        env = {
            "GH_TOKEN": "tok-12345678",
            "API_KEY": "key-12345678",
            "APP_SECRET": "sec-12345678",
            "DEPLOY_PRIVATE_KEY": "priv-12345678",
            "lowercase_token": "low-12345678",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            out = redact(
                "t=tok-12345678 k=key-12345678 s=sec-12345678 p=priv-12345678 l=low-12345678"
            )
        self.assertEqual(out, "t=*** k=*** s=*** p=*** l=***")

    def test_ignores_short_env_and_unrelated_env(self) -> None:
        env = {
            "SHORT_TOKEN": "1234567",
            "EXACT_TOKEN": "12345678",
            "PATH": "/usr/local/bin:/usr/bin",
            "HOME": "/home/runner/work",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            out = redact("short=1234567 exact=12345678 path=/usr/local/bin:/usr/bin home=/home/runner/work")
        self.assertEqual(out, "short=1234567 exact=*** path=/usr/local/bin:/usr/bin home=/home/runner/work")

    def test_extra_secrets_min_length_and_invalid_values(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            out = redact(
                "a=abc b=abcd c=*** d=None",
                extra_secrets=[None, "", "abc", "***", "abcd"],
            )
        self.assertEqual(out, "a=abc b=*** c=*** d=None")

    def test_longest_first_prevents_partial_tail_leak(self) -> None:
        env = {
            "SHORT_KEY": "secret-12",
            "LONG_KEY": "secret-123456-tail",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            out_env = redact("val=secret-123456-tail")
            out_extra = redact(
                "x=abcd-efgh-ijkl",
                extra_secrets=["abcd", "abcd-efgh-ijkl", "efgh"],
            )
        self.assertEqual(out_env, "val=***")
        self.assertEqual(out_extra, "x=***")

    def test_extra_secrets_duplicates_with_nested_prefix(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            out = redact(
                "v=abcd-efgh",
                extra_secrets=["abcd", "abcd-efgh", "abcd", "efgh"],
            )
        self.assertEqual(out, "v=***")

    def test_env_duplicate_values_redacted_once_longest_first(self) -> None:
        env = {
            "A_SECRET": "abcd-efgh",
            "B_SECRET": "abcd-efgh",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            out = redact("v=abcd-efgh")
        self.assertEqual(out, "v=***")
        self.assertNotIn("efgh", out)

    def test_empty_and_none_input(self) -> None:
        with mock.patch.dict(os.environ, {"API_KEY": "secret-123456"}, clear=True):
            self.assertEqual(redact(""), "")
            self.assertEqual(redact(None), "")

    def test_no_secrets_returns_text_unchanged(self) -> None:
        with mock.patch.dict(os.environ, {"HOME": "/home/user"}, clear=True):
            self.assertEqual(redact("hello world"), "hello world")


if __name__ == "__main__":
    unittest.main()
