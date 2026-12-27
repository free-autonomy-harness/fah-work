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

    def test_redacts_indexed_env_suffixes(self) -> None:
        env = {
            "NVIDIA_API_KEY_1": "nvapi-key-0001",
            "NVIDIA_API_KEY_16": "nvapi-key-0016",
            "SUBQ_API_KEY_2": "subq-key-0002",
            "CUSTOM_TOKEN_3": "cust-tok-0003",
            "APP_SECRET_4": "app-sec-0004",
            "DEPLOY_PRIVATE_KEY_5": "priv-key-0005",
            "lowercase_token_6": "low-tok-0006",
            "FOO_BAR_1": "not-a-secret-1",
            "API_KEY_": "not-a-secret-2",
            "API_KEY_1A": "not-a-secret-3",
            "API_KEY_²": "not-a-secret-4",
            "SHORT_KEY_1": "1234567",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            out = redact(
                "n1=nvapi-key-0001 n16=nvapi-key-0016 s2=subq-key-0002 "
                "c3=cust-tok-0003 a4=app-sec-0004 p5=priv-key-0005 l6=low-tok-0006 "
                "ok1=not-a-secret-1 ok2=not-a-secret-2 ok3=not-a-secret-3 "
                "ok4=not-a-secret-4 short=1234567"
            )
        self.assertEqual(
            out,
            "n1=*** n16=*** s2=*** c3=*** a4=*** p5=*** l6=*** "
            "ok1=not-a-secret-1 ok2=not-a-secret-2 ok3=not-a-secret-3 "
            "ok4=not-a-secret-4 short=1234567",
        )

    def test_no_secrets_returns_text_unchanged(self) -> None:
        with mock.patch.dict(os.environ, {"HOME": "/home/user"}, clear=True):
            self.assertEqual(redact("hello world"), "hello world")

    def test_redacts_high_confidence_token_shapes(self) -> None:
        tokens = {
            "ghp": "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2",
            "gho": "gho_" + "A1b2C3d4E5f6G7h8I9j0K1l2",
            "ghs": "ghs_" + "A1b2C3d4E5f6G7h8I9j0K1l2",
            "ghu": "ghu_" + "A1b2C3d4E5f6G7h8I9j0K1l2",
            "ghr": "ghr_" + "A1b2C3d4E5f6G7h8I9j0K1l2",
            "pat": "github_pat_" + "11ABCDEFG0123456789_abcdefghij",
            "nvapi": "nvapi-" + "AbCdEf0123456789_-xyZ" + "0000",
            "sk": "sk-" + "AbCdEf0123456789abcdefXY",
            "xoxb": "xoxb-" + "1234567890-abcdef",
            "akia": "AKIA" + "ABCDEFGHIJKLMNOP",
            "jwt": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0."
            "dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
            "pk": "-----BEGIN RSA PRIVATE KEY-----",
        }
        with mock.patch.dict(os.environ, {}, clear=True):
            for label, token in tokens.items():
                out = redact(f"before {label}={token} after")
                self.assertNotIn(token, out, label)
                self.assertIn("***", out, label)
            joined = " ".join(tokens.values())
            out = redact(joined)
            for token in tokens.values():
                self.assertNotIn(token, out)

    def test_no_false_positives_on_ordinary_text_and_hashes(self) -> None:
        payload = (
            "long word: "
            + "abcdefghijklmnopqrstuvwxyz0123456789" * 3
            + " hyphens: task-management-configuration-file-name "
            "disk-usage-report-for-the-quarter-2026 "
            "ghp_short gho_123 github_pat_short nvapi-short sk-1 "
            "xoxb-1 AKIA123 eyJshort.eyJshort.eyJshort "
            "sha256: "
            "a3f5c9d2e1b4a6978c0d1e2f3a4b5c6d7e8f9a0b1c2d3e4f5a6b7c8d9e0f1a2b"
            " sha1: 0123456789abcdef0123456789abcdef01234567 "
            "md5: 0123456789abcdef0123456789abcdef "
            "url: https://example.com/a/b/c?x=1 "
            "path: /home/runner/work/repo/file.py"
        )
        with mock.patch.dict(os.environ, {"HOME": "/home/user"}, clear=True):
            self.assertEqual(redact(payload), payload)

    def test_redacts_multi_numeric_slot_suffixes(self) -> None:
        env = {
            "API_KEY_2_3": "multi-key-0001",
            "GH_TOKEN_2_4_8": "multi-tok-0002",
            "A_KEY_1_2_3_4": "multi-key2-0003",
            "X_SECRET_10_20": "multi-sec-0004",
            "DEPLOY_PRIVATE_KEY_1_2": "multi-priv-0005",
            "SHORT_KEY_2_3": "1234567",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            out = redact(
                "k23=multi-key-0001 t248=multi-tok-0002 k1234=multi-key2-0003 "
                "s1020=multi-sec-0004 p12=multi-priv-0005 short=1234567"
            )
        self.assertEqual(
            out,
            "k23=*** t248=*** k1234=*** s1020=*** p12=*** short=1234567",
        )

    def test_ignores_unrelated_key_token_names(self) -> None:
        env = {
            "KEYBOARD": "kbd-12345678",
            "KEY_DATE": "date-12345678",
            "MY_KEY_DATE": "mydate-123456",
            "K2_KEY0": "k2key0-123456",
            "KEY0": "key0-12345678",
            "KEYBOARD_1": "kbd1-12345678",
            "TOKEN_2_3": "tok23-12345678",
            "KEY_ПАРОЛЬ": "ru-12345678",
            "КЛЮЧ_1": "rukey-12345678",
            "API_KEY_²": "sup-12345678",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            out = redact(
                "kbd=kbd-12345678 date=date-12345678 mydate=mydate-123456 "
                "k2=k2key0-123456 k0=key0-12345678 kb1=kbd1-12345678 "
                "t23=tok23-12345678 ru=ru-12345678 ruk=rukey-12345678 "
                "sup=sup-12345678"
            )
        self.assertEqual(
            out,
            "kbd=kbd-12345678 date=date-12345678 mydate=mydate-123456 "
            "k2=k2key0-123456 k0=key0-12345678 kb1=kbd1-12345678 "
            "t23=tok23-12345678 ru=ru-12345678 ruk=rukey-12345678 "
            "sup=sup-12345678",
        )

    def test_lowercase_multi_slot_and_ascii_digits_only(self) -> None:
        env = {
            "lowercase_token_2_3": "low-tok-0001",
            "api_key_1_16": "low-key-0002",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            out = redact("l23=low-tok-0001 l116=low-key-0002")
        self.assertEqual(out, "l23=*** l116=***")


if __name__ == "__main__":
    unittest.main()
