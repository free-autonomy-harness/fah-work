#!/usr/bin/env python3
"""Unified secret redaction for harness."""

from __future__ import annotations

from collections.abc import Iterable
import os
import re
from typing import Any

_SECRET_ENV_SUFFIXES = ("_TOKEN", "_KEY", "_SECRET", "_PRIVATE_KEY")

# Secret base suffix followed by one or more _<ASCII digits> groups
# (e.g. _KEY_2, _TOKEN_2_4_8, _PRIVATE_KEY_1_2). Alternation is longest-first
# so _PRIVATE_KEY wins over _KEY; digits are ASCII-only ([0-9], not \d) to
# stay fail-closed on non-ASCII tails like API_KEY_².
_SECRET_ENV_SUFFIX_ALTERNATION = "|".join(
    re.escape(suffix)
    for suffix in sorted(_SECRET_ENV_SUFFIXES, key=len, reverse=True)
)

_SECRET_ENV_TAIL_RE = re.compile(
    rf"(?:{_SECRET_ENV_SUFFIX_ALTERNATION})(?:_[0-9]+)+\Z"
)

# High-confidence secret shapes, independent of os.environ (a token may leak
# into logs/artifacts from external sources). Mirrors review_fix_spec/task_spec
# FORBIDDEN_PATTERNS and core SECRET_VALUE_RES without a cross-repo import.
# Leading word boundaries keep ordinary hyphenated words from matching.
SECRET_VALUE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(
        r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    ),
)


def _is_secret_env_name(name: str) -> bool:
    """Return True if env name ends with a secret suffix or _<ASCII_DIGITS> slot(s).

    Matches base names (*_TOKEN/_KEY/_SECRET/_PRIVATE_KEY) and one or more
    trailing numeric slot groups (e.g. _KEY_2_3, _TOKEN_2_4_8). Names that
    merely contain KEY/TOKEN (KEYBOARD, KEY_DATE, K2_KEY0) or end with a
    non-ASCII tail (API_KEY_², КЛЮЧ_1) are not secret names.
    """
    upper = name.upper()
    if upper.endswith(_SECRET_ENV_SUFFIXES):
        return True
    return bool(_SECRET_ENV_TAIL_RE.search(upper))


def redact(text: str | None, *, extra_secrets: Iterable[Any] | None = None) -> str:
    """
    Redact secrets from text.

    Scans:
    1. Environment variables ending in _TOKEN, _KEY, _SECRET, _PRIVATE_KEY,
       with one or more trailing _<N> ASCII-digit slot suffixes (len >= 8)
    2. Any extra secrets provided explicitly (len >= 4)
    3. High-confidence token shapes (ghp_/gho_/ghs_/ghu_/ghr_/github_pat_,
       nvapi-, sk-, xox*, AKIA..., JWT eyJ..., PRIVATE KEY header)

    Secrets are deduplicated and applied longest-first so a shorter prefix/substring
    cannot leave the tail of a longer secret unredacted.
    """
    if not text:
        return ""

    secrets: set[str] = set()
    for name, value in os.environ.items():
        if _is_secret_env_name(name) and value and len(value) >= 8:
            secrets.add(value)

    if extra_secrets:
        for secret in extra_secrets:
            if secret is None:
                continue
            secret_str = str(secret)
            if len(secret_str) >= 4 and secret_str != "***":
                secrets.add(secret_str)

    result = text
    for secret in sorted(secrets, key=len, reverse=True):
        result = result.replace(secret, "***")
    for rx in SECRET_VALUE_RES:
        result = rx.sub("***", result)
    return result


if __name__ == "__main__":
    import sys
    text = sys.stdin.read()
    print(redact(text))