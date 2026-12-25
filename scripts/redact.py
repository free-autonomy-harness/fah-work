#!/usr/bin/env python3
"""Unified secret redaction for harness."""

from __future__ import annotations

from collections.abc import Iterable
import os
from typing import Any

_SECRET_ENV_SUFFIXES = ("_TOKEN", "_KEY", "_SECRET", "_PRIVATE_KEY")


def _is_secret_env_name(name: str) -> bool:
    """Return True if env var name ends with a secret suffix or _<ASCII_DIGITS>."""
    upper = name.upper()
    if upper.endswith(_SECRET_ENV_SUFFIXES):
        return True
    head, sep, tail = upper.rpartition("_")
    return bool(
        sep
        and tail.isascii()
        and tail.isdigit()
        and head.endswith(_SECRET_ENV_SUFFIXES)
    )


def redact(text: str | None, *, extra_secrets: Iterable[Any] | None = None) -> str:
    """
    Redact secrets from text.

    Scans:
    1. Environment variables ending in _TOKEN, _KEY, _SECRET, _PRIVATE_KEY,
       with an optional _<N> ASCII-digit suffix (len >= 8)
    2. Any extra secrets provided explicitly (len >= 4)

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
    return result


if __name__ == "__main__":
    import sys
    text = sys.stdin.read()
    print(redact(text))