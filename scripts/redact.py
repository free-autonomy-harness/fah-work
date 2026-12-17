#!/usr/bin/env python3
"""Unified secret redaction for harness."""

from __future__ import annotations

from collections.abc import Iterable
import os
from typing import Any

_SECRET_ENV_SUFFIXES = ("_TOKEN", "_KEY", "_SECRET", "_PRIVATE_KEY")


def redact(text: str | None, *, extra_secrets: Iterable[Any] | None = None) -> str:
    """
    Redact secrets from text.

    Scans:
    1. Environment variables ending in _TOKEN, _KEY, _SECRET, _PRIVATE_KEY (len >= 8)
    2. Any extra secrets provided explicitly (len >= 4)

    Secrets are deduplicated and applied longest-first so a shorter prefix/substring
    cannot leave the tail of a longer secret unredacted.
    """
    if not text:
        return ""

    secrets: set[str] = set()
    for name, value in os.environ.items():
        if (
            name.upper().endswith(_SECRET_ENV_SUFFIXES)
            and value
            and len(value) >= 8
        ):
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