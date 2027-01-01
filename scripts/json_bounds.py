#!/usr/bin/env python3
"""Bounded JSON loading for untrusted files and HTTP bodies.

``json.loads`` raises ``RecursionError`` on deeply nested documents and
accepts non-finite/huge numbers (1e400, NaN, Infinity, >4300-digit ints),
which are not ``ValueError``/``OSError``: callers that catch ValueError still
crash.  ``loads_bounded`` refuses oversized, over-nested and non-finite JSON
with a plain ``ValueError`` before/while parsing.
"""
from __future__ import annotations

import errno
import json
import math
import os
import stat
from pathlib import Path
from typing import Any

JSON_MAX_DEPTH = 100
DEFAULT_MAX_CHARS = 32 * 1024 * 1024


def read_regular_bytes(path: str | Path, max_bytes: int) -> bytes:
    """Read a regular file without following symlinks or blocking on FIFOs."""
    target = Path(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(target, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"{target.name} is not a regular file")
        if st.st_size > max_bytes:
            raise OSError(errno.EFBIG, f"{target.name} exceeds {max_bytes} bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise OSError(errno.EFBIG, f"{target.name} exceeds {max_bytes} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _reject_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON constant: {value}")


def _reject_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number: {value}")
    return number


def loads_bounded(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_depth: int = JSON_MAX_DEPTH,
) -> Any:
    """``json.loads`` with depth/size/number bounds (ValueError on violation)."""
    if len(text) > max_chars:
        raise ValueError("JSON document is too large")
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting exceeds {max_depth}")
        elif ch in "]}":
            depth -= 1
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_reject_float,
    )
