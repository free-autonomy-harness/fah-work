#!/usr/bin/env python3
"""Начальное задание для Harness² browser-схемы из учредительного issue.

Пишет в ``--out-dir``:
- ``task.txt``  — ``# <title>\n\n<body>`` (run-сводка харнеса вырезана);
- ``issue.json`` — ``{"title": ..., "body": ...}`` (тот же чистый текст).

Их читает ``test_user_browser.py`` (``out/task.txt`` / ``out/issue.json``),
когда включена схема ``test_user.harness2``: кандидат B (goal) и ассемблер C
получают цель. Fail-soft по контракту: если issue не прочитан/пуст/нет
токена, шаг не роняет job и не создаёт файлов — задание остаётся пустым,
а схема запускается в деградированном режиме (``TEST_USER_TASK_OPTIONAL``:
A explore + C verify без цели, B пропускается; см. test_user_scheme.py).
Секреты в лог не попадают (redact).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from issue_summary import strip_run_summary
from redact import redact

TASK_NAME = "task.txt"
ISSUE_JSON_NAME = "issue.json"
API_BASE = "https://api.github.com"
USER_AGENT = "harness-test-user/1.0"
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024


def _effective_port(parts: urllib.parse.SplitResult) -> int | None:
    if parts.port is not None:
        return parts.port
    if parts.scheme == "https":
        return 443
    if parts.scheme == "http":
        return 80
    return None


def _same_origin(url_a: str, url_b: str) -> bool:
    try:
        a = urllib.parse.urlsplit(url_a)
        b = urllib.parse.urlsplit(url_b)
        a_origin = (a.scheme.lower(), (a.hostname or "").lower(), _effective_port(a))
        b_origin = (b.scheme.lower(), (b.hostname or "").lower(), _effective_port(b))
    except ValueError:
        # Битый URL/порт в Location — fail-closed: не same-origin.
        return False
    return a_origin == b_origin


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Не следовать cross-origin редиректам: Bearer не уходит на чужой хост."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _same_origin(req.full_url, newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler)


def _open(request: urllib.request.Request, timeout: int):
    return _OPENER.open(request, timeout=timeout)


def _read_limited(resp: Any, limit: int) -> bytes:
    """Прочитать ответ не больше limit байт: гигантский ответ — ValueError."""
    headers = getattr(resp, "headers", None)
    declared = headers.get("Content-Length") if headers is not None else None
    if declared is not None:
        try:
            declared_int = int(declared)
        except (TypeError, ValueError):
            declared_int = None
        if declared_int is not None and declared_int > limit:
            raise ValueError(f"GitHub API response exceeds {limit} bytes")
    try:
        chunk = resp.read(min(1 << 20, limit + 1))
    except TypeError:
        # Объект без read(size) (фейк/старый поток): одно чтение, но размер
        # всё равно проверяется — гигантский ответ даёт ValueError.
        raw = resp.read()
        if len(raw) > limit:
            raise ValueError(f"GitHub API response exceeds {limit} bytes")
        return raw
    chunks: list[bytes] = []
    total = 0
    while chunk:
        total += len(chunk)
        if total > limit:
            raise ValueError(f"GitHub API response exceeds {limit} bytes")
        chunks.append(chunk)
        chunk = resp.read(min(1 << 20, limit + 1 - total))
    return b"".join(chunks)


def issue_task_text(issue: Mapping[str, Any]) -> str:
    """Текст задания из issue: ``# title`` + тело без run-сводки."""
    title = str(issue.get("title") or "").strip()
    body = strip_run_summary(str(issue.get("body") or ""))
    if title and body:
        return f"# {title}\n\n{body}"
    if title:
        return f"# {title}"
    return body


def _write_text_no_follow(path: Path, text: str) -> None:
    """Записать файл атомарно, не следуя симлинкам (tmp O_EXCL|O_NOFOLLOW)."""
    import os
    import secrets

    path = Path(path)
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    dir_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    tmp_name = f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(6)}"
    try:
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644,
            dir_fd=dir_fd,
        )
        try:
            data = text.encode("utf-8")
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("short write")
                view = view[written:]
        finally:
            os.close(fd)
        os.replace(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(dir_fd)


def write_issue_task(out_dir: Path, issue: Mapping[str, Any]) -> bool:
    """Записать task.txt + issue.json; False если title/body пусты."""
    title = str(issue.get("title") or "").strip()
    body = strip_run_summary(str(issue.get("body") or ""))
    text = issue_task_text(issue)
    if not text.strip():
        return False
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_text_no_follow(out_dir / TASK_NAME, text.rstrip("\n") + "\n")
    _write_text_no_follow(
        out_dir / ISSUE_JSON_NAME,
        json.dumps({"title": title, "body": body}, ensure_ascii=False, indent=2)
        + "\n",
    )
    return True


def fetch_issue(
    repo: str,
    number: int,
    token: str,
    *,
    timeout: int = 30,
    opener: Any = None,
) -> dict[str, Any]:
    """GET /repos/{repo}/issues/{number} (stdlib; opener подменяем в тестах)."""
    if not token:
        raise ValueError("GH_TOKEN is empty")
    req = urllib.request.Request(
        f"{API_BASE}/repos/{repo}/issues/{int(number)}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    open_fn = opener or _open
    with open_fn(req, timeout=timeout) as resp:
        payload = json.loads(_read_limited(resp, MAX_HTTP_BODY_BYTES))
    if not isinstance(payload, dict):
        raise ValueError("issue response is not an object")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/repo issue-репозитория")
    parser.add_argument("--issue", required=True, help="номер issue")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    token = ""
    try:
        repo = str(args.repo or "").strip()
        issue_raw = str(args.issue or "").strip()
        if not repo or not issue_raw:
            print(
                "[test-user-task] repo/issue пусты — задание остаётся пустым (fail-soft)",
                file=sys.stderr,
            )
            return 0
        try:
            issue_number = int(issue_raw)
        except ValueError:
            print(
                "[test-user-task] номер issue не число — задание остаётся пустым (fail-soft)",
                file=sys.stderr,
            )
            return 0
        token = os.environ.get("GH_TOKEN", "").strip()
        if not token:
            print(
                "[test-user-task] GH_TOKEN пуст — задание остаётся пустым (fail-soft)",
                file=sys.stderr,
            )
            return 0
        data = fetch_issue(repo, issue_number, token)
        if not write_issue_task(args.out_dir, data):
            print(
                "[test-user-task] issue без title/body — задание остаётся пустым (fail-soft)",
                file=sys.stderr,
            )
            return 0
        print(f"[test-user-task] task written: {len(issue_task_text(data))} chars")
        return 0
    except Exception as exc:  # noqa: BLE001 — fail-soft по контракту шага
        message = redact(
            f"{type(exc).__name__}: {exc}", extra_secrets=[token] if token else None
        )[:400]
        print(
            f"[test-user-task] issue не прочитан, задание остаётся пустым (fail-soft): {message}",
            file=sys.stderr,
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
