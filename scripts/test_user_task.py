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


def issue_task_text(issue: Mapping[str, Any]) -> str:
    """Текст задания из issue: ``# title`` + тело без run-сводки."""
    title = str(issue.get("title") or "").strip()
    body = strip_run_summary(str(issue.get("body") or ""))
    if title and body:
        return f"# {title}\n\n{body}"
    if title:
        return f"# {title}"
    return body


def write_issue_task(out_dir: Path, issue: Mapping[str, Any]) -> bool:
    """Записать task.txt + issue.json; False если title/body пусты."""
    title = str(issue.get("title") or "").strip()
    body = strip_run_summary(str(issue.get("body") or ""))
    text = issue_task_text(issue)
    if not text.strip():
        return False
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / TASK_NAME).write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    (out_dir / ISSUE_JSON_NAME).write_text(
        json.dumps({"title": title, "body": body}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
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
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=timeout) as resp:
        payload = json.loads(resp.read())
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
