#!/usr/bin/env python3
"""Обновить живой статус задачи в issue core (тот же маркер, что и в core)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# Скрипт запускается и как `python scripts/progress.py`, и как модуль
# `python -m scripts.progress`, и из uniteст-запуска из корня репозитория.
# Гарантированно добавляем корень, иначе `scripts.redact` не импортируется,
# когда sys.path[0] — каталог scripts/.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.redact import redact  # noqa: E402

MARKER = "<!-- harness-progress v1 -->"
API = "https://api.github.com"
STAGES = ["queued", "dispatch", "agent", "patch", "verify", "pr", "external", "merge", "done"]


def api(method: str, path: str, token: str, data: dict[str, Any] | None = None) -> Any:
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(
        API + path,
        data=body,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "free-autonomy-harness",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = resp.read()
        return json.loads(payload) if payload else None


def render(progress: dict[str, Any]) -> str:
    icons = {"done": "✅", "running": "🔄", "failed": "❌", "skipped": "⏭️", "pending": "⏳"}
    labels = {
        "queued": "Issue в очереди",
        "dispatch": "Диспетчер → work/agent",
        "agent": "Агент и модель",
        "patch": "Патч и guard",
        "verify": "Проверки target",
        "pr": "Pull request",
        "external": "Внешняя проверка",
        "merge": "Merge",
        "done": "Итог",
    }
    lines = ["## Harness: что происходит сейчас", ""]
    for key in STAGES:
        item = progress.get(key) or {}
        state = str(item.get("state") or "pending")
        detail = str(item.get("detail") or "")
        url = str(item.get("url") or "")
        title = f"[{labels[key]}]({url})" if url else labels[key]
        lines.append(
            f"- {icons.get(state, '⏳')} **{title}**: {state}"
            + (f" — {detail}" if detail else "")
        )
    previous = progress.get("previous_run") or {}
    archived = [
        (key, previous.get(key) or {})
        for key in STAGES
        if str((previous.get(key) or {}).get("state") or "pending") != "pending"
    ]
    if archived:
        lines += ["", "<details><summary>Предыдущий прогон (архив)</summary>", ""]
        for key, item in archived:
            state = str(item.get("state") or "pending")
            detail = str(item.get("detail") or "")[:120]
            url = str(item.get("url") or "")
            title = f"[{labels[key]}]({url})" if url else labels[key]
            lines.append(
                f"- {icons.get(state, '⏳')} **{title}**: {state}"
                + (f" — {detail}" if detail else "")
            )
        lines += ["", "</details>"]
    return (
        "\n".join(lines) + "\n\n" + MARKER + "\n```json\n"
        + json.dumps(progress, indent=2, ensure_ascii=False) + "\n```\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/fah-core")
    parser.add_argument("--issue", required=True, type=int)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--state", required=True, choices=["pending", "running", "done", "failed", "skipped"])
    parser.add_argument("--detail", default="")
    parser.add_argument("--url", default="", help="ссылка на Actions/PR для этого этапа")
    args = parser.parse_args()

    token = os.environ.get("GH_TOKEN", "").strip()
    if not token:
        print("error: GH_TOKEN is required", file=sys.stderr)
        return 1

    # Installation token GitHub App не может вызывать /user (403).
    bot = os.environ.get("HARNESS_BOT_LOGIN", "").strip() or "free-autonomy-harness-bot[bot]"
    comments: list[dict[str, Any]] = []
    page = 1
    while True:
        batch = api(
            "GET",
            f"/repos/{args.repo}/issues/{args.issue}/comments?per_page=100&page={page}",
            token,
        ) or []
        comments.extend(batch)
        if len(batch) < 100:
            break
        page += 1

    progress: dict[str, Any] = {}
    comment_id: int | None = None
    for comment in reversed(comments):
        author = str((comment.get("user") or {}).get("login") or "")
        if bot and author != bot:
            continue
        body = str(comment.get("body") or "")
        if MARKER not in body:
            continue
        payload = body.split(MARKER, 1)[1].strip()
        if payload.startswith("```"):
            payload = payload.split("```")[1].strip()
        start, end = payload.find("{"), payload.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(payload[start : end + 1])
                if isinstance(parsed, dict):
                    progress = parsed
            except json.JSONDecodeError:
                pass
        comment_id = int(comment["id"])
        break

    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
    url = args.url
    if not url and args.stage in ("agent", "patch") and os.environ.get("GITHUB_REPOSITORY"):
        url = f"{server}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    progress[args.stage] = {
        "state": args.state,
        "detail": redact(args.detail)[:300],
        "url": url,
    }
    body = render(progress)
    if comment_id is not None:
        api("PATCH", f"/repos/{args.repo}/issues/comments/{comment_id}", token, {"body": body})
    else:
        api(
            "POST",
            f"/repos/{args.repo}/issues/{args.issue}/comments",
            token,
            {"body": body},
        )
    print(f"[progress] {args.stage}={args.state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
