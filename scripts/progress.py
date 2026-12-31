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

from scripts.json_bounds import loads_bounded  # noqa: E402
from scripts.redact import redact  # noqa: E402

MARKER = "<!-- harness-progress v1 -->"
STATE_MARKER = "<!-- harness-state v1 -->"
API = "https://api.github.com"
STAGES = ["queued", "dispatch", "agent", "patch", "verify", "pr", "external", "merge", "done"]
MAX_DETAIL_CHARS = 300
ALLOWED_URL_PREFIX = "https://github.com/"
MAX_HTTP_BODY_BYTES = 4 * 1024 * 1024
MAX_PREVIOUS_RUN_DEPTH = 8


def _effective_port(parts: urllib.parse.SplitResult) -> int | None:
    if parts.port is not None:
        return parts.port
    if parts.scheme == "https":
        return 443
    if parts.scheme == "http":
        return 80
    return None


def _same_origin(url_a: str, url_b: str) -> bool:
    a = urllib.parse.urlsplit(url_a)
    b = urllib.parse.urlsplit(url_b)
    return (a.scheme.lower(), (a.hostname or "").lower(), _effective_port(a)) == (
        b.scheme.lower(),
        (b.hostname or "").lower(),
        _effective_port(b),
    )


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Не следовать cross-origin редиректам: Bearer не уходит на чужой хост."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _same_origin(req.full_url, newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler)


def _open(req: urllib.request.Request, timeout: int):
    """Opener для GitHub API; тесты могут патчить эту точку."""
    return _OPENER.open(req, timeout=timeout)


def _read_limited(resp, limit: int = MAX_HTTP_BODY_BYTES) -> bytes:
    data = resp.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"GitHub API response exceeds {limit} bytes")
    return data


def safe_url(url: Any) -> str:
    """Только https-ссылка на github.com без userinfo/порта/опасных символов.

    url приходит из workflow/событий и попадает в `[label](url)`: javascript:
    или чужой хост превратили бы markdown-комментарий в XSS/phishing; скобка
    или пробел ломают ссылку. Невалидный/чужой URL -> "" (рендерится без
    ссылки). Значение редактируется redact до проверки.
    """
    text = redact(str(url or "")).strip()
    if not text.startswith(ALLOWED_URL_PREFIX):
        return ""
    if any(ch in text for ch in "()<>\"'`\\ \t\r\n"):
        return ""
    try:
        parts = urllib.parse.urlsplit(text)
        port = parts.port
    except ValueError:
        return ""
    if (
        parts.scheme != "https"
        or parts.netloc != "github.com"
        or parts.hostname != "github.com"
        or parts.username is not None
        or parts.password is not None
        or port is not None
    ):
        return ""
    return text


def sanitize_detail(value: Any) -> str:
    """detail для комментария: без поломки markdown/маркеров и без секретов.

    detail может нести недоверенный текст (stderr/ответ модели): `-->` или
    `<!-- harness-state v1 -->` подделали бы/разорвали комментарий, ``` —
    закрыл бы json-блок маркера, переводы строк ломают пункт списка. HTML-
    комментарии экранируются, backtick-заборы заменяются, управляющие
    символы -> пробел, длина ограничена.
    """
    text = redact(str(value or ""))
    text = "".join(" " if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in text)
    text = text.replace("<!--", "&lt;!--").replace("-->", "--&gt;")
    text = text.replace("```", "'''")
    return text[:MAX_DETAIL_CHARS]


def _sanitized_progress(
    progress: dict[str, Any], _depth: int = 0
) -> dict[str, Any]:
    """Копия progress с очищенными state/detail/url для рендера и JSON-блока."""
    cleaned: dict[str, Any] = {}
    for key, value in progress.items():
        if key == "previous_run" and isinstance(value, dict):
            if _depth >= MAX_PREVIOUS_RUN_DEPTH:
                cleaned[key] = {}
            else:
                cleaned[key] = _sanitized_progress(value, _depth + 1)
            continue
        if key not in STAGES or not isinstance(value, dict):
            cleaned[key] = value
            continue
        item = dict(value)
        state = "".join(
            ch for ch in str(item.get("state") or "pending") if ch.isalnum() or ch in "_-"
        )[:32] or "pending"
        item["state"] = state
        item["detail"] = sanitize_detail(item.get("detail") or "")
        item["url"] = safe_url(item.get("url") or "")
        cleaned[key] = item
    return cleaned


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
    with _open(req, timeout=30) as resp:
        payload = _read_limited(resp)
        return (
            loads_bounded(
                payload.decode("utf-8", errors="replace"),
                max_chars=MAX_HTTP_BODY_BYTES,
            )
            if payload
            else None
        )


def render(progress: dict[str, Any]) -> str:
    progress = _sanitized_progress(progress)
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
                parsed = loads_bounded(
                    payload[start : end + 1], max_chars=MAX_HTTP_BODY_BYTES
                )
                if isinstance(parsed, dict):
                    progress = parsed
            except ValueError:
                pass
        comment_id = int(comment["id"])
        break

    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/")
    url = args.url
    if not url and args.stage in ("agent", "patch") and os.environ.get("GITHUB_REPOSITORY"):
        url = f"{server}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    progress[args.stage] = {
        "state": args.state,
        "detail": sanitize_detail(args.detail),
        "url": safe_url(url),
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
