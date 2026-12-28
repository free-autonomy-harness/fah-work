#!/usr/bin/env python3
"""Приклеить cost/usage-отчёт прогона в state-комментарий issue (P2.3).

Зачем отдельный скрипт, если notify уже это делает: notify живёт в
событии `workflow_run` агента и срабатывает один раз. А операции нужен
способ **пересчитать стоимость конкретного прогона** и увидеть её в issue:
- когда прогон упал до notify (агент killed) — отчёт всё равно считается;
- когда usage-файлы появились позже или цены модели уточнились;
- для ежедневного учёта cost (A6) — один и тот же путь, а не ручная копипа.

Скрипт НЕ публикует патч и НЕ трогает очередь: он только дописывает блок
«Стоимость прогона» в уже существующий state-комментарий issue. Хвост
комментария переживает последующие обновления state (`core/scripts/common.py`,
`upsert_state` сохраняет «хвост»).

Использование:
    python scripts/attach_cost.py --issue-repo o/fah-core --issue 14 \
        --run-id 47289402248 --artifact-dir artifact
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import notify  # noqa: E402
from notify import attach_cost_report  # noqa: E402
from scripts.redact import redact  # noqa: E402


def _fetch_comments_strict(token: str, repo: str, issue: int) -> list[dict]:
    """Комментарии issue без fail-soft: ошибка GET — исключение, не []."""
    comments: list[dict] = []
    for page in range(1, 11):
        batch = notify.api(
            "GET",
            f"/repos/{repo}/issues/{issue}/comments?per_page=100&page={page}",
            token,
        )
        if not isinstance(batch, list):
            raise RuntimeError("cannot list issue comments")
        comments.extend(batch)
        if len(batch) < 100:
            break
    return comments


def _attach_report(token: str, repo: str, issue: int, markdown: str) -> None:
    """Дописать cost-отчёт в state-комментарий с проверкой факта записи.

    notify.update_state fail-soft глотает ошибки API, поэтому из attach_cost
    нельзя узнать, записалось ли что-то (401/403 -> attached=True). Здесь те же
    шаги update_state, но через notify.api напрямую: ошибка чтения/записи
    поднимается исключением, и attached=True ставится только после успеха.
    """
    comments = _fetch_comments_strict(token, repo, issue)
    state, comment_id = notify.load_marked(comments, notify.STATE_MARKER)
    state.setdefault("iteration", 1)
    state.setdefault("finished", False)
    state.setdefault("plan", [])
    body = notify.render_state(state)
    tail = markdown.strip()
    if tail:
        body = body.rstrip() + "\n\n" + tail
    if comment_id is not None:
        response = notify.api(
            "PATCH",
            f"/repos/{repo}/issues/comments/{comment_id}",
            token,
            {"body": body},
        )
    else:
        response = notify.api(
            "POST",
            f"/repos/{repo}/issues/{issue}/comments",
            token,
            {"body": body},
        )
    if not isinstance(response, dict):
        raise RuntimeError("issue comment write failed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue-repo", required=True, help="owner/name репо с issue")
    parser.add_argument("--issue", required=True, type=int)
    parser.add_argument("--artifact-dir", default="artifact",
                        help="каталог с usage*.json из артефакта прогона")
    parser.add_argument("--run-id", default="",
                        help="id прогона work/agent (для ссылки в отчёте)")
    parser.add_argument("--work-repo", default="",
                        help="owner/name репо work (для ссылки на прогон)")
    parser.add_argument("--dry-run", action="store_true",
                        help="только напечатать отчёт, ничего не писать в GitHub")
    args = parser.parse_args(argv)

    artifact_dir = Path(args.artifact_dir)
    usage_files = sorted(artifact_dir.glob("usage*.json")) if artifact_dir.is_dir() else []
    result: dict[str, object] = {
        "issue_repo": args.issue_repo,
        "issue": args.issue,
        "run_id": args.run_id,
        "usage_files": [p.name for p in usage_files],
        "attached": False,
    }
    if not usage_files:
        result["reason"] = f"нет usage*.json в {artifact_dir}"
        print(json.dumps(result, ensure_ascii=False))
        return 1

    run_url = ""
    if args.run_id and args.work_repo:
        run_url = (
            f"https://github.com/{args.work_repo}/actions/runs/{args.run_id}"
        )
    markdown = attach_cost_report("", artifact_dir, work_run_url=run_url).strip()
    if not markdown:
        result["reason"] = "cost-отчёт пуст (usage-файлы есть, но данных нет)"
        print(json.dumps(result, ensure_ascii=False))
        return 1
    result["cost_chars"] = len(markdown)

    if args.dry_run:
        print(markdown)
        print(json.dumps(result, ensure_ascii=False))
        return 0

    token = os.environ.get("GH_TOKEN", "").strip()
    if not token:
        result["reason"] = "env GH_TOKEN не задан"
        print(json.dumps(result, ensure_ascii=False), file=sys.stderr)
        return 1

    # update_state (notify.py) глотает все исключения и всегда «успешен»:
    # attached=True/rc0 был бы ложью при 401/403. Пишем тем же контрактом,
    # но проверяем факт записи; ошибка -> attached=False и rc!=0.
    try:
        _attach_report(token, args.issue_repo, args.issue, markdown)
    except Exception as exc:  # noqa: BLE001
        result["attached"] = False
        result["reason"] = redact(str(exc))[:300]
        print(f"[attach_cost] cannot attach cost report: {result['reason']}",
              file=sys.stderr)
        print(json.dumps(result, ensure_ascii=False))
        return 1
    result["attached"] = True
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
