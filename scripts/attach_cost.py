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

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from notify import attach_cost_report, update_state  # noqa: E402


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

    # update_state сам fail-soft: ошибка записи не должна ронять скрипт.
    update_state(token, args.issue_repo, args.issue, {}, extra_body=markdown)
    result["attached"] = True
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
