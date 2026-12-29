#!/usr/bin/env python3
"""Resolve the repository scope for ``actions/create-github-app-token``.

Печатает в stdout comma-separated список **имён** репозиториев (без owner).
Вызывается work/agent workflow ДО ``actions/create-github-app-token``;
результат передаётся в токены как ``steps.resolve.outputs.target`` и
``steps.resolve.outputs.issue``.

Два независимых списка: target-токен (checkout target) получает только
target-репо, issue-токен (комментарии/прогресс) — только issue-репо.
``--emit`` выбирает, какой список напечатать (``both`` — старый формат:
target,issue с дедупликацией).

Валидация (любой сбой -> сообщение в stderr и exit 2) общая с
``repo_scope.py``: формат ``owner/name``, совпадение owner, immune-list
(дефолтные гейт-репо из ``DEFAULT_IMMUNE_REPOS``). Наружу отдаются имена без owner: action
``create-github-app-token`` с параметром ``owner`` ожидает именно имена —
``owner/name`` он превращает в ``/repos/<owner>/<owner>%2F<name>/installation``
(живой баг: все dispatch'и work/agent падали с 404, run 47694918907).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.repo_scope import (  # noqa: E402
    DEFAULT_IMMUNE_LIST,
    parse_immune_list,
    validate_repo,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resolve comma-separated repository scope for create-github-app-token.",
    )
    parser.add_argument("--target-repo", required=True, help="owner/name целевого репозитория")
    parser.add_argument("--issue-repo", required=True, help="owner/name репозитория, где живут issues")
    parser.add_argument(
        "--owner",
        default="",
        help="ожидаемый owner (github.repository_owner); при несовпадении — exit 2",
    )
    parser.add_argument(
        "--immune-list",
        default=DEFAULT_IMMUNE_LIST,
        help="comma-separated список immune-репозиториев (default: %(default)s)",
    )
    parser.add_argument(
        "--emit",
        choices=("both", "target", "issue"),
        default="both",
        help="какой список печатать: both (target,issue), target или issue",
    )
    args = parser.parse_args()

    immune = set(parse_immune_list(args.immune_list))
    target = validate_repo(args.target_repo, "--target-repo", owner=args.owner, immune=immune)
    issue = validate_repo(args.issue_repo, "--issue-repo", owner=args.owner, immune=immune)

    def name(repo: str) -> str:
        # create-github-app-token с `owner:` ждёт имена без owner.
        return repo.split("/", 1)[1]

    if args.emit == "target":
        print(name(target))
    elif args.emit == "issue":
        print(name(issue))
    else:
        repos: list[str] = []
        seen: set[str] = set()
        for repo in (target, issue):
            key = repo.lower()
            if key in seen:
                continue  # дедупликация target == issue
            seen.add(key)
            repos.append(name(repo))
        print(",".join(repos))
    return 0


if __name__ == "__main__":
    sys.exit(main())
