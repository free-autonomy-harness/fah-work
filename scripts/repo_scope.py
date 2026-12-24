#!/usr/bin/env python3
"""Единый helper валидации repository scope для App-токенов.

Печатает в stdout **имя** репозитория без owner (``actions/create-github-app-token``
с параметром ``owner:`` ожидает именно имя). Валидация (любой сбой -> stderr и
exit 2):

  * формат ``owner/name`` по regex ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$;
  * owner совпадает с ``--owner`` (если передан) — case-insensitive;
  * репозиторий не входит в immune-list (слой проверки: fah-verify,
    fah-manage-settings);
  * пустой ``--repo`` отклоняется, если не задан ``--allow-empty``
    (опциональные входы workflow, например spec_repo).

Единственное исключение из immune-фильтра -- ``--pr-fix-repo``: его передаёт
только ``task-runner`` для review-fix/pr-fix прогона (kind=pr-fix, ровно
contents:write + pull_requests:read). Обход действует лишь для этого exact
репозитория и лишь для дефолтных гейт-репо из ``DEFAULT_IMMUNE_REPOS``:
произвольная immune-запись остаётся заблокированной, пустой элемент списка --
fail-closed.

Тот же модуль используют ``resolve_token_repos.py`` (два списка для двух
токенов work/agent) и workflows ``work / cost-report``, ``work / test-user``.
"""
from __future__ import annotations

import argparse
import re
import sys
from typing import NoReturn

REPO_RE = re.compile(
    r"^(?!\.(?:/|\Z))(?!.*/\.\Z)(?!.*\.\.)[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z"
)
DEFAULT_IMMUNE_REPOS = (
    "free-autonomy-harness/fah-manage-settings",
    "free-autonomy-harness/fah-verify",
)
DEFAULT_IMMUNE_LIST = ",".join(DEFAULT_IMMUNE_REPOS)
# Узкое исключение review-fix/pr-fix (решение владельца 2026-12-22): чинить PR
# гейт-репо можно, но только exact PR-репо и только для этих дефолтных записей.
PR_FIX_IMMUNE_EXEMPT = frozenset(repo.lower() for repo in DEFAULT_IMMUNE_REPOS)


def fail(message: str) -> NoReturn:
    print(f"repo_scope: {message}", file=sys.stderr)
    raise SystemExit(2)


def is_valid_repo_slug(repo: str) -> bool:
    """Проверить строгий формат ``owner/name`` без ``.``/``..`` и ``..`` внутри сегментов."""
    if not REPO_RE.match(repo):
        return False
    owner_part, name_part = repo.split("/", 1)
    return all(seg not in (".", "..") and ".." not in seg for seg in (owner_part, name_part))


def parse_immune_list(raw: str) -> list[str]:
    """Comma-separated immune-list -> нормализованные ``owner/name`` (lower).

    Пустой элемент — exit 2: immune-фильтр нельзя тихо выключить.
    """
    entries: list[str] = []
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            fail("--immune-list contains an empty entry (refusing to run without the immune filter)")
        if not is_valid_repo_slug(item):
            fail(f"--immune-list entry {item!r} is not in 'owner/name' format")
        entries.append(item.lower())
    return entries


def validate_repo(
    value: str | None,
    flag: str,
    *,
    owner: str = "",
    immune: set[str] | None = None,
    pr_fix_repo: str = "",
) -> str:
    """Проверить ``owner/name`` и вернуть его как есть (trimmed).

    Не возвращает пустую строку: для опциональных входов вызывающий код
    проверяет пустоту сам (repo_scope CLI: ``--allow-empty``).

    ``pr_fix_repo`` -- exact PR-репозиторий review-fix прогона. Immune-list
    обходится только для него, только при точном совпадении и только если он
    входит в дефолтные гейт-репо (``PR_FIX_IMMUNE_EXEMPT``): произвольная
    immune-запись и чужой репозиторий по-прежнему отклоняются.
    """
    repo = (value or "").strip()
    if not repo:
        fail(f"{flag} is empty (expected 'owner/name')")
    if not is_valid_repo_slug(repo):
        fail(f"{flag} {repo!r} is not in 'owner/name' format (^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$)")
    if immune and repo.lower() in immune:
        exempt = (pr_fix_repo or "").strip().lower()
        if not exempt or repo.lower() != exempt or repo.lower() not in PR_FIX_IMMUNE_EXEMPT:
            fail(f"{flag} {repo!r} is an immune repository and cannot be granted to the agent token")
    repo_owner = repo.split("/", 1)[0]
    expected = (owner or "").strip()
    if expected and repo_owner.lower() != expected.lower():
        fail(f"{flag} {repo!r} belongs to {repo_owner!r}, expected owner {expected!r}")
    return repo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate one App-token repository scope.")
    parser.add_argument("--repo", default="", help="owner/name репозитория (может быть пустым с --allow-empty)")
    parser.add_argument("--owner", default="", help="ожидаемый owner (github.repository_owner)")
    parser.add_argument("--immune-list", default=DEFAULT_IMMUNE_LIST)
    parser.add_argument(
        "--pr-fix-repo",
        default="",
        help="exact PR-репозиторий review-fix: только он может обойти immune-list "
        "(и только для дефолтных гейт-репо)",
    )
    parser.add_argument("--allow-empty", action="store_true", help="пустой --repo допустим (опциональный вход)")
    args = parser.parse_args(argv)

    immune = set(parse_immune_list(args.immune_list))
    repo = (args.repo or "").strip()
    if not repo:
        if args.allow_empty:
            return 0
        fail("--repo is empty (expected 'owner/name' or --allow-empty)")
    name = validate_repo(
        repo,
        "--repo",
        owner=args.owner,
        immune=immune,
        pr_fix_repo=args.pr_fix_repo,
    ).split("/", 1)[1]
    print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
