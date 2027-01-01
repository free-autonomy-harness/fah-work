#!/usr/bin/env python3
"""Единый helper валидации repository scope для App-токенов.

Печатает в stdout **имя** репозитория без owner (``actions/create-github-app-token``
с параметром ``owner:`` ожидает именно имя). Валидация (любой сбой -> stderr и
exit 2):

  * формат ``owner/name`` по regex ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$;
  * owner совпадает с ``--owner`` (если передан) — case-insensitive;
  * репозиторий не входит в immune-list (дефолтные гейт-репо из
    ``DEFAULT_IMMUNE_REPOS``);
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
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, NoReturn

REPO_RE = re.compile(
    r"^(?!\.(?:/|\Z))(?!.*/\.\Z)(?!.*\.\.)[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\Z"
)


# --- A-39: identity репозиториев из fah.config.yml -------------------------
# Карта owner/repos живёт в fah.config.yml каждого репо; здесь — её пин
# (REPO_ANCHOR + хеш), зеркало scripts/common.py в fah-core: копии без
# общих пакетов сверяются пином, дрейф = fail-closed (validate на импорте
# + сверка конфига в canonical_repo()). Rename = правка конфигов и пина.
ROOT = Path(__file__).resolve().parents[1]
FAH_CONFIG_FILE = ROOT / "fah.config.yml"
REPO_ANCHOR = {
    "owner": "free-autonomy-harness",
    "repos": {
        "core": "fah-core",
        "manage": "fah-manage-settings",
        "verify": "fah-verify",
        "work": "fah-work",
        "shell": "fah-shell",
        "docs": "fah-docs",
        "connection": "fah-connection",
        "console": "fah-console",

        "proxy": "fah-proxy",
    },
}
REPO_MAP_SHA256 = (
    "4c3f6fc9ca0d09f0b64d98b0a8904f66f1bed7e7a11831d7bbfb400cf4c2a269"
)
_REPO_ANCHOR_ROLES = frozenset(REPO_ANCHOR["repos"])
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class RepoConfigError(ValueError):
    """fah.config.yml отсутствует/битый или карта owner/repos разошлась с пином."""


def _repo_map_digest(owner: Any, repos: Any) -> str:
    payload = json.dumps(
        {"owner": owner, "repos": repos}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_repo_anchor(anchor: Any = None) -> dict:
    """Строгая проверка пина: ключи/роли точ-в-точь, regex, уникальность,
    хеш == REPO_MAP_SHA256. Отклонение → RepoConfigError."""
    anchor = REPO_ANCHOR if anchor is None else anchor
    if not isinstance(anchor, dict) or set(anchor) != {"owner", "repos"}:
        raise RepoConfigError("REPO_ANCHOR: нужны ровно ключи owner/repos")
    owner, repos = anchor.get("owner"), anchor.get("repos")
    if not isinstance(owner, str) or not _REPO_NAME_RE.match(owner):
        raise RepoConfigError(f"REPO_ANCHOR: битый owner {owner!r}")
    if not isinstance(repos, dict) or set(repos) != _REPO_ANCHOR_ROLES:
        raise RepoConfigError(
            f"REPO_ANCHOR: роли {sorted(repos or {})} != {sorted(_REPO_ANCHOR_ROLES)}"
        )
    for role, name in repos.items():
        if not isinstance(name, str) or not _REPO_NAME_RE.match(name):
            raise RepoConfigError(f"REPO_ANCHOR: битое имя роли {role}={name!r}")
    if len(set(repos.values())) != len(repos):
        raise RepoConfigError("REPO_ANCHOR: дубли канонических имён")
    if _repo_map_digest(owner, repos) != REPO_MAP_SHA256:
        raise RepoConfigError("REPO_ANCHOR: хеш карты не совпал с REPO_MAP_SHA256")
    return anchor


validate_repo_anchor()
_FAH_CONFIG_CACHE: dict | None = None


def load_fah_config(path: Path | None = None) -> dict:
    """Ленивый загрузчик fah.config.yml: нет файла/битый YAML → {}.
    Identity-пути ходят через canonical_repo() (строгая сверка с пином)."""
    global _FAH_CONFIG_CACHE
    if path is None and _FAH_CONFIG_CACHE is not None:
        return _FAH_CONFIG_CACHE
    cfg_path = FAH_CONFIG_FILE if path is None else Path(path)
    data: dict = {}
    try:
        import yaml

        with cfg_path.open(encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if isinstance(loaded, dict):
            data = loaded
    except Exception:
        data = {}
    if path is None:
        _FAH_CONFIG_CACHE = data
    return data


def canonical_repo(role: str, config: dict | None = None) -> str:
    """Канонический full_name по роли из fah.config.yml (fail-closed).

    Не путать с test_user_requests.canonical_repo() — тот резолвит
    исторические rename-имена в актуальные и живёт в своём модуле."""
    cfg = load_fah_config() if config is None else config
    owner, repos = cfg.get("owner"), cfg.get("repos")
    if not isinstance(owner, str) or not isinstance(repos, dict) or not repos:
        raise RepoConfigError("fah.config.yml: нет owner/repos — canonical_repo недоступен")
    if owner != REPO_ANCHOR["owner"] or dict(repos) != REPO_ANCHOR["repos"]:
        raise RepoConfigError("fah.config.yml: карта owner/repos разошлась с REPO_ANCHOR-пином")
    if role not in repos:
        resolved = normalize_repo(role, cfg)
        if resolved.casefold() != str(role).strip().casefold():
            return resolved
        raise RepoConfigError(f"неизвестная роль репо {role!r}; роли: {sorted(repos)}")
    return f"{owner}/{repos[role]}"


def normalize_repo(value: Any, config: dict | None = None) -> str:
    """Переходная нормализация к каноническому full_name (A-39): канон или
    алиас из ``repo_aliases`` конфига → канон; неизвестное внешнее — как есть.
    Карта при этом сверяется с пином. Сравнения — через same_repo()."""
    cfg = load_fah_config() if config is None else config
    owner, repos = cfg.get("owner"), cfg.get("repos")
    if not isinstance(owner, str) or not isinstance(repos, dict) or not repos:
        raise RepoConfigError("fah.config.yml: нет owner/repos — normalize_repo недоступен")
    if owner != REPO_ANCHOR["owner"] or dict(repos) != REPO_ANCHOR["repos"]:
        raise RepoConfigError("fah.config.yml: карта owner/repos разошлась с REPO_ANCHOR-пином")
    text = str(value or "").strip()
    if not text:
        return text
    by_full = {f"{owner}/{name}".casefold(): f"{owner}/{name}" for name in repos.values()}
    by_bare = {name.casefold(): full for name, full in
               ((name, f"{owner}/{name}") for name in repos.values())}
    low = text.casefold()
    if low in by_full:
        return by_full[low]
    if low in by_bare:
        return by_bare[low]
    aliases = cfg.get("repo_aliases") or {}
    if isinstance(aliases, dict):
        for alias_key, target in aliases.items():
            if str(alias_key).strip().casefold() != low:
                continue
            tgt = str(target).strip()
            if tgt in repos:
                return f"{owner}/{repos[tgt]}"
            if tgt.casefold() in by_full:
                return by_full[tgt.casefold()]
            if tgt.casefold() in by_bare:
                return by_bare[tgt.casefold()]
            raise RepoConfigError(f"repo_aliases: битый target {target!r} для {alias_key!r}")
    return text


def same_repo(left: Any, right: Any, config: dict | None = None) -> bool:
    return normalize_repo(left, config).casefold() == normalize_repo(right, config).casefold()


def canonical_owner(config: dict | None = None) -> str:
    cfg = load_fah_config() if config is None else config
    canonical_repo("core", cfg)
    return str(cfg["owner"])


def _anchor_repo(role: str) -> str:
    """Full_name прямо из REPO_ANCHOR-пина (без чтения конфига).

    Только для DEFAULT_IMMUNE_REPOS ниже: импорт repo_scope не должен
    зависеть от наличия fah.config.yml (test_user_requests импортирует
    якорь в чистых unit-контекстах), а иммунный список от дрейфа конфига
    ослабеть не может — пин валидируется на импорте выше, конфиг же
    строго сверяется в canonical_repo() у потребителей."""
    return f"{REPO_ANCHOR['owner']}/{REPO_ANCHOR['repos'][role]}"


DEFAULT_IMMUNE_REPOS = (
    _anchor_repo("manage"),
    _anchor_repo("verify"),
    _anchor_repo("proxy"),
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
    parser.add_argument(
        "--print-immune-list",
        action="store_true",
        help="напечатать DEFAULT_IMMUNE_LIST и выйти (единый источник для workflow)",
    )
    args = parser.parse_args(argv)
    if args.print_immune_list:
        print(DEFAULT_IMMUNE_LIST)
        return 0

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
