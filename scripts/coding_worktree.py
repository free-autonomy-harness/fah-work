#!/usr/bin/env python3
"""Изолированный worktree для coding-субагента и сборка patch artifact.

P3.1: coding-субагент пишет код НЕ в основном workspace, а в отдельном
`git worktree`, созданном от base SHA. После завершения из worktree
собирается unified diff (patch artifact) и кладётся в каталог артефакта
прогона. Основной workspace и checkout base-репозитория должны остаться
нетронутыми — это проверяется снапшотом дерева (fail-closed).

Модуль ничего не знает про сеть и провайдеров: только git + filesystem.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

WORKTREE_PREFIX = "harness-coding-"
DEFAULT_WORKTREE_ROOT_NAME = "harness-coding-worktrees"
# Каталоги, которые не участвуют в снапшоте дерева: служебные/сгенерированные.
SNAPSHOT_SKIP_DIRS = {
    ".git",
    ".harness-subagents",
    "node_modules",
    "dist",
    "build",
    "coverage",
    ".next",
    ".turbo",
    "__pycache__",
}


class CodingError(RuntimeError):
    """Fail-closed: операция нарушает изоляцию worktree."""


def run_git(
    repo: Path,
    *args: str,
    check: bool = True,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Запустить git в репозитории. Ошибка git → CodingError (fail-closed)."""
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        capture_output=True,
        input=stdin,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-500:]
        raise CodingError(f"git {' '.join(args)} failed: {detail}")
    return proc


def is_inside(root: Path, path: Path) -> bool:
    """True, если path лежит внутри root (после resolve симлинков)."""
    try:
        Path(os.path.realpath(path)).relative_to(Path(os.path.realpath(root)))
        return True
    except ValueError:
        return False


def default_worktree_root() -> Path:
    """Каталог worktree по умолчанию: системный temp, не workspace и не out/.

    Важно: worktree не должен попадать в загружаемый артефакт прогона —
    иначе в артефакт уедут десятки тысяч файлов target-репозитория.
    """
    return Path(tempfile.gettempdir()) / DEFAULT_WORKTREE_ROOT_NAME


def resolve_worktree_root(
    worktree_root: Path | None,
    protected_paths: list[Path] | None = None,
) -> Path:
    """Проверить, что каталог worktree изолирован от защищённых путей.

    Защищённые пути — основной workspace и checkout base-репозитория.
    Worktree не должен лежать внутри них: иначе правки субагента попадут
    в основной workspace.
    """
    root = Path(worktree_root) if worktree_root else default_worktree_root()
    root = root.resolve()
    for path in protected_paths or []:
        if is_inside(Path(path).resolve(), root):
            raise CodingError(
                f"worktree root must be outside protected path: {Path(path).resolve()}"
            )
    return root


def create_worktree(base_repo: Path, base_sha: str, root: Path, name: str) -> Path:
    """Создать detached worktree от base SHA. Возвращает путь к нему."""
    base_repo = Path(base_repo).resolve()
    if not (base_repo / ".git").exists():
        raise CodingError(f"base repo is not a git checkout: {base_repo}")
    if not base_sha.strip():
        raise CodingError("base sha is required for a coding worktree")
    resolved = run_git(base_repo, "rev-parse", "--verify", f"{base_sha}^{{commit}}")
    commit = resolved.stdout.strip()
    if not commit:
        raise CodingError(f"base sha not found in repo: {base_sha}")
    root.mkdir(parents=True, exist_ok=True)
    worktree = root / name
    if worktree.exists():
        shutil.rmtree(worktree, ignore_errors=True)
    run_git(base_repo, "worktree", "add", "--detach", str(worktree), commit)
    return worktree


def remove_worktree(base_repo: Path, worktree: Path) -> None:
    """Снять worktree и подчистить запись в .git (best effort)."""
    base_repo = Path(base_repo)
    subprocess.run(
        ["git", "-C", str(base_repo), "worktree", "remove", "--force", str(worktree)],
        text=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(base_repo), "worktree", "prune"],
        text=True,
        capture_output=True,
    )
    shutil.rmtree(worktree, ignore_errors=True)


def collect_patch(worktree: Path, out_patch: Path) -> tuple[Path, list[str]]:
    """Собрать unified diff из worktree и записать его как patch artifact."""
    worktree = Path(worktree)
    run_git(worktree, "add", "-A")
    diff = run_git(worktree, "diff", "--cached", "--binary").stdout
    if not diff.strip():
        raise CodingError("empty patch")
    names = [
        line.strip()
        for line in run_git(worktree, "diff", "--cached", "--name-only").stdout.splitlines()
        if line.strip()
    ]
    out_patch = Path(out_patch)
    out_patch.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic_no_follow(out_patch, diff.encode("utf-8"))
    return out_patch, names


def _write_atomic_no_follow(path: Path, data: bytes) -> None:
    """Записать patch artifact атомарно, не разыменовывая симлинки.

    Artifact-каталог может быть доступен недоверенному контейнеру: symlink
    ``patch-subagent-<id>.patch`` -> файл хоста раньше перезаписывался бы
    через Path.write_text. Уникальный tmp O_CREAT|O_EXCL|O_NOFOLLOW через
    dir_fd родителя + os.replace (rename не следит финальный компонент).
    """
    dir_fd = os.open(
        path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    )
    tmp_name = f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:12]}"
    try:
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o644,
            dir_fd=dir_fd,
        )
        try:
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


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_snapshot(roots: list[Path]) -> dict[str, str]:
    """Снапшот содержимого деревьев: {ключ: sha256}.

    Ключ — путь относительно корня снапшота, чтобы сравнение не зависело
    от абсолютного расположения.
    """
    snapshot: dict[str, str] = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        label = root.name or str(root)
        for current, dirs, names in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in SNAPSHOT_SKIP_DIRS)
            for name in sorted(names):
                path = Path(current) / name
                if path.is_symlink() or not path.is_file():
                    continue
                rel = path.relative_to(root).as_posix()
                try:
                    snapshot[f"{label}/{rel}"] = _file_digest(path)
                except OSError:
                    continue
    return snapshot


def changed_paths(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Пути, которые появились, исчезли или изменились между снапшотами."""
    changed = []
    for key in sorted(set(before) | set(after)):
        if before.get(key) != after.get(key):
            changed.append(key)
    return changed
