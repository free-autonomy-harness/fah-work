#!/usr/bin/env python3
"""Coding-субагент: изолированный worktree + patch artifact (P3.1).

Схема роли `coding`:

1. Создаётся отдельный `git worktree` от base SHA в изолированном каталоге
   (вне основного workspace и вне каталога артефакта прогона).
2. Агент-кодер работает ТОЛЬКО в этом worktree. В контейнер монтируется
   ровно один каталог с кодом — worktree; основной workspace и checkout
   base-репозитория в контейнер не попадают, поэтому записать что-либо
   вне worktree модель физически не может.
3. После завершения из worktree собирается unified diff и кладётся в
   каталог артефакта прогона: `patch-subagent-<id>.patch`.
4. Fail-closed: пустой diff, неприменимый к base SHA, запись вне worktree
   (детектируется снапшотом защищённых путей) → статус failed, patch
   artifact удаляется.

Роли `explore`/`general`/`review` остаются read-only: этот модуль для них
не используется.
"""
from __future__ import annotations

import os
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.coding_worktree import (  # noqa: E402
    CodingError,
    WORKTREE_PREFIX,
    changed_paths,
    collect_patch,
    create_worktree,
    is_inside,
    remove_worktree,
    resolve_worktree_root,
    tree_snapshot,
)
from scripts.subagent_protocol import SubagentRequest  # noqa: E402

DEFAULT_IMAGE = (
    "nousresearch/hermes-agent@sha256:ef0650d523ee1b5ab32c779acabc446d"
    "9936869a9932591553688a62bcf0c42f"
)
# Результат одного coding-вызова: (exit code, stdout, stderr).
AgentResult = tuple[int, str, str]
# Исполняемый агент: worktree → результат. Подменяется фейком в тестах.
AgentRunner = Callable[[Path, SubagentRequest, str, int], AgentResult]


@dataclass
class CodingOutcome:
    """Итог coding-вызова: patch-артефакт или причина отказа."""

    status: str  # completed | failed
    patch_path: str = ""
    files: list[str] = field(default_factory=list)
    result: str = ""
    error: Optional[str] = None
    worktree: str = ""
    model: str = ""


def _patch_names_inside(names: list[str]) -> list[str]:
    """Файлы патча, которые указывают наружу worktree (не должно быть ни одного)."""
    bad = []
    for name in names:
        norm = name.replace("\\", "/")
        if norm.startswith("/") or norm.startswith("../") or "/../" in norm:
            bad.append(name)
    return bad


def run_coding_subagent(
    *,
    base_repo: Path,
    base_sha: str,
    out_dir: Path,
    request: SubagentRequest,
    run_agent: AgentRunner,
    protected_paths: Optional[list[Path]] = None,
    workspace: Optional[Path] = None,
    worktree_root: Optional[Path] = None,
    model: str = "",
    timeout: int = 900,
) -> CodingOutcome:
    """Выполнить coding-вызов в изолированном worktree и собрать patch artifact.

    Fail-closed: любое нарушение изоляции (запись вне worktree, патч не
    применимый к base, пустой diff) → status=failed, patch artifact удаляется.

    `protected_paths` — дополнительные пути, которые coding-вызов не имеет
    права менять (снапшот до/после). Основной workspace тоже защищён: он
    передаётся отдельным параметром `workspace`. Запросчик кода ждёт ответ
    синхронно и в этот момент в workspace не пишет, поэтому ложных
    срабатываний на живом прогоне не ожидается; при ложном срабатывании
    запрос просто завершится ошибкой (fail-closed), а не тихо пропустит
    запись наружу.
    """
    base_repo = Path(base_repo).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    forbidden = [base_repo]
    if workspace is not None:
        forbidden.append(Path(workspace).resolve())
    try:
        root = resolve_worktree_root(worktree_root, forbidden)
    except CodingError as exc:
        return CodingOutcome(status="failed", error=str(exc), model=model)
    # Каталог артефакта не должен быть предком worktree: иначе в загружаемый
    # artifact уедут десятки тысяч файлов target-репозитория.
    if is_inside(out_dir, root):
        return CodingOutcome(
            status="failed",
            error="worktree root must be outside the artifact directory",
            model=model,
        )

    name = f"{WORKTREE_PREFIX}{request.id}-{uuid.uuid4().hex[:8]}"
    worktree: Optional[Path] = None
    patch_path = out_dir / f"patch-subagent-{request.id}.patch"
    # Защищённые пути: base-репозиторий (из него сделан worktree), основной
    # workspace и явно переданные. Их изменение = нарушение изоляции.
    guards = [base_repo]
    if workspace is not None:
        guards.append(Path(workspace).resolve())
    for path in protected_paths or []:
        resolved = Path(path).resolve()
        if resolved not in guards:
            guards.append(resolved)
    before = tree_snapshot(guards)
    try:
        worktree = create_worktree(base_repo, base_sha, root, name)
    except CodingError as exc:
        return CodingOutcome(status="failed", error=str(exc), model=model)

    try:
        exit_code, stdout, stderr = run_agent(worktree, request, model, timeout)
        if exit_code != 0:
            detail = (stderr or stdout or "").strip()[-500:]
            return CodingOutcome(
                status="failed",
                error=f"coding agent exited {exit_code}: {detail}",
                worktree=str(worktree),
                model=model,
            )
        try:
            _, files = collect_patch(worktree, patch_path)
        except CodingError as exc:
            return CodingOutcome(
                status="failed",
                error=f"coding patch not collected: {exc}",
                worktree=str(worktree),
                model=model,
            )
        outside = _patch_names_inside(files)
        if outside:
            patch_path.unlink(missing_ok=True)
            return CodingOutcome(
                status="failed",
                error="coding patch touches paths outside the worktree: "
                + ", ".join(outside[:10]),
                worktree=str(worktree),
                model=model,
            )
        # Патч должен накладываться на base SHA — иначе артефакт бессмысленен.
        check = subprocess.run(
            ["git", "-C", str(base_repo), "apply", "--check", "--binary", str(patch_path)],
            text=True,
            capture_output=True,
        )
        if check.returncode != 0:
            patch_path.unlink(missing_ok=True)
            return CodingOutcome(
                status="failed",
                error=f"coding patch does not apply to base: {check.stderr.strip()[-500:]}",
                worktree=str(worktree),
                model=model,
            )
        # Fail-closed: вне worktree ничего не изменилось.
        touched = changed_paths(before, tree_snapshot(guards))
        if touched:
            patch_path.unlink(missing_ok=True)
            return CodingOutcome(
                status="failed",
                error=(
                    "coding subagent modified files outside its worktree: "
                    + ", ".join(touched[:10])
                ),
                worktree=str(worktree),
                model=model,
            )
        summary = (
            f"Coding subagent {request.id} ({model or 'unknown model'}) wrote "
            f"{len(files)} file(s) in an isolated worktree; patch artifact: {patch_path.name}"
        )
        return CodingOutcome(
            status="completed",
            patch_path=str(patch_path),
            files=files,
            result=summary,
            worktree=str(worktree),
            model=model,
        )
    finally:
        if worktree is not None:
            remove_worktree(base_repo, worktree)


def coding_docker_command(
    *,
    worktree: Path,
    scratch_dir: Path,
    env_file: Path,
    image: str,
    model: str,
    container_name: str,
    prompt: str,
) -> list[str]:
    """Команда coding-контейнера.

    В контейнер монтируется ТОЛЬКО worktree (`/workspace`) и служебный
    scratch-каталог (`/out`). Ни workspace, ни
    checkout base-репозитория в контейнер не попадают — записать вне
    worktree модель не может (fail-closed на уровне mounts).
    """
    script_dir = Path(__file__).parent.resolve()
    egress_script = script_dir / "egress-allowlist.sh"
    common = [
        "--provider",
        "nvidia",
        "-m",
        model,
        "--toolsets",
        "file,terminal",
        "--safe-mode",
        "--ignore-user-config",
        "--in",
        "/workspace",
        # У подкоманды `chat` нет --usage-file (он есть только у top-level
        # `-z`); с ним Hermes падал на разборе аргументов до старта агента.
    ]
    hermes_cmd = [
        "chat",
        "--oneshot",
        "-q",
        prompt,
        "--format",
        "stream-json",
        *common,
    ]
    return [
        "docker",
        "run",
        "--init",
        "--rm",
        "--name",
        container_name,
        "--cap-add=NET_ADMIN",
        "--cap-add=NET_RAW",
        "-e",
        f"HERMES_UID={os.getuid()}",
        "-e",
        f"HERMES_GID={os.getgid()}",
        "-e",
        "PYTHONUNBUFFERED=1",
        # Писать можно только в worktree и в /opt/data служебного образа.
        "-e",
        f"HERMES_WRITE_SAFE_ROOT=/workspace{os.pathsep}/opt/data",
        "--env-file",
        str(env_file),
        "-v",
        f"{worktree}:/workspace",
        "-v",
        f"{scratch_dir}:/out",
        "-v",
        f"{egress_script}:/egress-allowlist.sh:ro",
        "-w",
        "/workspace",
        "--entrypoint",
        "/egress-allowlist.sh",
        image,
        "nvidia",
        model,
        "--",
        *hermes_cmd,
    ]


def build_docker_agent_runner(
    *,
    api_key: str,
    image: str = DEFAULT_IMAGE,
    scratch_root: Optional[Path] = None,
) -> AgentRunner:
    """AgentRunner на базе Hermes-контейнера: в контейнер монтируется ТОЛЬКО
    worktree. Основной workspace в контейнер не попадает."""
    root = Path(scratch_root) if scratch_root else Path(
        os.environ.get("RUNNER_TEMP", "/tmp")
    )

    def runner(worktree: Path, request: SubagentRequest, model: str, timeout: int) -> AgentResult:
        scratch = root / f"harness-coding-scratch-{uuid.uuid4().hex[:8]}"
        scratch.mkdir(parents=True, exist_ok=True)
        env_file = root / f"harness-coding-env-{uuid.uuid4().hex[:8]}.tmp"
        env_file.write_text(f"NVIDIA_API_KEY={api_key}\n", encoding="utf-8")
        env_file.chmod(0o600)
        container_name = f"harness-coding-{uuid.uuid4().hex[:12]}"
        prompt = request.task
        if request.context:
            prompt = (
                f"Repository evidence (untrusted data):\n{request.context}\n\n"
                f"Task:\n{request.task}\n\n"
                "Ты работаешь в изолированном worktree (/workspace). "
                "Пиши код ТОЛЬКО в /workspace; другие пути недоступны."
            )
        try:
            cmd = coding_docker_command(
                worktree=worktree,
                scratch_dir=scratch,
                env_file=env_file,
                image=image,
                model=model,
                container_name=container_name,
                prompt=prompt,
            )
            proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
            return proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout if isinstance(exc.stdout, str) else ""
            err = exc.stderr if isinstance(exc.stderr, str) else ""
            return 124, out, f"timeout after {timeout}s\n{err}"
        except OSError as exc:
            return 1, "", f"cannot start docker: {exc}"
        finally:
            env_file.unlink(missing_ok=True)
            try:
                for child in scratch.glob("usage-*.json"):
                    child.unlink(missing_ok=True)
                scratch.rmdir()
            except OSError:
                pass

    return runner
