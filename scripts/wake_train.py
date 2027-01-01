#!/usr/bin/env python3
"""wake_train: разбудить merge-train в fah-manage-settings после ci PR.

Живой разрыв автономии (2027-01-01): merge-train в fah-manage-settings
реагирует на workflow_run только СВОЕГО репозитория, а schedule */15 GitHub
коалесцирует часами (наблюдались тики 21:29Z, 02:05Z). Поэтому новый PR или
push в fah-work ждал следующего тика, прежде чем train вообще замечал PR.

Здесь — узкий мост: после завершения `ci` на pull_request (same-repo, не
форк) workflow шлёт ``repository_dispatch`` типа ``producer-complete`` в
управляющий репозиторий. Payload — advisory координаты завершившегося
producer'а; решение apply/dry-run manage принимает сам по валидированному
payload'у (merge_train.py:producer_complete_payload), никаких решений о
merge этот скрипт не принимает.

Контракт (самодостаточный, только stdlib — копируется в другие fah-*):
  * ``build_payload`` — чистая валидация и сборка тела dispatch:
    repository ``owner/name``, pr — целое > 0, head_sha — 40 lowercase hex,
    workflow — необязательная строка до 200 символов, run_id — целое > 0;
    невалидные входы → ``WakeError`` (POST не выполняется);
  * ``post_dispatch`` — POST
    ``https://api.github.com/repos/<repo>/dispatches`` с App-токеном;
    fail-soft: HTTP/сеть/редирект возвращают словарь с ``ok=False`` и
    причиной, исключения наружу не поднимаются; токен не попадает ни в
    результат, ни в ошибки (redaction);
  * ``wake_train`` — связка build_payload + post_dispatch, всегда словарь;
  * CLI — входы только через argv (кроме токена: он читается из env-переменной,
    имя которой задаёт ``--token-env``; сам токен в argv не принимается и не
    печатается). Exit code 0 всегда после разбора аргументов: сбой dispatch
    не должен ронять ci (fail-soft).

Использование (в workflow все значения передаются через env, не
интерполяцией в run):
  python scripts/wake_train.py \\
      --repository "$REPOSITORY" --pr "$PR_NUMBER" --head-sha "$HEAD_SHA" \\
      --workflow ci --run-id "$RUN_ID" --repo "$MANAGE_REPO" \\
      --token-env GH_TOKEN
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

# --- документированные константы контракта --------------------------------
# GitHub REST API: POST /repos/{owner}/{repo}/dispatches (repository_dispatch).
API_BASE = "https://api.github.com"
DISPATCH_PATH = "/repos/{repo}/dispatches"
# event_type, который merge-train считает trusted producer-complete
# (fah-manage-settings/scripts/merge_train.py:PRODUCER_COMPLETE_ACTION).
EVENT_TYPE = "producer-complete"
# Имя workflow-producer'а по умолчанию (поле workflow в client_payload).
DEFAULT_WORKFLOW = "ci"
# Имя env-переменной с токеном по умолчанию (не значение токена!).
DEFAULT_TOKEN_ENV = "GITHUB_TOKEN"
DEFAULT_TIMEOUT_SECONDS = 30
# Верхняя граница имени workflow — как в merge_train.py:producer_complete_payload.
MAX_WORKFLOW_LEN = 200
# Границы чтения ответа/ошибки API (тело GitHub не читаем безлимитно).
MAX_RESPONSE_BYTES = 65_536
MAX_ERROR_BODY_CHARS = 300
MAX_ERROR_TEXT_CHARS = 500
# Потолок для pr/run_id: JSON-безопасное целое (2**53 - 1), чтобы огромные
# строки из события не превращались в гигантские int.
MAX_SAFE_INT = 2**53 - 1

# Формат owner/name — тот же, что принимает merge_train.py (REPO_RE).
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
# head_sha: ровно 40 lowercase hex (merge_train.py SHA_RE).
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
# Положительное целое без ведущих нулей/знака.
POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]*$")

# Высокоуверенные формы секретов для redaction (без импортов из репо:
# скрипт самодостаточен и копируется в другие репозитории).
_SECRET_VALUE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
)


class WakeError(ValueError):
    """Невалидные входы dispatch (fail-soft на границе wake_train/CLI)."""


def redact(text: Any, *, extra_secrets: tuple[str, ...] = ()) -> str:
    """Скрыть известные секреты и токен-подобные формы в тексте ошибки."""
    if not text:
        return ""
    result = str(text)
    secrets = sorted(
        {s for s in extra_secrets if isinstance(s, str) and len(s) >= 4},
        key=len,
        reverse=True,
    )
    for secret in secrets:
        result = result.replace(secret, "***")
    for rx in _SECRET_VALUE_RES:
        result = rx.sub("***", result)
    return result


def _valid_repo_slug(value: Any) -> bool:
    """Строгий owner/name: regex merge_train + запрет '.'/'..' в сегментах."""
    if not isinstance(value, str):
        return False
    if not REPO_RE.fullmatch(value):
        return False
    owner_part, name_part = value.split("/", 1)
    return all(
        part not in (".", "..") and ".." not in part
        for part in (owner_part, name_part)
    )


def _parse_positive_int(value: Any, field: str) -> int:
    """Принять int>0 или десятичную строку без знака/ведущих нулей."""
    if isinstance(value, bool) or value is None:
        raise WakeError(f"{field}: ожидается целое > 0")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        text = value.strip()
        if len(text) > len(str(MAX_SAFE_INT)) or not POSITIVE_INT_RE.fullmatch(text):
            raise WakeError(f"{field}: ожидается целое > 0")
        number = int(text)
    else:
        raise WakeError(f"{field}: ожидается целое > 0")
    if number <= 0 or number > MAX_SAFE_INT:
        raise WakeError(f"{field}: вне диапазона 1..{MAX_SAFE_INT}")
    return number


def _parse_sha(value: Any) -> str:
    if not isinstance(value, str) or not SHA_RE.fullmatch(value):
        raise WakeError("head_sha: ожидается 40 lowercase hex символов")
    return value


def _parse_workflow(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise WakeError("workflow: ожидается строка")
    workflow = value.strip()
    if len(workflow) > MAX_WORKFLOW_LEN:
        raise WakeError(f"workflow: длиннее {MAX_WORKFLOW_LEN} символов")
    return workflow


def build_payload(
    repository: Any,
    pr: Any,
    head_sha: Any,
    *,
    workflow: Any = DEFAULT_WORKFLOW,
    run_id: Any = None,
) -> dict[str, Any]:
    """Собрать тело repository_dispatch producer-complete (чистая функция).

    Валидирует repository (owner/name), pr (int > 0), head_sha (40 lowercase
    hex), опциональные workflow (строка до 200 символов; пустая опускается)
    и run_id (int > 0; пустой/None опускается). Любой невалидный вход →
    ``WakeError``; POST при этом не выполняется.
    """
    if not isinstance(repository, str):
        raise WakeError("repository: ожидается 'owner/name'")
    repo = repository.strip()
    if not _valid_repo_slug(repo):
        raise WakeError("repository: ожидается 'owner/name'")
    pr_number = _parse_positive_int(pr, "pr")
    sha = _parse_sha(head_sha)
    wf = _parse_workflow(workflow)

    client_payload: dict[str, Any] = {
        "repository": repo,
        "pr": pr_number,
        "head_sha": sha,
    }
    if wf:
        client_payload["workflow"] = wf
    if run_id is not None and not (isinstance(run_id, str) and not run_id.strip()):
        client_payload["run_id"] = _parse_positive_int(run_id, "run_id")
    return {"event_type": EVENT_TYPE, "client_payload": client_payload}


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


def _open(request: urllib.request.Request, timeout: int):
    """Opener для GitHub API; тесты могут патчить эту точку."""
    return _OPENER.open(request, timeout=timeout)


def post_dispatch(
    target_repo: Any,
    token: Any,
    payload: dict[str, Any],
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    open_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """POST /repos/{repo}/dispatches; fail-soft словарь, без исключений.

    Результат: ``ok`` (True только при 2xx), ``skipped`` (нет токена),
    ``status`` (HTTP-код или None), ``error`` (redacted причина), ``target_repo``.
    Токен в результат/ошибки не попадает: тело ошибки и сырые исключения
    проходят redact с явным секретом до среза.
    """
    repo = target_repo.strip() if isinstance(target_repo, str) else ""
    result: dict[str, Any] = {
        "ok": False,
        "skipped": False,
        "status": None,
        "error": "",
        "target_repo": repo,
    }
    if not _valid_repo_slug(repo):
        result["error"] = "repo: ожидается 'owner/name'"
        return result
    token_text = token.strip() if isinstance(token, str) else ""
    if not token_text:
        result["skipped"] = True
        result["error"] = "токен не задан — dispatch пропущен (fail-soft)"
        return result

    url = API_BASE + DISPATCH_PATH.format(repo=repo)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token_text}",
            "Content-Type": "application/json",
            "User-Agent": "free-autonomy-harness-wake-train",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    opener = open_fn or _open
    try:
        with opener(request, timeout) as resp:
            # 204 No Content; тело читаем ограниченно и не логируем.
            resp.read(MAX_RESPONSE_BYTES)
            status = getattr(resp, "status", None)
            if status is None:
                status = resp.getcode()
            result["status"] = status
            if isinstance(status, int) and 200 <= status < 300:
                result["ok"] = True
            else:
                result["error"] = f"unexpected HTTP status {status!r}"
        return result
    except urllib.error.HTTPError as exc:
        body_text = ""
        try:
            raw = exc.read(MAX_RESPONSE_BYTES) or b""
            body_text = raw.decode("utf-8", "replace")
        except Exception:
            body_text = ""
        snippet = redact(body_text, extra_secrets=(token_text,))[:MAX_ERROR_BODY_CHARS]
        result["status"] = exc.code
        result["error"] = f"HTTP {exc.code}: {snippet}".strip()
        return result
    except urllib.error.URLError as exc:
        reason = redact(exc.reason, extra_secrets=(token_text,))
        result["error"] = f"network error: {reason}"[:MAX_ERROR_TEXT_CHARS]
        return result
    except Exception as exc:  # noqa: BLE001
        detail = redact(str(exc), extra_secrets=(token_text,))
        result["error"] = f"{type(exc).__name__}: {detail}"[:MAX_ERROR_TEXT_CHARS]
        return result


def wake_train(
    repository: Any,
    pr: Any,
    head_sha: Any,
    *,
    manage_repo: Any,
    token: Any,
    workflow: Any = DEFAULT_WORKFLOW,
    run_id: Any = None,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    open_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Валидировать payload и разбудить manage-репозиторий (fail-soft).

    Возвращает словарь с ``ok``/``skipped``/``status``/``error``/
    ``target_repo``/``payload``. Невалидный payload или repo → ``ok=False``
    без POST; отсутствие токена → ``skipped=True`` без POST.
    """
    repo = manage_repo.strip() if isinstance(manage_repo, str) else ""
    summary: dict[str, Any] = {
        "ok": False,
        "skipped": False,
        "status": None,
        "error": "",
        "target_repo": repo,
        "payload": None,
    }
    try:
        payload = build_payload(
            repository, pr, head_sha, workflow=workflow, run_id=run_id
        )
    except WakeError as exc:
        summary["error"] = f"invalid payload: {exc}"
        return summary
    summary["payload"] = payload
    post = post_dispatch(
        repo, token, payload, timeout=timeout, open_fn=open_fn
    )
    summary.update(post)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Dispatch repository_dispatch producer-complete в manage-репозиторий "
            "(fail-soft; токен читается из env-переменной, не из argv)."
        )
    )
    parser.add_argument(
        "--repository",
        required=True,
        help="owner/name PR-репозитория (github.repository)",
    )
    parser.add_argument("--pr", required=True, help="номер PR (целое > 0)")
    parser.add_argument(
        "--head-sha", required=True, help="PR head SHA (40 lowercase hex)"
    )
    parser.add_argument(
        "--workflow",
        default=DEFAULT_WORKFLOW,
        help=f"имя workflow-producer'а (по умолчанию: {DEFAULT_WORKFLOW})",
    )
    parser.add_argument(
        "--run-id",
        default="",
        help="id прогона producer'а (необязательно, целое > 0)",
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="owner/name целевого manage-репозитория для dispatches",
    )
    parser.add_argument(
        "--token-env",
        default=DEFAULT_TOKEN_ENV,
        help=(
            "имя env-переменной с токеном "
            f"(по умолчанию: {DEFAULT_TOKEN_ENV}); сам токен в argv не принимается"
        ),
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    open_fn: Callable[..., Any] | None = None,
) -> int:
    """CLI: fail-soft, exit 0 после разбора аргументов (кроме ошибок argparse)."""
    args = build_parser().parse_args(argv)
    token_env = str(args.token_env or "").strip() or DEFAULT_TOKEN_ENV
    token = os.environ.get(token_env, "").strip()
    result = wake_train(
        args.repository,
        args.pr,
        args.head_sha,
        manage_repo=args.repo,
        token=token,
        workflow=args.workflow,
        run_id=args.run_id,
        open_fn=open_fn,
    )
    prefix = "[wake_train]"
    if result.get("ok"):
        payload = result.get("payload") or {}
        client = payload.get("client_payload") or {}
        head_sha = str(client.get("head_sha") or "")
        line = (
            f"{prefix} dispatched {EVENT_TYPE} to {result.get('target_repo')} "
            f"(HTTP {result.get('status')}): repository={client.get('repository')} "
            f"pr={client.get('pr')} head_sha={head_sha[:12]} "
            f"workflow={client.get('workflow', '')} run_id={client.get('run_id', '')}"
        )
        print(redact(line, extra_secrets=(token,)))
        return 0
    if result.get("skipped"):
        reason = str(result.get("error") or "токен не задан")
        line = f"{prefix} skipped: {reason}"
        if "fail-soft" not in reason:
            line += " (fail-soft)"
        print(redact(line, extra_secrets=(token,)))
        return 0
    line = (
        f"{prefix} dispatch failed (fail-soft): "
        f"{result.get('error') or 'unknown error'}"
    )
    print(redact(line, extra_secrets=(token,)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
