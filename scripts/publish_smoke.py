#!/usr/bin/env python3
"""Собрать результаты smoke и отчитаться о статусе маршрутов.

Используется после matrix-задачи check-models. Результаты smoke-тестов
публикуются как артефакты для отладки. Маршруты НЕ отключаются автоматически
(preflight-проверка быстрая, полный таймаут в work/agent больше).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

VAR_NAME = "HERMES_DISABLED_ROUTES"
API = "https://api.github.com"
# Капы чтения: ответ GitHub API и файл результата smoke (artifact).
RESPONSE_READ_LIMIT = 262_144
RESULT_FILE_LIMIT = 262_144


def _read_limited(stream, limit: int, what: str) -> bytes:
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{what} exceeds {limit} bytes")
    return data

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ожидаем результат smoke по каждому маршруту ВСЕХ chain-файлов: plan
# диспатчит объединение, и пропавший результат дополнительной цепочки
# (freellmapi и т.п.) не должен остаться незамеченным.
from scripts.json_bounds import loads_bounded  # noqa: E402
from scripts.model_chains import route_names  # noqa: E402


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
    """Не следовать cross-origin редиректам: App-токен не уходит на чужой хост."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _same_origin(req.full_url, newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler)


def _open(req: urllib.request.Request, timeout: int):
    """Opener для GitHub API; тесты могут патчить эту точку."""
    return _OPENER.open(req, timeout=timeout)


def api(method: str, path: str, token: str, data: dict[str, Any] | None = None) -> Any:
    body = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": "free-autonomy-harness",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if body:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(API + path, data=body, headers=headers, method=method)
    try:
        with _open(req, timeout=30) as resp:
            payload = _read_limited(resp, RESPONSE_READ_LIMIT, "GitHub API response")
            return (
                loads_bounded(payload.decode("utf-8"), max_chars=RESPONSE_READ_LIMIT)
                if payload
                else None
            )
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"GitHub API {exc.code} for {path}: {exc.read(4096).decode('utf-8', 'replace')[:400]}") from exc


def set_variable(repo: str, token: str, value: str) -> None:
    path = f"/repos/{repo}/actions/variables/{urllib.parse.quote(VAR_NAME, safe='')}"
    try:
        api("PATCH", path, token, {"name": VAR_NAME, "value": value})
    except RuntimeError as exc:
        if "404" not in str(exc):
            raise
        api("POST", f"/repos/{repo}/actions/variables", token, {"name": VAR_NAME, "value": value})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args(argv)

    token = os.environ.get("GH_TOKEN", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not token or not repo:
        print("error: GH_TOKEN and GITHUB_REPOSITORY are required", file=sys.stderr)
        return 1

    results_dir = Path(args.results_dir)
    try:
        expected = route_names()
    except (OSError, ValueError) as exc:
        # Нет основного chain-файла или он битый: явная ошибка, а не пустой
        # набор, после которого цикл ниже молча выставил бы none.
        print(f"error: cannot load model chain files: {exc}", file=sys.stderr)
        return 1
    if not expected:
        print(
            "error: model chain files contain no routes: refusing to publish",
            file=sys.stderr,
        )
        return 1
    all_ok = True
    for route in expected:
        path = results_dir / f"result-{route}.json"
        if not path.exists():
            print(f"[gate] missing: {route}: smoke result missing")
            all_ok = False
            continue
        try:
            raw = path.read_bytes()
            if len(raw) > RESULT_FILE_LIMIT:
                raise ValueError(f"result file exceeds {RESULT_FILE_LIMIT} bytes")
            data = loads_bounded(
                raw.decode("utf-8"), max_chars=RESULT_FILE_LIMIT
            )
        except (OSError, ValueError, UnicodeDecodeError, RecursionError) as exc:
            print(f"[gate] failed: {route}: unreadable result ({exc})")
            all_ok = False
            continue
        if not isinstance(data, dict):
            print(f"[gate] failed: {route}: result must be a JSON object")
            all_ok = False
            continue
        exit_code = data.get("exit")
        # Строго: bool не int (False == 0), "0"/0.0 — не код выхода.
        if not (isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code == 0):
            print(f"[gate] failed: {route}: {str(data.get('error'))[:200]}")
            all_ok = False
        else:
            print(f"[gate] ok: {route}")

    if not all_ok:
        # Fail-closed: при неполном/упавшем smoke переменную не трогаем.
        # Раньше gate писал HERMES_DISABLED_ROUTES=none даже после падения
        # smoke и стирал накопленный список отключённых маршрутов.
        print(f"[gate] smoke not fully green: {VAR_NAME} left unchanged")
        return 1

    # Intentionally do NOT disable routes based on preflight smoke tests.
    # The actual work/agent run has longer per-route timeouts and will try all routes.
    # run_chain.py has a safeguard to ignore disabled list if it would block all routes.
    set_variable(repo, token, "none")
    print(f"[gate] {VAR_NAME}=none (routes not disabled by preflight gate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
