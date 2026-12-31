#!/usr/bin/env python3
"""Один bounded subagent call; запускается отдельным процессом.

Endpoint:
- без HERMES_BASE_URL — как раньше: NVIDIA API (https://integrate.api.nvidia.com/v1),
  ключ NVIDIA_API_KEY;
- с HERMES_BASE_URL — `<HERMES_BASE_URL>/chat/completions` (OpenAI-compatible
  роутер, напр. локальный FreeLLMAPI), ключ FREELLMAPI_KEY или NVIDIA_API_KEY;
- с HARNESS_SUBAGENT_KEY_ENV — ключ строго из указанной переменной (без
  fallback на FREELLMAPI_KEY / NVIDIA_API_KEY, fail-closed как в preflight_once).
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


def _effective_port(parts: urllib.parse.SplitResult) -> int | None:
    if parts.port is not None:
        return parts.port
    if parts.scheme == "https":
        return 443
    if parts.scheme == "http":
        return 80
    return None


def _same_origin(url_a: str, url_b: str) -> bool:
    try:
        a = urllib.parse.urlsplit(url_a)
        b = urllib.parse.urlsplit(url_b)
        return (a.scheme.lower(), (a.hostname or "").lower(), _effective_port(a)) == (
            b.scheme.lower(),
            (b.hostname or "").lower(),
            _effective_port(b),
        )
    except ValueError:
        # Битая authority/порт (напр. :99999) в Location — fail-closed.
        return False


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Не следовать cross-origin редиректам: Bearer не уходит на чужой хост."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _same_origin(req.full_url, newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler)


def _open(request: urllib.request.Request, timeout: int):
    return _OPENER.open(request, timeout=timeout)


def resolve_endpoint() -> tuple[str, list[str]]:
    """Вернуть (url, [key env vars по приоритету]) для текущего окружения."""
    base = os.environ.get("HERMES_BASE_URL", "").strip().rstrip("/")
    if not base:
        return NVIDIA_API_URL, ["NVIDIA_API_KEY"]
    if not base.startswith(("http://", "https://")) or len(base) < len("http://x"):
        raise RuntimeError(f"HERMES_BASE_URL: ожидается http(s)://host[:port][/v1], получено {base!r}")
    explicit = os.environ.get("HARNESS_SUBAGENT_KEY_ENV", "").strip()
    if explicit:
        # Маршрут сам указывает свою key_env: fail-closed, не подмешиваем чужие ключи.
        return f"{base}/chat/completions", [explicit]
    return f"{base}/chat/completions", ["FREELLMAPI_KEY", "NVIDIA_API_KEY"]


def _check_token(token: str) -> None:
    """Ключ уходит в HTTP-заголовок: непечатаемые или не-latin-1 символы
    заставляют urllib цитировать значение заголовка вместе с ключом."""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in token):
        raise RuntimeError("API key contains control characters")
    try:
        token.encode("latin-1")
    except UnicodeEncodeError:
        raise RuntimeError("API key contains characters not allowed in an HTTP header") from None


def _error_text(exc: Exception, token: str) -> str:
    """Текст ошибки без ключа: сообщения urllib могут цитировать заголовок."""
    text = f"{type(exc).__name__}: {exc}"
    return text.replace(token, "***") if token else text


def main() -> int:
    label = "NVIDIA API"
    token = ""
    try:
        payload = json.loads(sys.stdin.read())
        api_url, key_envs = resolve_endpoint()
        if os.environ.get("HERMES_BASE_URL", "").strip():
            label = "OpenAI-compatible API"
        for env_name in key_envs:
            token = os.environ.get(env_name, "").strip()
            if token:
                break
        if not token:
            raise RuntimeError(f"missing API key: expected one of {', '.join(key_envs)}")
        _check_token(token)
        timeout = int(os.environ.get("NVIDIA_SUBAGENT_HTTP_TIMEOUT", "110"))
        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode(),
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        with _open(req, timeout=timeout) as resp:
            data = json.loads(resp.read(2_000_000))
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("empty model output")
        # usage нужен cost-отчёту: без него вызовы сабагентов вообще не
        # попадали в стоимость прогона (живой дефект fain#25).
        result: dict[str, object] = {"ok": True, "content": content}
        usage = data.get("usage")
        if isinstance(usage, dict):
            result["usage"] = usage
        if isinstance(payload.get("model"), str):
            result["model"] = payload["model"]
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:1000]
        if token:
            body = body.replace(token, "***")
        print(json.dumps({"ok": False, "error": f"{label} {exc.code}: {body}"}))
        return 1
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": _error_text(exc, token)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
