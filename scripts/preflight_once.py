#!/usr/bin/env python3
"""Один preflight-вызов без retry.

Используется run_chain как изолированный процесс: внешний `timeout` даёт
жёсткий лимит 300 секунд, а не «таймаут на каждый сетевой блок». Токен
передаётся только через environment, payload — через stdin.

Endpoint:
- без HERMES_BASE_URL — как раньше: NVIDIA API (https://integrate.api.nvidia.com/v1),
  ключ NVIDIA_API_KEY;
- с HERMES_BASE_URL — `<HERMES_BASE_URL>/chat/completions` (OpenAI-compatible
  роутер, напр. локальный FreeLLMAPI), ключ FREELLMAPI_KEY или NVIDIA_API_KEY.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request

NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

# host.docker.internal — имя хоста ИЗ контейнера. Preflight же запускается на
# самом хосте runner'а, где на Linux это имя не резолвится; роутер слушает
# локально, поэтому host-side вызову нужен 127.0.0.1.
_HOST_GATEWAY_RE = re.compile(r"^(https?://)host\.docker\.internal(?=[:/]|$)", re.IGNORECASE)


def host_side_base_url(base: str) -> str:
    """host.docker.internal → 127.0.0.1 для вызова с хоста (preflight)."""
    return _HOST_GATEWAY_RE.sub(r"\g<1>127.0.0.1", base)


def resolve_endpoint() -> tuple[str, list[str]]:
    """Вернуть (url, [key env vars по приоритету]) для текущего окружения."""
    base = host_side_base_url(os.environ.get("HERMES_BASE_URL", "").strip().rstrip("/"))
    if not base:
        return NVIDIA_API_URL, ["NVIDIA_API_KEY"]
    if not base.startswith(("http://", "https://")) or len(base) < len("http://x"):
        raise RuntimeError(f"HERMES_BASE_URL: ожидается http(s)://host[:port][/v1], получено {base!r}")
    return f"{base}/chat/completions", ["FREELLMAPI_KEY", "NVIDIA_API_KEY"]


def main() -> int:
    try:
        try:
            api_url, key_envs = resolve_endpoint()
        except RuntimeError as exc:
            raise RuntimeError(str(exc)) from exc
        label = "OpenAI-compatible API" if os.environ.get("HERMES_BASE_URL", "").strip() else "NVIDIA API"
        payload = json.loads(sys.stdin.read())
        if not isinstance(payload, dict) or not payload.get("model"):
            raise ValueError("payload must be an object with model")
        token = ""
        for env_name in key_envs:
            token = os.environ.get(env_name, "").strip()
            if token:
                break
        if not token:
            raise RuntimeError(f"missing API key: expected one of {', '.join(key_envs)}")
        timeout = int(os.environ.get("NVIDIA_PREFLIGHT_HTTP_TIMEOUT", "290"))
        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(1_000_000)
        data = json.loads(raw)
        choice = ((data.get("choices") or [{}])[0].get("message") or {})
        content = choice.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("empty model output")
        print(json.dumps({"ok": True, "error": None}))
        return 0
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:1000]
        # Токен не печатаем: HTTP-тело NVIDIA не содержит его, но страховка
        # на уровне родителя всё равно делает redact.
        print(json.dumps({"ok": False, "error": f"{label} {exc.code}: {body}"}))
        return 1
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
