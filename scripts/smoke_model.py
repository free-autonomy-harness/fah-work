#!/usr/bin/env python3
"""Smoke маршрута: --preflight через NVIDIA API, полный/--deep — через Hermes image."""
from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# smoke_model запускается как `python3 scripts/smoke_model.py`, поэтому
# импортировать run_chain нужно как модуль пакета scripts (run_chain внутри
# сам импортирует scripts.redact).
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.json_bounds import loads_bounded, read_regular_bytes  # noqa: E402
from scripts.model_chains import CHAIN_FILE_MAX_CHARS, resolve_chain_for_route  # noqa: E402
from scripts.run_chain import (  # noqa: E402
    DEFAULT_IMAGE,
    preflight_route,
    run_route,
    validate_chain,
)

DEEP_SMOKE_FILE = "harness-smoke.txt"
DEEP_SMOKE_MARKER = "harness-smoke-ok"
DEEP_SMOKE_MAX_BYTES = 65_536
LOG_READ_LIMIT = 262_144
DEEP_SMOKE_PROMPT = (
    "Deep smoke of Hermes file tools. In the current workspace (/workspace): "
    "1) read the existing file README.md; "
    f"2) write a new file {DEEP_SMOKE_FILE} in the workspace root whose entire "
    f"content is exactly one line: {DEEP_SMOKE_MARKER}; "
    f"3) read {DEEP_SMOKE_FILE} back and verify its content; "
    "4) reply with exactly: SMOKE-OK"
)


def _read_workspace_file(path: Path, limit: int) -> bytes:
    """Прочитать регулярный файл workspace без симлинков и с лимитом размера.

    Workspace пишет недоверенная модель: симлинк на файл хоста не должен
    читаться и попадать в detail/artifact, а гигантский файл — в память.
    """
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"{path.name} is not a regular file")
        if st.st_size > limit:
            raise OSError(errno.EFBIG, f"{path.name} exceeds {limit} bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise OSError(errno.EFBIG, f"{path.name} exceeds {limit} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def deep_smoke_check(workspace: Path) -> dict[str, Any]:
    """Независимо проверить small edit, а не верить только тексту модели."""
    marker_path = workspace / DEEP_SMOKE_FILE
    try:
        raw = _read_workspace_file(marker_path, DEEP_SMOKE_MAX_BYTES)
        content = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {
            "ok": False,
            "file": DEEP_SMOKE_FILE,
            "detail": f"cannot read {DEEP_SMOKE_FILE}: {exc}",
        }
    ok = content.strip() == DEEP_SMOKE_MARKER
    return {
        "ok": ok,
        "file": DEEP_SMOKE_FILE,
        "detail": "marker verified" if ok else f"unexpected content: {content[:120]!r}",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", required=True)
    parser.add_argument(
        "--chain",
        default=None,
        help=(
            "chain-файл; по умолчанию выбирается по --route среди "
            "scripts/model_chain*.json (основной model_chain.json первым)"
        ),
    )
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--image", default=os.environ.get("HERMES_IMAGE", DEFAULT_IMAGE))
    parser.add_argument("--json-out", default=None, help="write machine-readable result here")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="быстрая API-проверка 2+2 (до --timeout сек), без Hermes и workspace",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="ручной Hermes file/tool smoke: read, small edit и независимый verify",
    )
    args = parser.parse_args(argv)
    if args.preflight and args.deep:
        parser.error("--preflight and --deep are mutually exclusive")

    if args.chain:
        chain_path = Path(args.chain)
        try:
            chain = loads_bounded(
                read_regular_bytes(chain_path, CHAIN_FILE_MAX_CHARS).decode("utf-8"),
                max_chars=CHAIN_FILE_MAX_CHARS,
            )
        except (OSError, ValueError, RecursionError) as exc:
            print(f"error: cannot load chain file: {exc}", file=sys.stderr)
            return 1
    else:
        # Маршрут может жить не в основном model_chain.json (freellmapi и
        # другие дополнительные цепочки): ищем его по всем chain-файлам,
        # а не дефолтим молча на основной.
        resolved = resolve_chain_for_route(
            args.route,
            warn=lambda message: print(f"warning: {message}", file=sys.stderr),
        )
        if resolved is None:
            print(f"error: unknown route {args.route}", file=sys.stderr)
            return 1
        chain_path, chain = resolved
        print(f"[smoke] route {args.route}: chain {chain_path.name}", file=sys.stderr)
    if not isinstance(chain, list) or not all(isinstance(r, dict) for r in chain):
        print("error: chain file must be a JSON list of route objects", file=sys.stderr)
        return 1
    validate_chain(chain)
    route = next((r for r in chain if r["name"] == args.route), None)
    if route is None:
        print(f"error: unknown route {args.route}", file=sys.stderr)
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="harness-smoke-"))
    base = tmp / "base"
    workspace = tmp / "workspace"
    out = tmp / "out"
    base.mkdir()
    out.mkdir()
    try:
        subprocess.run(["git", "init", "-q", str(base)], check=True)
        (base / "README.md").write_text("smoke\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(base), "add", "-A"], check=True)
        subprocess.run(
            ["git", "-C", str(base), "-c", "user.name=harness", "-c", "user.email=harness@local", "commit", "-qm", "init"],
            check=True,
        )
        text = ""
        if args.preflight:
            # Это проверяет живой endpoint и точный model ID за один вызов.
            # Полный Hermes smoke — тот же сценарий без --preflight.
            result = preflight_route(route, timeout=args.timeout)
        else:
            # Быстрый preflight/check-models выше не меняется. Полный smoke без
            # флагов остаётся текстовым; --deep дополнительно требует реальный
            # read/small edit и проверяет marker на host-side, а не по ответу LLM.
            result = run_route(
                dict(route),
                prompt=DEEP_SMOKE_PROMPT if args.deep else "Reply with exactly: OK",
                base=base,
                workspace=workspace,
                out_dir=out,
                timeout=args.timeout,
                image=args.image,
            )
            log_file = out / f"route-{route['name']}.log"
            if log_file.is_symlink():
                text = ""
            elif log_file.exists():
                try:
                    text = _read_workspace_file(log_file, LOG_READ_LIMIT).decode(
                        "utf-8", "replace"
                    ).strip()
                except OSError:
                    text = ""
            else:
                text = ""
            if result.get("exit") == 0 and not text:
                result["exit"] = 1
                result["error"] = "empty model output"
            if args.deep:
                check = deep_smoke_check(workspace)
                result["deep_smoke"] = check
                if result.get("exit") == 0 and not check["ok"]:
                    result["exit"] = 1
                    result["error"] = f"deep smoke failed: {check['detail']}"
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if text:
            print(text[-4000:])
        return 0 if result.get("exit") == 0 else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
