"""Base-префикс allowlist для browser probe из live_url проекта.

test-user ежедневно диспатчится на каждый живой проект, а browser probe по
умолчанию ходит только по fain Pages. Проект может жить под другим base-путём
(console, docs, ...), поэтому workflow передаёт probe префикс его live_url:
origin + base-путь. Хвост страницы (``index.html``), query и fragment
отбрасываются, чтобы навигация внутри проекта оставалась разрешённой, а чужие
страницы -- нет.
"""
from __future__ import annotations

import sys
from urllib.parse import urlsplit, urlunsplit


def live_url_prefix(live_url: str) -> str:
    """https://host/base/page.html?q#f -> https://host/base/ (idempotent).

    Сегмент без точки (``/fah-console``) считается директорией проекта и
    получает завершающий ``/``: иначе префикс сузился бы до ``https://host/``
    и allowlist стал бы шире проекта. Сегмент с точкой (``index.html``) --
    страница, от неё берётся директория.
    """
    parts = urlsplit(live_url.strip())
    path = parts.path
    if not path.endswith("/"):
        head, _, last = path.rpartition("/")
        path = head + "/" if "." in last else path + "/"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: live_url_prefix.py <live-url>", file=sys.stderr)
        return 2
    try:
        prefix = live_url_prefix(args[0])
        netloc = urlsplit(prefix).netloc
    except ValueError:
        print(f"live URL is not a valid URL: {args[0]!r}", file=sys.stderr)
        return 2
    # Probe принимает только https-префиксы (normalize_prefix): падаем здесь
    # понятной ошибкой, а не внутри браузерной сессии.
    if not prefix.startswith("https://") or not netloc:
        print(f"live URL must be an https URL: {args[0]!r}", file=sys.stderr)
        return 2
    print(prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
