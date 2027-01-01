#!/usr/bin/env python3
"""Все chain-файлы ``scripts/model_chain*.json``: единый источник маршрутов.

Основная цепочка агента живёт в ``scripts/model_chain.json``, но отдельные
сценарии подключают свои файлы (например
``scripts/model_chain.freellmapi.json`` для ``llm: freellmapi`` через
``HERMES_CHAIN_FILE``). Потребители (plan в check-models, smoke_model,
publish_smoke) обязаны видеть ВСЕ маршруты: иначе маршрут из дополнительного
файла отвергается как unknown route (живой run 50862221779).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

try:  # imported as ``scripts.model_chains`` from the repo root
    from scripts.json_bounds import loads_bounded, read_regular_bytes
except ImportError:  # pragma: no cover - direct script dir import
    from json_bounds import loads_bounded, read_regular_bytes

CHAIN_DIR = Path(__file__).resolve().parent
CHAIN_FILE_MAX_CHARS = 1024 * 1024
CHAIN_GLOB = "model_chain*.json"
PRIMARY_CHAIN_NAME = "model_chain.json"


def chain_files(chain_dir: Path | None = None) -> list[Path]:
    """Chain-файлы по glob в детерминированном порядке: основной первым.

    ``glob`` не гарантирует порядок, поэтому список сортируется явно:
    ``model_chain.json`` всегда первый, остальные — по имени.

    Основной ``model_chain.json`` обязан существовать: молчаливый пустой
    список маршрутов раньше приводил к тому, что publish_smoke выставлял
    ``HERMES_DISABLED_ROUTES=none`` без единой проверки (на main отсутствие
    файла падало ``FileNotFoundError``). Дополнительных chain-файлов может
    не быть — это штатно.
    """
    directory = CHAIN_DIR if chain_dir is None else chain_dir
    files = sorted(directory.glob(CHAIN_GLOB))
    if not any(path.name == PRIMARY_CHAIN_NAME for path in files):
        raise FileNotFoundError(
            f"primary chain file {PRIMARY_CHAIN_NAME} not found in {directory}"
        )
    return sorted(files, key=lambda path: (path.name != PRIMARY_CHAIN_NAME, path.name))


def load_chain(path: Path) -> list[dict[str, Any]]:
    """Прочитать один chain-файл (битый JSON падает явно, без тихого skip).

    Границы JSON (глубина/числа/размер) — чтобы глубоко вложенный chain-файл
    давал ValueError, а не RecursionError мимо обработчиков вызывающих.
    """
    return loads_bounded(
        read_regular_bytes(path, CHAIN_FILE_MAX_CHARS).decode("utf-8"),
        max_chars=CHAIN_FILE_MAX_CHARS,
    )


def chains(
    chain_dir: Path | None = None,
) -> list[tuple[Path, list[dict[str, Any]]]]:
    """Пары (файл, цепочка) для всех chain-файлов в порядке chain_files()."""
    return [(path, load_chain(path)) for path in chain_files(chain_dir)]


def route_names(chain_dir: Path | None = None) -> list[str]:
    """Объединение маршрутов всех файлов без дублей, в порядке файлов."""
    names: list[str] = []
    for _, chain in chains(chain_dir):
        for route in chain:
            name = str(route["name"])
            if name not in names:
                names.append(name)
    return names


def resolve_chain_for_route(
    route_name: str,
    chain_dir: Path | None = None,
    warn: Callable[[str], None] | None = None,
) -> tuple[Path, list[dict[str, Any]]] | None:
    """Файл и цепочка, где объявлен маршрут; ``None``, если маршрута нет.

    Дубль одного имени в нескольких файлах разрешается детерминированно:
    ``chain_files()`` ставит основным ``model_chain.json`` первым, поэтому он
    и выигрывает. Неоднозначный выбор всегда сообщается через ``warn``
    (если callback передан), чтобы не было тихой подмены файла.
    """
    matches = [
        (path, chain)
        for path, chain in chains(chain_dir)
        if any(str(route["name"]) == route_name for route in chain)
    ]
    if not matches:
        return None
    if len(matches) > 1 and warn is not None:
        files = ", ".join(path.name for path, _ in matches)
        warn(
            f"route {route_name} объявлен в нескольких chain-файлах ({files}): "
            f"выбран {matches[0][0].name}"
        )
    return matches[0]
