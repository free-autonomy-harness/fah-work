#!/usr/bin/env python3
"""P5.2: градация сложности задачи 1–6 → минимально достаточная модель.

Уровень сложности ставится так (в порядке приоритета):
1. Ручной оверрайд — лейбл `complexity:N` (N в 1..6) на issue. Битый
   оверрайд (например `complexity:9`) — ошибка конфигурации, а не повод
   молча бежать с неверной моделью: resolve_complexity падает громко.
2. Авто-оценка — детерминированная эвристика по title+body: объём текста,
   число упомянутых файлов, «сложные» маркеры (refactor, integration,
   security, data-migration, concurrency, architecture) против «простых»
   (rename, typo, docs, small fix). Разбор (слова/файлы/маркеры) пишется
   в артефакт, чтобы калибровать пороги по живым данным A/B, а не по
   ощущениям.

Уровню N соответствует стартовая модель; fallback — только к БОЛЕЕ
способным (вверх по лестнице способностей), не к слабым: слабая модель на
сложной задаче лишь съест бюджет. Лестница схлопнута до ДВУХ моделей
(решение владельца 2026-12-22: все NVIDIA-модели харнеса → одна Nemotron):
уровни 1..6 отображаются на Nemotron (нижний уровень) и прямой SubQ
(верхний уровень) — на 1..5 старт с Nemotron и fallback только вверх в
SubQ, на 6 старт сразу с SubQ. Уровень 6 стартует с самой способной
модели, более способных нет — цепочка состоит из одного маршрута. Без
оценки/лейбла (в run_chain не передан --complexity) цепочка остаётся
прежней — обратная совместимость.
"""
from __future__ import annotations

import re
from typing import Any

MIN_LEVEL = 1
MAX_LEVEL = 6

# Лестница способностей в кодинге (P5.2, решение владельца 2026-12-09;
# пересобрана 2026-12-22: все NVIDIA-модели харнеса заменены одной Nemotron).
# Уровень сложности N = модель со способностями N. В лестнице осталась одна
# NVIDIA-модель — Nemotron на нижнем уровне; вершину (уровень 6) занимает
# прямой SubQ, см. SUBQ_CAPABILITY_LEVEL ниже. Уровни 1..6 по-прежнему язык
# лейблов `complexity:N`, но отображаются на две модели (см. graded_chain).
# Лестница не обязана совпадать с порядком model_chain.json (там порядок
# fallback'а baseline-цепочки).
MODEL_CAPABILITY_LEVELS: dict[str, int] = {
    "nvidia/nemotron-3.5-super-vl-120b-a12b": 1,
}

# Единственный не-NVIDIA маршрут, который поднимается в градированной цепочке:
# прямой SubQ (решение владельца 2026-12-18). Остальные чужие маршруты не
# трогаем. Имя совпадает с scripts/model_chain.json. SubQ занимает вершину
# лестницы: отдельная константа, потому что MODEL_CAPABILITY_LEVELS остаётся
# картой NVIDIA-маршрутов.
SUBQ_ROUTE_NAME = "subq-savant-1.4-direct"
SUBQ_CAPABILITY_LEVEL = MAX_LEVEL

# «Сложные» маркеры (P5.2): попадание любого из них повышает уровень.
# Паттерны — основы слов, чтобы ловить refactor/refactoring, integration/
# integrate, migration/migrate, concurrency/concurrent и т.п.
COMPLEX_MARKERS: dict[str, str] = {
    "refactor": r"refactor",
    "integration": r"integrat",
    "security": r"security",
    "data-migration": r"migrat",
    "concurrency": r"concurr",
    "architecture": r"architectur",
}

# «Простые» маркеры: попадание снижает уровень (по одному на маркер).
SIMPLE_MARKERS: dict[str, str] = {
    "rename": r"\brename",
    "typo": r"\btypo",
    "docs": r"\bdocs\b|\bdocumentation\b",
    "small fix": r"small fix|minor fix",
}

# Лейбл-оверрайд: `complexity:N`. Босый `complexity` (без значения) — не
# оверрайд; любой `complexity<разделитель><значение>` обязан быть валидным
# оверрайдом (число 1..6), иначе это громкая ошибка прогона.
LABEL_RE = re.compile(r"^complexity(?:\s*[:_-]\s*(\S+))?$", re.IGNORECASE)
# Путь/файл в тексте задачи: `src/app.ts`, `README.md`, `package.json`.
FILE_RE = re.compile(r"[\w./\-]+\.[A-Za-z][A-Za-z0-9]{0,7}\b")


def estimate_complexity(title: str, body: str) -> dict[str, Any]:
    """Детерминированная эвристика: title+body → уровень 1..6 и разбор.

    Уровень = 1 + очки, ограничено 1..6. Очки: объём текста (0..3),
    число упомянутых файлов (0..3), по +1 за каждый «сложный» маркер
    (не больше 3), по -1 за каждый «простой». Один и тот же вход всегда
    даёт один и тот же результат — пригодно для регрессий и A/B.
    """
    text = f"{title}\n{body}".strip()
    words = len(text.split())
    files = sorted({match.group(0).lower() for match in FILE_RE.finditer(text)})
    complex_hits = [
        name for name, pattern in COMPLEX_MARKERS.items()
        if re.search(pattern, text, re.IGNORECASE)
    ]
    simple_hits = [
        name for name, pattern in SIMPLE_MARKERS.items()
        if re.search(pattern, text, re.IGNORECASE)
    ]
    word_points = 3 if words >= 400 else 2 if words >= 150 else 1 if words >= 40 else 0
    file_points = 3 if len(files) >= 10 else 2 if len(files) >= 5 else 1 if len(files) >= 2 else 0
    points = (
        word_points
        + file_points
        + min(len(complex_hits), 3)
        - len(simple_hits)
    )
    level = max(MIN_LEVEL, min(MAX_LEVEL, 1 + points))
    return {
        "level": level,
        "source": "heuristic",
        "words": words,
        "files": files,
        "complex_markers": complex_hits,
        "simple_markers": simple_hits,
    }


def override_from_labels(labels: list[str]) -> tuple[int, str] | None:
    """Лейбл `complexity:N` (1..6) → (уровень, лейбл); нет лейбла → None.

    Значение вне 1..6 или нечисловое (`complexity:abc`) — ValueError: ручной
    оверрайд обязан быть применён или явно упасть, тихий откат к эвристике
    спрятал бы ошибку человека.
    """
    for label in labels or []:
        match = LABEL_RE.match(str(label).strip())
        if not match:
            continue
        raw = match.group(1)
        if raw is None:
            # Босый «complexity» без значения — не попытка оверрайда.
            continue
        try:
            level = int(raw)
        except ValueError:
            raise ValueError(
                f"complexity label must be `complexity:N` "
                f"with N in {MIN_LEVEL}..{MAX_LEVEL}: {label!r}"
            ) from None
        if not MIN_LEVEL <= level <= MAX_LEVEL:
            raise ValueError(
                f"complexity label out of range {MIN_LEVEL}..{MAX_LEVEL}: {label!r}"
            )
        return level, str(label).strip()
    return None


def resolve_complexity(title: str, body: str, labels: list[str]) -> dict[str, Any]:
    """Итоговый уровень: лейбл переопределяет эвристику, разбор сохраняется.

    В отчёте всегда лежит полная эвристика (words/files/markers) даже при
    ручном оверрайде — иначе A/B не покажет, расходится ли человек с
    эвристикой и надо ли доучивать пороги.
    """
    report = estimate_complexity(title, body)
    override = override_from_labels(labels)
    if override is not None:
        level, label = override
        report["level"] = level
        report["source"] = "label"
        report["label"] = label
    return report


def graded_chain(chain: list[dict[str, Any]], level: int) -> list[dict[str, Any]]:
    """Цепочка для уровня сложности: старт с минимально достаточной модели.

    Маршруты идут вверх по лестнице способностей от уровня задачи до самой
    способной модели: fallback достаётся только более сильным моделям, а не
    слабым. Порядок маршрутов внутри уровня сохраняется как в исходной
    цепочке (первый маршрут уровня выигрывает).

    Лестница схлопнута до двух моделей (решение владельца 2026-12-22):
    нижний уровень занимает Nemotron (``MODEL_CAPABILITY_LEVELS``), вершину —
    прямой SubQ (``SUBQ_ROUTE_NAME``, ``SUBQ_CAPABILITY_LEVEL`` = 6). Уровни
    1..6 отображаются на них так: 1..5 → [Nemotron, SubQ] (старт с нижнего,
    fallback только вверх), 6 → [SubQ] (вершина, более способных нет).
    Прочие не-NVIDIA маршруты не поднимаются и в градированную цепочку не
    попадают: лестница их не описывает. Неизвестная NVIDIA-модель и цепочка
    без единого градируемого маршрута — громкая ValueError, а не тихий выбор
    и не KeyError.
    """
    if not isinstance(level, int) or isinstance(level, bool) or not MIN_LEVEL <= level <= MAX_LEVEL:
        raise ValueError(f"complexity level must be {MIN_LEVEL}..{MAX_LEVEL}, got {level!r}")
    subq: dict[str, Any] | None = None
    by_level: dict[int, dict[str, Any]] = {}
    for route in chain:
        model = str(route.get("model") or "")
        if str(route.get("provider") or "") != "nvidia":
            # Только SubQ-маршрут несёт предпочтение владельца; остальные
            # не-NVIDIA маршруты не градируются и не поднимаются.
            if str(route.get("name") or "") == SUBQ_ROUTE_NAME and subq is None:
                subq = route
            continue
        capability = MODEL_CAPABILITY_LEVELS.get(model)
        if capability is None:
            raise ValueError(f"route {route.get('name')}: model has no capability level: {model}")
        by_level.setdefault(capability, route)
    if not by_level:
        if subq is not None:
            return [subq]
        raise ValueError("chain has no routes with a capability level")
    # Стартовая модель — ближайшая СНИЗУ к уровню задачи: при схлопнутой
    # лестнице уровни 2..5 не перескакивают через Nemotron к SubQ. Если в
    # цепочке нет модели не выше уровня, стартует слабейшая доступная.
    levels = sorted(by_level)
    start = max((cap for cap in levels if cap <= level), default=levels[0])
    graded = [by_level[cap] for cap in levels if cap >= start]
    # Fallback только вверх: SubQ (вершина) замыкает цепочку, а на уровне 6
    # остаётся единственным маршрутом.
    if subq is not None:
        if level >= SUBQ_CAPABILITY_LEVEL:
            return [subq]
        if subq not in graded:
            graded.append(subq)
    return graded
