#!/usr/bin/env python3
"""T33: actor-гейт для ручных workflow_dispatch.

Автоматические прогоны ``work/agent`` / ``work/test-user`` запускает
``core/dispatch`` / ``core/daily`` токеном harness-бота; ручные запуски
доступны только оператору (``HARNESS_OPERATOR``). Все остальные акторы
отклоняются fail-closed ДО создания App-токенов.

Конфигурация приходит через env (не интерполяцией в run):
  ACTOR      - ``github.actor`` запустившего (для re-run GitHub подставляет
               именно того, кто перезапустил, поэтому гейт покрывает и re-run);
  OPERATOR   - ``vars.HARNESS_OPERATOR`` (логин человека);
  BOT_ACTOR  - ``vars.HARNESS_BOT_ACTOR`` (для форка) с дефолтом в workflow.

Пустые значения не разрешают ничего: не задан OPERATOR - ручные запуски
заблокированы; не задан BOT_ACTOR - бот не проходит по логину.
"""
from __future__ import annotations

import os
import sys


def normalize(login: str) -> str:
    """Логины GitHub регистронезависимы; [bot]-суффикс сохраняется как есть."""
    return str(login or "").strip().casefold()


def actor_allowed(actor: str, *, operator: str = "", bot_actor: str = "") -> bool:
    """True только для harness-бота или оператора; пустое - отказ."""
    actor_n = normalize(actor)
    if not actor_n:
        return False
    bot_n = normalize(bot_actor)
    if bot_n and actor_n == bot_n:
        return True
    operator_n = normalize(operator)
    if operator_n and actor_n == operator_n:
        return True
    return False


def main() -> int:
    actor = os.environ.get("ACTOR", "")
    operator = os.environ.get("OPERATOR", "")
    bot_actor = os.environ.get("BOT_ACTOR", "")
    if not actor_allowed(actor, operator=operator, bot_actor=bot_actor):
        print(
            f"::error::actor '{actor}' не вправе запускать этот workflow: "
            f"ожидается harness-бот '{bot_actor or '<не задан>'}' "
            "или HARNESS_OPERATOR",
            file=sys.stderr,
        )
        return 1
    print(f"actor gate: '{actor}' разрешён")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
