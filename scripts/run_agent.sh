#!/usr/bin/env bash
# Wrapper: запускает model chain + subagent monitor.
# Аргументы: BASE WORKSPACE OUT PROMPT TARGET ISSUE BASE_SHA [VERIFY_JSON]
set -euo pipefail

BASE="${1:?base checkout}"
WORKSPACE="${2:?workspace}"
OUT="${3:?out dir}"
PROMPT="${4:?prompt file}"
TARGET="${5:?target alias}"
ISSUE="${6:?issue number}"
BASE_SHA="${7:?base sha}"
VERIFY_JSON="${8:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# P5.2: градация сложности 1–6 → минимально достаточная модель. По умолчанию
# выключена (обычный chain без изменений). HARNESS_COMPLEXITY_GRADING=1
# включает выбор стартовой модели по уровню из out/complexity.json (лейбл
# `complexity:N` или авто-оценка fetch_issue); файла нет — цепочка прежняя.
COMPLEXITY_ARGS=()
if [[ "${HARNESS_COMPLEXITY_GRADING:-0}" == "1" && -f "${OUT}/complexity.json" ]]; then
    COMPLEXITY_LEVEL="$(python3 -c "import json,sys
try:
    print(json.load(open(sys.argv[1], encoding='utf-8')).get('level', ''))
except (OSError, ValueError):
    print('')" "$OUT/complexity.json" 2>/dev/null || true)"
    if [[ -n "${COMPLEXITY_LEVEL}" ]]; then
        COMPLEXITY_ARGS+=(--complexity "${COMPLEXITY_LEVEL}")
        echo "[run_agent] complexity grading on: level ${COMPLEXITY_LEVEL}"
    fi
fi

# Monitor стартует до run_chain и иначе может выйти на свежем runner, где
# workspace ещё не создан. run_chain позже безопасно пересоздаст этот путь.
mkdir -p "${WORKSPACE}" "${OUT}"

# Start subagent monitor in background (if NVIDIA_API_KEY available)
# FreeLLMAPI / custom OpenAI-compatible endpoint: подменяемая цепочка маршрутов
# (роль ярлыка provider'а и т.п. задаётся в файле, см. model_chain.freellmapi.json).
HERMES_CHAIN_FILE="${HERMES_CHAIN_FILE:-${SCRIPT_DIR}/model_chain.json}"

MONITOR_PID=""
if [[ -n "${HERMES_BASE_URL:-}" ]]; then
    # Монитор субагентов ходит в NVIDIA напрямую и с локальным роутером
    # не совместим — выключаем, чтобы не спамить 401 в лог.
    echo "[run_agent] HERMES_BASE_URL задан — subagent monitor отключён"
elif [[ -n "${NVIDIA_API_KEY:-}" ]]; then
    echo "[run_agent] Starting subagent monitor..."
    MONITOR_CHAIN_ARGS=(--chain "${HERMES_CHAIN_FILE}")
    if [[ -n "${HERMES_SUBAGENT_MODEL:-}" ]]; then
        MONITOR_CHAIN_ARGS+=(--model "${HERMES_SUBAGENT_MODEL}")
    fi
    python3 "${SCRIPT_DIR}/subagent_monitor.py" \
        --workspace "${WORKSPACE}" \
        --api-key "${NVIDIA_API_KEY}" \
        "${MONITOR_CHAIN_ARGS[@]}" \
        --poll-interval 0.5 \
        --max-parallel "${HARNESS_SUBAGENT_MAX_PARALLEL:-4}" \
        --stats-file "${OUT}/subagents.json" \
        --usage-dir "${OUT}" \
        --base-repo "${BASE}" \
        --base-sha "${BASE_SHA}" \
        --artifact-dir "${OUT}" &
    MONITOR_PID=$!
    echo "[run_agent] Subagent monitor started (PID: ${MONITOR_PID})"
else
    echo "[run_agent] NVIDIA_API_KEY not set, subagent monitor disabled"
fi

# Cleanup function. ВАЖНО: все fallible-команды — с `|| true`. Скрипт идёт
# под `set -e`, а cleanup висит на EXIT trap: падающий `wait` после SIGTERM
# монитора (код 143) при set -e завершал trap с этим кодом и превращал
# успешный run_chain (exit 0, поздний маршрут цепочки) в failure шага —
# run помечался failed при meta.json status=success.
cleanup() {
    if [[ -n "${MONITOR_PID}" ]]; then
        # Check if process exists before attempting to kill
        if kill -0 "${MONITOR_PID}" 2>/dev/null; then
            echo "[run_agent] Stopping subagent monitor (PID: ${MONITOR_PID})"
            kill -TERM "${MONITOR_PID}" 2>/dev/null || true
            sleep 1 || true
            if kill -0 "${MONITOR_PID}" 2>/dev/null; then
                echo "[run_agent] Monitor still alive, sending SIGKILL"
                kill -KILL "${MONITOR_PID}" 2>/dev/null || true
            fi
            wait "${MONITOR_PID}" 2>/dev/null || true
        fi
    fi
}
trap cleanup EXIT INT TERM

# Run the model chain
python3 "${SCRIPT_DIR}/run_chain.py" \
  --chain "${HERMES_CHAIN_FILE}" \
  --prompt "${PROMPT}" \
  --base "${BASE}" \
  --workspace "${WORKSPACE}" \
  --out "${OUT}" \
  --target "${TARGET}" \
  --issue "${ISSUE}" \
  --base-sha "${BASE_SHA}" \
  --image "${HERMES_IMAGE:-nousresearch/hermes-agent@sha256:ef0650d523ee1b5ab32c779acabc446d9936869a9932591553688a62bcf0c42f}" \
  --disabled-routes "${DISABLED_ROUTES:-}" \
  --verify-json "${VERIFY_JSON}" \
  "${COMPLEXITY_ARGS[@]}"

# Monitor will be stopped by trap on EXIT
