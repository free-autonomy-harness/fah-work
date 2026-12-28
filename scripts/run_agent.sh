#!/usr/bin/env bash
# Wrapper: запускает model chain + subagent monitor.
# Аргументы: BASE WORKSPACE OUT PROMPT TARGET ISSUE BASE_SHA [VERIFY_JSON] [TASK_SPEC]
# Issue-less режим: ISSUE пуст, TASK_SPEC (9-й) -- путь к JSON-спеке
# (канонический task-spec или review-fix). Env EXPECTED_HEAD -- exact head.
set -euo pipefail

BASE="${1:?base checkout}"
WORKSPACE="${2:?workspace}"
OUT="${3:?out dir}"
PROMPT="${4:?prompt file}"
TARGET="${5:?target alias}"
ISSUE="${6:-}"
BASE_SHA="${7:?base sha}"
VERIFY_JSON="${8:-}"
TASK_SPEC="${9:-${TASK_SPEC:-}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${ISSUE}" && -n "${TASK_SPEC}" ]]; then
  echo "[run_agent] ERROR: ISSUE and TASK_SPEC are mutually exclusive" >&2
  exit 2
fi
if [[ -z "${ISSUE}" && -z "${TASK_SPEC}" ]]; then
  echo "[run_agent] ERROR: either ISSUE (issue mode) or TASK_SPEC (issue-less mode) is required" >&2
  exit 2
fi

# P5.2: градация сложности 1–6 → минимально достаточная модель. По умолчанию
# выключена (обычный chain без изменений). HARNESS_COMPLEXITY_GRADING=1
# включает выбор стартовой модели по уровню из out/complexity.json (лейбл
# `complexity:N` или авто-оценка fetch_issue); файла нет — цепочка прежняя.
COMPLEXITY_ARGS=()
if [[ "${HARNESS_COMPLEXITY_GRADING:-0}" == "1" && -f "${OUT}/complexity.json" ]]; then
    COMPLEXITY_LEVEL="$(python3 -c "import json,sys
try:
    with open(sys.argv[1], encoding='utf-8') as handle:
        print(json.load(handle).get('level', ''))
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

# Start subagent monitor in background (if an API key is available)
# FreeLLMAPI / custom OpenAI-compatible endpoint: подменяемая цепочка маршрутов
# (роль ярлыка provider'а и т.п. задаётся в файле, см. model_chain.freellmapi.json).
HERMES_CHAIN_FILE="${HERMES_CHAIN_FILE:-${SCRIPT_DIR}/model_chain.json}"

# Fail-fast: относительный chain path, которого нет от CWD, резолвим от корня
# work-репо (рядом со scripts/), а не молча роняем run_chain позже.
if [[ "${HERMES_CHAIN_FILE}" != /* && ! -f "${HERMES_CHAIN_FILE}" ]]; then
    CHAIN_FROM_REPO="$(cd "${SCRIPT_DIR}/.." && pwd)/${HERMES_CHAIN_FILE}"
    if [[ -f "${CHAIN_FROM_REPO}" ]]; then
        echo "[run_agent] chain file '${HERMES_CHAIN_FILE}' not in CWD, using ${CHAIN_FROM_REPO}"
        HERMES_CHAIN_FILE="${CHAIN_FROM_REPO}"
    else
        echo "[run_agent] ERROR: chain file not found: '${HERMES_CHAIN_FILE}' (checked CWD and ${SCRIPT_DIR}/..)" >&2
        exit 1
    fi
fi

MONITOR_PID=""
# Монитор субагентов живёт на хосте. В freellmapi-режиме он ходит через тот же
# роутер; base URL можно переопределить HERMES_SUBAGENT_BASE_URL.
SUBAGENT_BASE_URL="${HERMES_SUBAGENT_BASE_URL:-${HERMES_BASE_URL:-}}"
if [[ -n "${SUBAGENT_BASE_URL}" ]]; then
    MONITOR_API_KEY="${FREELLMAPI_KEY:-}"
    MONITOR_KEY_ENV="FREELLMAPI_KEY"
else
    MONITOR_API_KEY="${NVIDIA_API_KEY:-}"
    MONITOR_KEY_ENV="NVIDIA_API_KEY"
fi

if [[ -z "${MONITOR_API_KEY}" ]]; then
    echo "[run_agent] ${MONITOR_KEY_ENV} not set, subagent monitor disabled"
else
    echo "[run_agent] Starting subagent monitor..."
    # Harness² (T122): кандидаты и assembler работают в отдельных workspace,
    # поэтому монитор слушает и их. Каталоги создаёт run_chain позже: монитор
    # пропускает ещё не существующие пути и подхватывает их в poll-цикле.
    MONITOR_WORKSPACE_ARGS=(--workspace "${WORKSPACE}")
    if [[ -n "${HARNESS2_ENABLED:-}" && "${HARNESS2_ENABLED}" != "0" ]]; then
        MONITOR_WORKSPACE_ARGS+=(
            --workspace "${WORKSPACE}-harness2-A"
            --workspace "${WORKSPACE}-harness2-B"
            --workspace "${WORKSPACE}-harness2-assembler"
        )
    fi
    MONITOR_CHAIN_ARGS=(--chain "${HERMES_CHAIN_FILE}")
    if [[ -n "${HERMES_SUBAGENT_MODEL:-}" ]]; then
        MONITOR_CHAIN_ARGS+=(--model "${HERMES_SUBAGENT_MODEL}")
    fi
    MONITOR_ROUTER_ARGS=()
    if [[ -n "${SUBAGENT_BASE_URL}" ]]; then
        # host.docker.internal — адрес хоста ИЗ контейнера; host-процесс
        # монитора должен идти на 127.0.0.1. Меняем только аргумент монитора,
        # не общий env, и не трогаем другие адреса/gateway IP.
        MONITOR_BASE_URL="${SUBAGENT_BASE_URL//host.docker.internal/127.0.0.1}"
        MONITOR_ROUTER_ARGS+=(--base-url "${MONITOR_BASE_URL}")
    fi
    # Параллелизм субагентов декларативен: число задаёт вызывающий контур
    # (HARNESS_SUBAGENT_MAX_PARALLEL). Здесь нет собственного дефолта-магического
    # числа; не задано — решает монитор.
    MONITOR_PARALLEL_ARGS=()
    if [[ -n "${HARNESS_SUBAGENT_MAX_PARALLEL:-}" ]]; then
        MONITOR_PARALLEL_ARGS+=(--max-parallel "${HARNESS_SUBAGENT_MAX_PARALLEL}")
    fi
    # Аудит №1 P2: ключ не должен попадать в argv монитора — он виден любому
    # локальному процессу в /proc/<pid>/cmdline весь poll-цикл. Обёртка ниже
    # (python3 - читает программу из heredoc-stdin, поэтому код обёртки тоже
    # не в argv) подставляет --api-key в sys.argv уже внутри интерпретатора,
    # читая ключ из MONITOR_API_KEY: ключ уходит монитору через environment
    # (та же схема, что subagent_monitor.py применяет для своих детей), а не
    # через argv. subagent_monitor.py остаётся без правок (argparse --api-key).
    MONITOR_SCRIPT_DIR="${SCRIPT_DIR}" MONITOR_API_KEY="${MONITOR_API_KEY}" python3 - \
        "${MONITOR_WORKSPACE_ARGS[@]}" \
        "${MONITOR_CHAIN_ARGS[@]}" \
        "${MONITOR_ROUTER_ARGS[@]}" \
        "${MONITOR_PARALLEL_ARGS[@]}" \
        --poll-interval 0.5 \
        --stats-file "${OUT}/subagents.json" \
        --usage-dir "${OUT}" \
        --base-repo "${BASE}" \
        --base-sha "${BASE_SHA}" \
        --artifact-dir "${OUT}" <<'PY' &
import os
import sys

repo_root = os.path.dirname(os.environ["MONITOR_SCRIPT_DIR"])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
from scripts import subagent_monitor  # noqa: E402

argv = ["--api-key", os.environ["MONITOR_API_KEY"]] + sys.argv[1:]
sys.exit(subagent_monitor.main(argv))
PY
    MONITOR_PID=$!
    echo "[run_agent] Subagent monitor started (PID: ${MONITOR_PID})"
fi

# Cleanup function
cleanup() {
    if [[ -n "${MONITOR_PID}" ]]; then
        # Check if process exists before attempting to kill
        if kill -0 "${MONITOR_PID}" 2>/dev/null; then
            echo "[run_agent] Stopping subagent monitor (PID: ${MONITOR_PID})"
            kill -TERM "${MONITOR_PID}" 2>/dev/null
            sleep 1
            if kill -0 "${MONITOR_PID}" 2>/dev/null; then
                echo "[run_agent] Monitor still alive, sending SIGKILL"
                kill -KILL "${MONITOR_PID}" 2>/dev/null
            fi
            # Bounded wait: `wait` без ограничения мог повесить teardown job'а,
            # если монитор не умирает (например, D-state). Ждём максимум 10с;
            # зомби (state Z) реапится через wait мгновенно, живой застрявший
            # процесс оставляем init'у.
            for _ in {1..10}; do
                kill -0 "${MONITOR_PID}" 2>/dev/null || break
                sleep 1
            done
            if kill -0 "${MONITOR_PID}" 2>/dev/null; then
                state="$(awk '{print $3}' "/proc/${MONITOR_PID}/stat" 2>/dev/null || true)"
                if [[ "${state}" == "Z" ]]; then
                    wait "${MONITOR_PID}" 2>/dev/null || true
                else
                    echo "[run_agent] Monitor ${MONITOR_PID} not gone after 10s (state ${state:-unknown}); not waiting"
                fi
            else
                wait "${MONITOR_PID}" 2>/dev/null || true
            fi
        fi
    fi
}
trap cleanup EXIT INT TERM

# Run the model chain
SPEC_ARGS=()
if [[ -n "${TASK_SPEC}" ]]; then
  # Issue-less: review-fix-task (уже валидированный plan->implement task)
  # делегируем review_fix_run.py; остальные спеки -- run_chain.py --task-spec.
  SPEC_KIND="$(python3 - "${TASK_SPEC}" <<'PY'
import json
import sys
from pathlib import Path

raw = sys.argv[1]
try:
    text = Path(raw).read_text(encoding="utf-8") if Path(raw).is_file() else raw
    payload = json.loads(text)
except (OSError, ValueError):
    # Разбор и внятную ошибку сделает run_chain --task-spec.
    print("")
else:
    kind = payload.get("kind") if isinstance(payload, dict) else None
    print(kind if isinstance(kind, str) else "")
PY
)"
  if [[ "${SPEC_KIND}" == "review-fix-task" ]]; then
    REVIEW_ARGS=(--task "${TASK_SPEC}" --base "${BASE}" --workspace "${WORKSPACE}" --out "${OUT}")
    if [[ -n "${HERMES_CHAIN_FILE:-}" ]]; then REVIEW_ARGS+=(--chain "${HERMES_CHAIN_FILE}"); fi
    if [[ -n "${EXPECTED_HEAD:-}" ]]; then REVIEW_ARGS+=(--expected-head "${EXPECTED_HEAD}"); fi
    if [[ -n "${DISABLED_ROUTES:-}" ]]; then REVIEW_ARGS+=(--disabled-routes "${DISABLED_ROUTES}"); fi
    python3 "${SCRIPT_DIR}/review_fix_run.py" "${REVIEW_ARGS[@]}"
    exit $?
  fi
  SPEC_ARGS=(--task-spec "${TASK_SPEC}")
  if [[ -n "${EXPECTED_HEAD:-}" ]]; then SPEC_ARGS+=(--expected-head "${EXPECTED_HEAD}"); fi
fi

PROMPT_ARGS=()
if [[ -f "${PROMPT}" ]]; then
  PROMPT_ARGS=(--prompt "${PROMPT}")
fi

ISSUE_ARGS=()
if [[ -n "${ISSUE}" ]]; then
  ISSUE_ARGS=(--issue "${ISSUE}")
fi

python3 "${SCRIPT_DIR}/run_chain.py" \
  --chain "${HERMES_CHAIN_FILE}" \
  "${PROMPT_ARGS[@]}" \
  --base "${BASE}" \
  --workspace "${WORKSPACE}" \
  --out "${OUT}" \
  --target "${TARGET}" \
  "${ISSUE_ARGS[@]}" \
  --base-sha "${BASE_SHA}" \
  --image "${HERMES_IMAGE:-nousresearch/hermes-agent@sha256:ef0650d523ee1b5ab32c779acabc446d9936869a9932591553688a62bcf0c42f}" \
  --disabled-routes "${DISABLED_ROUTES:-}" \
  --verify-json "${VERIFY_JSON}" \
  "${SPEC_ARGS[@]}" \
  "${COMPLEXITY_ARGS[@]}"

# Monitor will be stopped by trap on EXIT
