# Справочник агента: fah-work

Компактный рабочий справочник для агента и субагента, который работает в
`fah-work` — воркере FAH. Получает задачу из
`fah-core`, запускает модель в Docker, отдаёт патч артефактом.

## Модели и цепочка (`model_chain.json`)

Единый список для основного агента и субагентов, с таймаутом каждого маршрута
`timeout_seconds: 3300` (см. `scripts/model_chain.json` — источник истины):

1. `moonshotai/kimi-k3.1-pro` — Kimi K3.1 Pro
2. `z-ai/glm-5.3-flash` — GLM 5.3 Flash
3. `minimaxai/minimax-m3.1-flash` — MiniMax M3.1 Flash
4. `thinkingmachines/inkling-2-small` — Inkling 2 Small
5. `mistralai/mistral-large-4-1t-a52b` — Mistral Large 4
6. `nvidia/nemotron-3.5-super-vl-120b-a12b` — Nemotron 3.5 Super VL 120B A12B

Fallback сохраняет накопленные правки и передаёт следующей модели ограниченный
redacted handoff (`harness-state`, список файлов, хвост лога). Общий бюджет
цепочки считается из job-лимита: `HARNESS_CHAIN_BUDGET_SECONDS = (HARNESS_AGENT_TIMEOUT_MINUTES − 20) × 60`
(по умолчанию `(360−20)·60 = 20400` с = 340 мин: 20 мин запаса на setup до лимита
GitHub job 360 мин).

Watchdog простоя маршрута: раз в минуту (`HEARTBEAT_SECONDS`) heartbeat пишет
`elapsed`, `last_activity` и `age` и убивает контейнер, если прогресса нет
дольше `HARNESS_ROUTE_IDLE_SECONDS` (default 1200 с, 0 отключает). Прогрессом
считаются и изменения файлов workspace/out, и непустой вывод контейнера
(stdout/stderr читаются потоком), поэтому живой медленный вызов не выглядит
зависшим. Некорректное значение переменной (не число или отрицательное)
игнорируется с warning'ом в пользу дефолта.

- `scripts/preflight_once.py` — короткий `2+2` preflight NVIDIA перед каждым
  маршрутом; лимит 300 с (`PREFLIGHT_TIMEOUT_SECONDS`), при неудаче маршрут
  пропускается без основного вызова.
- `scripts/run_chain.py` — цепочка маршрутов, handoff между ними.
- `scripts/make_patch.sh` — патч из workspace без `.git`.
- `scripts/smoke_model.py` — smoke одного маршрута (`--preflight`, `--deep`).
- `scripts/fetch_issue.py` — промпт из issue + state + команды verify;
  `--verify-json` передаёт секцию проверок из манифеста в промпт.

## Субагенты (обязательные explore / review)

- До основного вызова — read-only **explore**; после изменений — независимый
  **review** итогового diff. Оба обязательны; finish без них блокируется.
- Дополнительные вызовы — через atomic queue `.harness-subagents/<id>/`
  (запись tmp + rename, уникальные id, namespace request/response). Ответы
  прошлых routes не принимаются (stale response).
- Нет жёсткого лимита 120 с: `timeout_seconds: null` = оставшееся время текущего
  main route (`HARNESS_ROUTE_DEADLINE`).
- `scripts/subagent_once.py` — один bounded вызов отдельным процессом
  (`NVIDIA_SUBAGENT_HTTP_TIMEOUT`, default 110 с). Без `HERMES_BASE_URL` —
  NVIDIA API и `NVIDIA_API_KEY`; с `HERMES_BASE_URL` — OpenAI-compatible
  роутер `<base>/chat/completions` (`FREELLMAPI_KEY`, fallback
  `NVIDIA_API_KEY`). Роль `coding` остаётся NVIDIA-only: при router endpoint
  она fail-closed. Монитор: `--base-url` (default `HERMES_BASE_URL`),
  `--max-parallel "${HARNESS_SUBAGENT_MAX_PARALLEL:-4}"`.

## Память агента (shadow / baseline / playbook / retrieved)

- `scripts/structured_memory.py` — read-only retrieval из versioned snapshot
  `memory/published.json` (записи нет, online learning нет). Schema +
  quarantine + forbidden-pattern checks, лексический/BM25 поиск, максимум 3
  урока, ограниченный token budget, namespace target+task+language.
- Обычная очередь — **shadow**: snapshot читается, выборка пишется в
  `memory.json`, но prompt остаётся byte-identical baseline.
- `HARNESS_MEMORY_ENABLED=true` — только после живого A/B-решения.
- `memory/playbook.md` — статические правила для экспериментального режима;
  `HARNESS_MEMORY_PLAYBOOK=true` добавляет секцию правил в prompt.
- `work / agent` принимает `memory_mode=baseline|shadow|playbook|retrieved`.
  Обычная очередь — `shadow` (prompt без изменений).

## P5.5: английский промпт, русский ответ

- `scripts/prompt.en.md` — английская версия промпта, ответ **на русском**.
- Переключатель `EN_PROMPT_RU_RESPONSE` (default off).

## Test-user: request ledger

- `scripts/test_user_requests.py` строит **rebuilt materialized view** запросов:
  GitHub (`issues?state=all`) — source of truth, локальный ledger состояние не
  коммитит.
- В unresolved ledger попадают только открытые запросы. Любой закрытый
  issue (независимо от `state_reason`, не только `harness:done`) удаляется из
  unresolved, но остаётся duplicate witness: отклонённый владельцем запрос не
  пересоздаётся автоматически. Предикат witness'а — `resolved`
  (`state == "closed"`), а `completed = resolved and harness:done` — только
  классификация done/rejected для отчёта (закрытый `not_planned`:
  `resolved=true, completed=false`); линковка закрытого witness'а запрещена
  по `resolved`. Retry-событие — только `closed` + `harness:retry`: такой
  issue не witness и попадает в `retries[]` dedup-артефакта. Открытый issue
  с `harness:retry` или `state_reason="reopened"` имеет `retry=true`, но
  остаётся canonical/open witness и в `retries[]` не попадает.
- Открытые дубли с одинаковым canonical key схлопываются: canonical issue —
  минимальный номер, остальные получают `duplicate_of`, не считаются
  unresolved и не закрываются автоматически.
- Identity запроса: короткий key (`console.create_repository`), нормализованный
  title и fingerprint details; marker хранится в body issue.
- Legacy issue без marker учитываются по `target:<alias>`; parent marker
  необязателен, но если присутствует — должен совпадать.
- Ошибка reconciliation/list запрещает создание нового issue (fail-closed),
  но не роняет review/comment. В `dry_run` GitHub только читается: issue,
  comment и sub-issue не меняются.
- Concurrency workflow — по паре `issue_repo+issue` (один родитель-проект):
  задачи создаёт только прогон своего родителя, поэтому одинаковые parent
  не гоняются между reconcile и create, а разные проекты
  (console/fain/ручной dispatch) идут параллельно и не отменяют pending
  друг друга. `cancel-in-progress: false` сохранён (окно PR#9).
- `out/test-user-ledger.json` (только unresolved, без body/transcript) и
  компактный `out/test-user-dedup.json` попадают в существующий artifact
  workflow. Witness для кандидата выбирается детерминированно по тирам:
  open canonical → closed done (`closed_done`) → closed rejected
  (`closed_rejected`); любой closed подавляет по совпадению `key` (также
  title/details), классификация done/rejected меняет только
  `reason`/`witness_class`. В dedup-файле для подавления есть `duplicate_of`
  (`repo#issue` первичного witness'а), `also` (остальные совпавшие
  witness'ы), `reason` (`open_key` / `open_title` / `open_details` /
  `closed_done` / `closed_rejected` / `legacy_key` / `open_duplicate`),
  `match`, `witness_class`, `state`, `state_reason`, `completed`, `url`,
  `retry` и canonical `key`; `retries[]` содержит только
  `closed` + `harness:retry` с `reason="harness:retry"`.

## Диагностика и секреты

- Все маршруты используют `NVIDIA_API_KEY` (`key_env` в `model_chain.json`).
  Ключ только в env-file своего маршрута (`0600`), удаляется после вызова.
- `NVIDIA_API_KEY_1..N` + `HARNESS_KEY_SLOTS=N` — параллельные слоты
  (`slot = issue % N`). 1 ключ = 1 слот.
- `egress-allowlist.sh` — iptables default DROP, белый список ассетов; в лог
  попадают только provider/model, число аргументов, имена флагов.
- `notify.py` читает `meta.attempts` и `usage-<route>.json` — structured
  цепочка вида `kimi: HTTP 429 … → mistral: success …`.

## Запреты агента

- Не писать уроки, не править target-репо (sandbox/lab/fain) и контент-репо
  (хроника) руками, не закрывать/чистить issue напрямую.
- Не трогать `docs/plan/*` и `AGENTS.md`.
- Не делать `manage / repo-new`, не создавать `targets/*.yml` вручную.

## Команды тестов (work)

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m py_compile scripts/*.py
bash tests/test_runner.sh
```
