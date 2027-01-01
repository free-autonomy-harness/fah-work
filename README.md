# fah-work — воркер агентов FAH

**Что это.** `fah-work` — воркер автономного
конвейера FAH. Он получает задачу из `fah-core`, запускает модель
(единственный маршрут Nemotron (NVIDIA)) в Docker, и отдаёт готовый патч
артефактом.
Код пишет только воркер; `fah-core` выбирает задачу и делает PR/merge, а
`fah-manage-settings` только настраивает GitHub.

**Зачем.** Чтобы проблема «кто пишет код» была изолирована: агент не имеет прав
на merge, защиту веток или настройки организации — он только собирает патч.

## Общий цикл FAH (где здесь работа)

1. **Triage** (`fah-core`) — задача из issue определяет целевой проект.
2. **Dispatch** (`fah-core / dispatch`) — берёт старейшую `harness:task`,
   ставит `harness:active`, запускает `work / agent` в `fah-work`.
3. **Agent** (`work / agent`, **здесь**) — модель в Docker читает issue и
   накопленный state, пишет код, собирает патч в артефакт `harness-output`.
   Read-only explore до вызова (не гейт: при сбое маршрут идёт без него) и
   independent review итогового diff после изменений (в обычном контуре —
   обязательный гейт PASS).
4. **Publish** (`fah-core / publish`) — применяет патч к чистому clone на
   `base_sha`, прогоняет guard + verify, создаёт PR в target-репо.
5. **Checks / merge / deploy** — `harness/verify`, `external/verify` (из
   `fah-verify`), нативный CI, затем авто-merge контуром AI-review +
   trusted merger и deploy на сайт.

## Что делает пользователь

Обычно — ничего, кроме одного действия: **открыть issue в `fah-core`**
(шаблон «Harness task»: заголовок, `Details`, `Done when`, `Constraints`).
Лейбл `harness:task` и целевой проект ставит автоматический triage (ручной
override — `[alias]` в заголовке или лейбл `target:<alias>`).
Дальше всё — диспетчер, агент, PR, проверки, merge, deploy — идёт само.
Статус задачи виден в issue: лейблы + один обновляемый комментарий
«Harness: что происходит».

## Живые ссылки

- Очередь задач (issues): https://github.com/free-autonomy-harness/fah-core/issues?q=label%3Aharness%3Atask
- Проект fain: https://free-autonomy-harness.github.io/fain/
- Хроника: https://free-autonomy-harness.github.io/fah-chronicle/
- Консоль владельца: https://free-autonomy-harness.github.io/fah-console/
- Организация: https://github.com/free-autonomy-harness

## Секреты и права, которые реально нужны

- **`SUBQ_API_KEY`** — ключ опционального direct-провайдера `subq`
  (key-slots/очереди Q4/Q5/Q6). В боевой цепочке `fah-work`
  (`scripts/model_chain.json`) SubQ-маршрута больше нет (2026-12-23: модели
  везде Nemotron), но провайдер не выключен: allowlist `SUBQ_API_KEY` +
  `SUBQ_API_KEY_2..16` живой в `task-runner.yml` и `review-fix.yml`
  (выбор имени — `scripts/key_slots.py select-queue --queue subq`), в
  `fah.config.yml` — `providers.subq` (`priority`: issue `[3]`,
  service `[1,2]`). Пустая SubQ-очередь прогон не роняет: строго
  `select-queue --queue subq` при пустой очереди падает fail-closed (exit 1 /
  QueueSelectionError), а обёртка-шаг в `task-runner.yml:299-303` ловит это
  и пишет пустое `name=`; downstream получает пустой `SUBQ_API_KEY`
  (direct subq routes disabled).
- **`NVIDIA_API_KEY`** — ключ NVIDIA-маршрута цепочки
  (`nemotron-super-vl-nvidia`; org secret, visibility на `fah-work`).
  Опционально несколько ключей `NVIDIA_API_KEY_1..16`. Ёмкость харнеса —
  сумма лимитов живых ключей: `providers.<p>.limit` из `fah.config.yml`
  (override `HARNESS_KEY_LIMIT_<PROVIDER>`); переменная
  `HARNESS_KEY_SLOTS=N` — только fallback-коридор для CI, когда живых
  ключей не обнаружено. Очереди: Q1 `issue` (нечётные ключи; одиночный base
  `NVIDIA_API_KEY` — только fallback при их отсутствии, не в сумме) и
  Q2 `service` (чётные), без fallback между ними; выбирает ключ
  `python scripts/key_slots.py select-queue --queue <q> --discriminator
  <issue> --config fah.config.yml` (env-режим, из secrets allowlist'ом).
  Слот/ключ не найден → fail-closed: отсутствующий ключ не подменяется
  чужим. Явный allowlist секретов вместо дампа `secrets` (A-37, work#141):
  `task-runner.yml` принимает `NVIDIA_API_KEY` + нечётные `_1.._15` (Q1) и
  `SUBQ_API_KEY` + `_2.._16`, в логи/outputs идёт только имя ключа.
  `review-fix` резолвит слот сам (work#156, зеркало прежнего `agent.yml`):
  `NVIDIA_API_KEY_<slot>` (slot 1, `HARNESS_KEY_SLOTS`), legacy одиночный
  ключ — только при `slots=1`; task-режим `agent.yml` с work#148 выбирает
  ключ Q1-селектором (`needs.plan.outputs.nvidia_key_secret`).
- **`MISTRAL_API_KEY_1`** — ключ mistral.ai (тот же секрет, что и слот
  mistral для FreeLLMAPI-роутера и provider-smoke); прямой провайдер mistral
  поддержан в `run_chain.py`, но в боевой цепочке маршрута нет.
- **`FREELLMAPI_KEY`** — ключ агрегатора FreeLLMAPI (роутер
  `scripts/model_chain.freellmapi.json`, model `auto`). В харнесе два
  агрегатора — NVIDIA и FreeLLMAPI; сторонние upstream'ы подключаются только
  внутри FreeLLMAPI, отдельным провайдером харнеса не бывают (факт владельца
  2026-12-22).
- **Provider-smoke (`work / provider-smoke`, #232)** — 14 секретов
  `*_API_KEY_1`, по одному на провайдера: `ANYAPI_API_KEY_1`,
  `KIWI_API_KEY_1`, `TOKENREPLY_API_KEY_1`,
  `TAVILY_API_KEY_1`, `EXA_API_KEY_1`, `COHERE_API_KEY_1`, `GROQ_API_KEY_1`,
  `MISTRAL_API_KEY_1`, `ZAI_API_KEY_1`, `FIRECRAWL_API_KEY_1`,
  `OPENCODE_API_KEY_1`, `AGNES_API_KEY_1`, `ROUTEWAY_API_KEY_1`,
  `BAZAARLINK_API_KEY_1`. Провайдеры (allowlist в
  `scripts/provider_smoke.py`): anyapi, kiwi, tokenreply, tavily,
  exa, cohere, groq, mistral, zai, firecrawl, opencode, agnes, routeway,
  bazaarlink. Smoke только проверяет auth (GET models/usage или POST `{}`),
  без chat/generation; отсутствующий секрет — fail-closed (job падает).
- **`APP_ID` / `APP_PRIVATE_KEY`** — бот `free-autonomy-harness-bot` (org
  секреты, доступ ко всем репо). Права выдаются только в UI GitHub.
- Доступ к целевому репо для бота настраивается владельцем (UI GitHub);
  артефакт патча доставляется через `repository_dispatch` от `fah-core`.

## Цепочка моделей агента (2026-12-23)

`scripts/model_chain.json` (закреплён тестами `tests/test_model_stack.py`,
`tests/test_nemotron_chain_guard.py` и `tests/test_subq_chain.py`) содержит
ровно один маршрут:

1. `nemotron-super-vl-nvidia` — `nvidia/nemotron-3.5-super-vl-120b-a12b`
   (NVIDIA_API_KEY): единственная модель харнеса.

- Лестница сложности `scripts/complexity.py` схлопнута до этой же модели:
  уровни 1–6 отображаются на Nemotron, более способных маршрутов в лестнице
  нет. SubQ-маршрут в боевую цепочку не возвращается (2026-12-23, #114
  закрыт); провайдер `subq` остаётся поддержанным в `run_chain.py` (как
  прямой mistral), allowlist SubQ-ключей живой (см. «Секреты»), но в боевой
  цепочке его нет.
- **Выдуманные прямые маршруты сторонних агрегаторов удалены** (факт владельца
  2026-12-22): в харнесе два агрегатора — NVIDIA и FreeLLMAPI; внешние
  upstream'ы подключаются только внутри FreeLLMAPI, отдельного провайдера и
  endpoint'а у харнеса для них нет. deepseek через FreeLLMAPI — отдельное
  решение: роутер работает с model `auto`, поэтому конкретную модель за ним
  не идентифицировать, и deepseek-маршрут не заведён в основной цепочке; при
  `llm: freellmapi` используется `scripts/model_chain.freellmapi.json`
  (provider `freellmapi`, model `auto`, ключ `FREELLMAPI_KEY`).
- Прямой провайдер mistral остаётся поддержанным в `scripts/run_chain.py`
  (`DIRECT_PROVIDER_ENDPOINTS`) и ходит на свой endpoint, не через
  `HERMES_BASE_URL`; в боевой цепочке его больше нет. Нет ключа маршрута →
  preflight пропускает маршрут, цепочка не падает и чужой ключ не
  подставляется (key_env зафиксирован в валидаторе).
- Исторический контекст: `kimi-k3.1-pro` выведен из цепочки и allowlist
  решением владельца 2026-12-21. Nemotron-консолидация 2026-12-22 (#104)
  заменила остальные NVIDIA-маршруты (`minimax-m3.1-flash`,
  `inkling-2-small`, `glm-5.3-flash`) одной
  `nvidia/nemotron-3.5-super-vl-120b-a12b` и убрала из боевой цепочки прямой
  `mistral-large-4` (его NVIDIA-вариант отдал 410 Gone и удалён раньше).
  2026-12-23 из цепочки убран и SubQ-маршрут: модели везде Nemotron
  (решение владельца; allowlist SubQ-ключей остаётся только для
  опционального direct-провайдера).
  Kilo `kilo/nvidia/nemotron-3.5-super-vl:free` осознанно не подключён: в
  контуре нет endpoint'а kilo (нет провайдера в `provider_smoke.py`, workflow
  и секретах). Когда endpoint будет заведён, kilo подключается отдельным
  решением, секрет — `KILO_API_KEY`; endpoint не выдумываем.
- **Harness²** (секция `harness2` в `fah.config.yml`, T122/T129): два
  кандидата A/B (стратегии `direct`/`tests-first`, память A —
  `retrieved`/`playbook`, B — `baseline`/`shadow`) и assembler, который
  всегда пишет свою финальную версию (`DECISION: own_version`). Примитивы —
  `scripts/harness2.py`, слой кандидатов/assembler — `scripts/assembler_layer.py`,
  проводка — `scripts/run_chain.py`. Включён по умолчанию и в workflow
  (`HARNESS2_ENABLED` из vars, default `1`), и в `fah.config.yml`
  (`harness2.enabled: true`, канон владельца: каждый AI-вызов идёт
  кандидатами A+B + assembler C); приоритет env > конфиг, opt-out —
  `HARNESS2_ENABLED=0` в env/workflow vars или `enabled: false` в конфиге;
  пустой env конфиг не перебивает. Настройки `HARNESS2_STRATEGIES`,
  `HARNESS2_MEMORY_MODES`, `HARNESS2_ASSEMBLER_ROUTE`; отчёт/бенч —
  `fah-shell/scripts/candidate_report.py` (`out/harness2` → `out/bench`).

## Что здесь лежит (кратко)

| Путь | Назначение |
|---|---|
| `scripts/run_agent.sh`, `scripts/run_chain.py` | Docker + цепочка моделей + fallback; watchdog простоя маршрута (`HARNESS_ROUTE_IDLE_SECONDS`, default 1200 с, 0 = off) считает прогрессом и mtime файлов, и вывод контейнера |
| `scripts/model_chain.json` | единый список моделей для агента и субагентов |
| `scripts/key_slots.py`, `fah.config.yml` | ключи/очереди Q1 `issue`, Q2 `service`, Q4–Q6 `subq`: `select-queue`, лимиты `providers.*.limit`, `priority`, fail-closed |
| `scripts/task_spec.py`, `scripts/review_fix_spec.py` | единый JSON task-spec (issue/pr-fix/meta-review: exact SHA, masked-тексты, `token_scope`) и review-fix-спека |
| `scripts/harness2.py`, `scripts/assembler_layer.py` | Harness²: примитивы (`DECISION`, ранг, конфиг) и слой двух кандидатов + assembler |
| `scripts/redact.py` | единое маскирование секретов в логах, отчётах и артефактах |
| `scripts/preflight_once.py` | короткий preflight перед каждым маршрутом (endpoint маршрута: NVIDIA, SubQ или роутер) |
| `scripts/fetch_issue.py` | промпт из issue + state + команды verify |
| `scripts/notify.py` | dispatch `core/publish` и `harness-event` в `fah-connection`, cost-отчёт, structured-диагностика |
| `scripts/smoke_model.py` | smoke одного маршрута (`--preflight`, `--deep`) |
| `scripts/provider_smoke.py`, `.github/workflows/provider-smoke.yml` | auth-only smoke внешних провайдеров (`work / provider-smoke`, 14 провайдеров: anyapi, kiwi, tokenreply, tavily, exa, cohere, groq, mistral, zai, firecrawl, opencode, agnes, routeway, bazaarlink; секреты `*_API_KEY_1`): GET models/usage или POST с пустым телом, без chat/generation (#232). z.ai (`zai`) — domestic `open.bigmodel.cn`, при 401/403 один probe global `api.z.ai`. `opencode`: free-маршруты могут требовать official OpenCode client — auth/list НЕ доказывает chat через FreeLLMAPI |
| `scripts/egress-allowlist.sh` | iptables-белый список исходящих соединений контейнера |
| `scripts/subagent_*.py` | субагенты: explore/review, atomic queue, route deadline; router endpoint через `HERMES_BASE_URL` (роль coding — только NVIDIA, fail-closed) |
| `scripts/structured_memory.py`, `memory/playbook.md` | память агента (shadow / playbook / retrieved) |
| `.github/workflows/agent.yml` | `work / agent` (issue-режим; task-режим делегирует в `task-runner.yml`) |
| `.github/workflows/task-runner.yml` | общий reusable-прогон по JSON task-spec: checkout exact head, prompt, цепочка, gitleaks, push только PR-head; allowlist ключей A-37, Harness² env |
| `.github/workflows/review-fix.yml` | review-fix по `repository_dispatch` от merger'а: режимы validate/run, прогон делегирует в `task-runner.yml` (слот ключа work#156: `NVIDIA_API_KEY_<slot>`) |
| `.github/workflows/lessons-extract.yml` | урок из артефакта успешного `work / agent` (Q2-ключ) → `draft.json`/`facts.json`, dispatch `lessons-extract-ready` в `fah-shell / memory-publish` |
| `.github/workflows/check-models.yml` | smoke маршрутов `scripts/model_chain*.json` (`preflight`/`full`) |
| `.github/workflows/cost-report.yml`, `scripts/cost_report.py` | пересчёт стоимости прогона в issue (операционно; основной путь — `notify`) |
| `.github/workflows/notify.yml` | `workflow_run` после `work / agent`: dispatch `core/publish`, `harness-event`, cost-отчёт |
| `.github/workflows/test-user.yml` | тестирующий юзер (vision-ревью живого сайта) |
| `.github/workflows/ci.yml` | unit-тесты (`tests/test_runner.sh`) на push/PR |
| `tests/` | юнит-тесты без сети |

## Устаревшее (не использовать)

- Старые имена `harness-core` / `harness-work` / `harness-console` заменены на
  `fah-core` / `fah-work` / `fah-console` (CV156); в живых конфигах, коде и
  документах их быть не должно.
- Ручной merge не норма: kernel PR сливает автономный контур AI-review +
  trusted merger; `harness:needs-approval` — только fallback.
- Gemini заменён на одну `NVIDIA_API_KEY` (CV148).

## Локальная проверка

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m py_compile scripts/*.py
```
