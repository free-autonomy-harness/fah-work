# fah-work — воркер агентов FAH

**Что это.** `fah-work` — воркер автономного
конвейера FAH. Он получает задачу из `fah-core`, запускает модель (цепочка
маршрутов NVIDIA с fallback) в Docker, и отдаёт готовый патч артефактом.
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
   Обязательные read-only explore и independent review до и после изменений.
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

- **`NVIDIA_API_KEY`** — ключ моделей для цепочки агентов (org secret, visibility
  на `fah-work`). Опционально несколько ключей `NVIDIA_API_KEY_1..N` +
  переменная `HARNESS_KEY_SLOTS=N` для параллельных слотов (1 ключ = 1 слот;
  без нумерованных ключей параллелизма нет).
- **`MISTRAL_API_KEY_1`** — ключ mistral.ai (тот же секрет, что и слот
  mistral для FreeLLMAPI-роутера); прямой маршрут `mistral-large-4` ходит
  напрямую на `api.mistral.ai`.
- **`FREELLMAPI_KEY`** — ключ агрегатора FreeLLMAPI (роутер
  `scripts/model_chain.freellmapi.json`, model `auto`). cheapllm отдельным
  провайдером харнеса не является: его можно подключить только как upstream
  внутри FreeLLMAPI (факт владельца 2026-12-22).
- **Provider-smoke (`work / provider-smoke`, #232)** — 15 секретов
  `*_API_KEY_1`, по одному на провайдера: `ANYAPI_API_KEY_1`,
  `CHEAPLLM_API_KEY_1`, `KIWI_API_KEY_1`, `TOKENREPLY_API_KEY_1`,
  `TAVILY_API_KEY_1`, `EXA_API_KEY_1`, `COHERE_API_KEY_1`, `GROQ_API_KEY_1`,
  `MISTRAL_API_KEY_1`, `ZAI_API_KEY_1`, `FIRECRAWL_API_KEY_1`,
  `OPENCODE_API_KEY_1`, `AGNES_API_KEY_1`, `ROUTEWAY_API_KEY_1`,
  `BAZAARLINK_API_KEY_1`. Провайдеры (allowlist в
  `scripts/provider_smoke.py`): anyapi, cheapllm, kiwi, tokenreply, tavily,
  exa, cohere, groq, mistral, zai, firecrawl, opencode, agnes, routeway,
  bazaarlink. Smoke только проверяет auth (GET models/usage или POST `{}`),
  без chat/generation; отсутствующий секрет — fail-closed (job падает).
- **`APP_ID` / `APP_PRIVATE_KEY`** — бот `free-autonomy-harness-bot` (org
  секреты, доступ ко всем репо). Права выдаются только в UI GitHub.
- Доступ к целевому репо для бота настраивается владельцем (UI GitHub);
  артефакт патча доставляется через `repository_dispatch` от `fah-core`.

## Цепочка моделей агента (2026-12-21)

Порядок в `scripts/model_chain.json` (закреплён тестом `tests/test_model_stack.py`):

1. `minimax-m3.1-flash-nvidia` (NVIDIA_API_KEY).
2. `inkling-2-small-nvidia` (NVIDIA_API_KEY).
3. `mistral-large-4` — прямой `https://api.mistral.ai/v1`, ключ
   `MISTRAL_API_KEY_1` (тот же, что слот mistral в FreeLLMAPI; NVIDIA-вариант
   mistral-large-4 отдал 410 Gone и удалён).
4. `glm-5.3-flash-nvidia` — **только последний резерв** («пока не используем»,
   решение владельца); вызывается, только если 1–3 упали. Запрет glm касался
   только OpenCode-субагентов: в харнес-цепочке fah-work он допустим (решение
   владельца 2026-12-22), в том числе на вершине лестницы сложности.

- **cheapllm не провайдер харнеса** (факт владельца 2026-12-22): в харнесе два
  агрегатора — NVIDIA и FreeLLMAPI; cheapllm можно подключить только как
  upstream внутри FreeLLMAPI, отдельного endpoint'а `cheapllm.shop` нет
  (выдуманный маршрут `deepseek-v4.1-flash-cheapllm` удалён). deepseek через
  FreeLLMAPI — отдельное решение: роутер работает с model `auto`, поэтому
  конкретную модель за ним не идентифицировать, и deepseek-маршрут не заведён
  в основной цепочке; при `llm: freellmapi` используется
  `scripts/model_chain.freellmapi.json` (provider `freellmapi`, model `auto`,
  ключ `FREELLMAPI_KEY`).
- Прямой провайдер mistral ходит на свой endpoint
  (`DIRECT_PROVIDER_ENDPOINTS` в `scripts/run_chain.py`), не через
  `HERMES_BASE_URL`; нет ключа → preflight пропускает маршрут, цепочка не
  падает и чужой ключ не подставляется (key_env зафиксирован в валидаторе).
- `kimi-k3.1-pro` и `nvidia/nemotron-3.5-super-vl-120b-a12b` убраны из
  цепочки и из allowlist (решение владельца); лестница сложности
  `scripts/complexity.py` пересобрана: inkling=1 → minimax=3 → glm=6.
- Kilo `kilo/nvidia/nemotron-3.5-super-vl:free` — **осознанно отключён**:
  в контуре нет endpoint'а kilo (нет провайдера в `provider_smoke.py`,
  workflow и секретах). Когда endpoint будет заведён, kilo подключается
  ПОСЛЕДНИМ аварийным резервом (после glm), секрет — `KILO_API_KEY`.
  Endpoint не выдумываем: до явного подключения цепочка его не содержит.

## Что здесь лежит (кратко)

| Путь | Назначение |
|---|---|
| `scripts/run_agent.sh`, `scripts/run_chain.py` | Docker + цепочка моделей + fallback; watchdog простоя маршрута (`HARNESS_ROUTE_IDLE_SECONDS`, default 1200 с, 0 = off) считает прогрессом и mtime файлов, и вывод контейнера |
| `scripts/model_chain.json` | единый список моделей для агента и субагентов |
| `scripts/preflight_once.py` | короткий preflight NVIDIA перед каждым маршрутом |
| `scripts/make_patch.sh` | патч из workspace без `.git` |
| `scripts/fetch_issue.py` | промпт из issue + state + команды verify |
| `scripts/notify.py` | dispatch `core/publish`, structured-диагностика |
| `scripts/smoke_model.py` | smoke одного маршрута (`--preflight`, `--deep`) |
| `scripts/provider_smoke.py`, `.github/workflows/provider-smoke.yml` | auth-only smoke внешних провайдеров (`work / provider-smoke`, 15 провайдеров: anyapi, cheapllm, kiwi, tokenreply, tavily, exa, cohere, groq, mistral, zai, firecrawl, opencode, agnes, routeway, bazaarlink; секреты `*_API_KEY_1`): GET models/usage или POST с пустым телом, без chat/generation (#232). z.ai (`zai`) — domestic `open.bigmodel.cn`, при 401/403 один probe global `api.z.ai`. `opencode`: free-маршруты могут требовать official OpenCode client — auth/list НЕ доказывает chat через FreeLLMAPI |
| `scripts/egress-allowlist.sh` | iptables-белый список исходящих соединений контейнера |
| `scripts/subagent_*.py` | субагенты: explore/review, atomic queue, route deadline; router endpoint через `HERMES_BASE_URL` (роль coding — только NVIDIA, fail-closed) |
| `scripts/structured_memory.py`, `memory/playbook.md` | память агента (shadow / playbook / retrieved) |
| `.github/workflows/agent.yml` | `work / agent` |
| `.github/workflows/test-user.yml` | тестирующий юзер (vision-ревью живого сайта) |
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
