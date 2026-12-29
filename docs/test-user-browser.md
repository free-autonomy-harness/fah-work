# test-user-browser (T39)

Browser-driven multi-step probe: автономный цикл «глазами тестового
пользователя» поверх живой Pages-страницы. Модуль **только browser evidence**:
никаких GitHub-мутаций (issue/PR/dispatch), recreate/dedup остаются в
`test_user_requests.py` (T38/T40).

## Запуск

```bash
NVIDIA_API_KEY=... python scripts/test_user_browser.py \
  --live-url https://free-autonomy-harness.github.io/fain/ \
  --out-dir out
```

Флаги: `--max-steps` (default 8, ≥2), `--allow-prefix` (повторяемо, default —
текущий URL fain из `core/targets/fain.yml`), `--model`, `--timeout`,
`--no-stream`.

CI: workflow `work / test-user` выполняет browser-шаги по умолчанию
(`browser_steps` default `true`; opt-out -- `browser_steps: false`) отдельным
шагом после ревью, артефакты попадают в тот же upload `out/`. Шагу передаётся
allowlist из base-пути live_url проекта (`scripts/live_url_prefix.py`), иначе
не-fain проект (console) упирался бы в default-префикс fain Pages; отсутствие
browser runtime -- честный skip (см. ниже), а не красный прогон.

## Цикл и артефакты

`goto(live_url)` → повторять до `stop`/`max_steps`:
наблюдение (screenshot + state) → модель возвращает JSON-решение →
исполнение → новая observation. На **каждый** шаг в `out/`:

- `test-user-browser-trace.jsonl` — строка на шаг: `step`, `ts`, `action`,
  `target`, `reason`, `screenshot` (+`screenshot_bytes`), `observation`,
  `result`, `error` (`{class, source, message}`);
- `browser-steps/step-NNN.png` — скриншот шага;
- `test-user-browser-manifest.json` — итог: `stopped_reason`
  (`model_stop` / `max_steps_reached` / `error` / `skipped`), `ok`, `error`,
  `actions_seen`, allowlists; при skip дополнительно `skipped: true`,
  `skip_reason`, а `trace_path`/`steps_dir` = `null` (trace и скриншоты в
  этом прогоне не пишутся, stale-артефакты прошлого прогона удаляются).

## Безопасность

- Allowlist действий: `click`, `scroll`, `back`, `stop`, `goto` (read-only
  навигация). Неизвестное действие → fail-closed, без попытки исполнения.
- Target allowlist: только `https://`-префиксы; по умолчанию fain Pages,
  в CI — base-путь live_url проекта (`scripts/live_url_prefix.py` →
  `--allow-prefix`); `goto` на чужой URL и переход после `click` вне списка →
  fail-closed, сессия останавливается.
- Credential/destructive селекторы (`password`, `payment`, `token`, …)
  блокируются по подсказке, до исполнения.
- Cookies/localStorage/заголовки не читаются; URL в артефактах без
  query/fragment; весь текст артефактов через `redact()`.
- Тесты — на мок-драйвере (`tests/test_test_user_browser.py`), без Chrome;
  production-адаптер — Playwright (уже в workflow). Если playwright/chromium
  не установлены, прогон не краснеет: manifest со `stopped_reason=skipped` и
  `skip_reason`, exit code 0. Прочие сбои запуска браузера остаются
  fail-closed.

## Ошибки (machine-readable, не тихий skip)

`error.class`: `transport` (сеть/HTTP/таймаут провайдера, нет ключа),
`model` (решение не извлекается), `non_stream` (стрим без `finish_reason`,
битый chunk/тело), `action` (политика allowlist, сбой исполнителя,
HTTP-ошибка страницы `source=page`, нет browser runtime `source=runtime`).
Первая ошибка останавливает сессию; exit code 2, артефакты записаны.
`max_steps_reached` — явная остановка по бюджету, не ошибка.

Реальные ошибки страницы fail-closed: `goto`/`back`/навигация после `click`
со статусом >= 400 и uncaught JS error дают шаг `error` (класс `action`,
`source=page`), а не «успешную» observation. Отсутствие browser runtime
(playwright/chromium не установлены) — не ошибка страницы: CLI пишет manifest
`{stopped_reason: "skipped", skipped: true, skip_reason, ok: true}`, печатает
причину и выходит с кодом 0, чтобы прогон не краснел без страницы.

## Наблюдение и артефакты

Observation шага: `url` (без query/fragment/userinfo), `title`,
`scroll_y`/`scroll_max_y`, `elements[]`, `digest_head`, `dialogs[]`
(alert/confirm закрываются автоматически и записываются). Скриншоты лежат
файлами `browser-steps/step-NNN.png`; в trace/manifest только относительный
путь и размер — без URL/query, base64 и data-URL.

## Схема Harness² A/B/C (`test_user.harness2`)

Модифицированная шаблонная схема Harness² (план, item 2): браузерный
test-user запускается как три сеанса (`scripts/test_user_scheme.py`):

- **A («голый»)** — браузерный сеанс БЕЗ задания (`strategy: explore`,
  `knows_task: false`): свободное осмысленное исследование (клики, скролл,
  переходы), в `reason` — что понятно/сломано/неудобно;
- **B («знает задание»)** — тот же цикл, но с начальным заданием
  (`strategy: goal`, `knows_task: true`): целенаправленные действия к цели;
- **C (ассемблер)** — получает задание и сводки A и B, проводит СВОЙ
  браузерный сеанс (`strategy: verify`, свой драйвер, `out/harness2/C/`),
  затем отдельным вызовом модели возвращает JSON
  `{confirmed, unconfirmed, rationale}` (парсинг fail-closed). В результаты
  (`out/test-user-browser-findings.json`, `findings[]` со `status:
  confirmed`) попадает только подтверждённое, прошедшее порог
  `confirmation.min_evidence_steps`; спорное и неподтверждённое — только в
  `unconfirmed`.

Конфигурация — секция `test_user.harness2` в `fah.config.yml` (или файл из
`TEST_USER_SCHEME_CONFIG`), все параметры обязательны и без хардкода в коде:
`enabled`, `parallel`, `candidate_timeout_seconds`,
`assembler_timeout_seconds`, `candidates` (ровно A/B: `name`, `strategy`,
`knows_task`, `max_steps`, `model_route`), `assembler` (`strategy`,
`knows_task`, `max_steps`, `model_route`), `confirmation.min_evidence_steps`.
Env-override: `TEST_USER_SCHEME` (1/0), `TEST_USER_SCHEME_CONFIG`,
`TEST_USER_SCHEME_PARALLEL`, `TEST_USER_SCHEME_CANDIDATE_TIMEOUT_SECONDS`,
`TEST_USER_SCHEME_ASSEMBLER_TIMEOUT_SECONDS`, `TEST_USER_SCHEME_MAX_STEPS`,
`TEST_USER_SCHEME_ASSEMBLER_MAX_STEPS`, `TEST_USER_SCHEME_MIN_EVIDENCE_STEPS`.
Схема включена по умолчанию в `fah.config.yml` (`test_user.harness2.enabled:
true`): ежедневный browser-probe test-user идёт A/B/C, а не прежним одиночным
сеансом. Opt-out: `enabled: false` в конфиге или env `TEST_USER_SCHEME=0`
(workflow var `TEST_USER_SCHEME` — override; пустой/не заданный var конфиг не
перебивает, непустой мусор — fail-closed). `enabled: false` или отсутствие
секции — прежний одиночный сеанс байт-в-байт. Env-override применяется поверх
валидного конфига (пустое значение = «не задано»). Мусор в секции/env —
fail-closed ошибка (`source=config`).

Артефакты схемы: `out/harness2/A|B|C/` (манифест/трасса/скриншоты каждого
сеанса), `out/harness2/scheme-report.json` (сводка: confirmed/unconfirmed/
rationale/findings/demoted/ошибки), `out/test-user-browser-findings.json`
(подтверждённые находки в форме Finding test-user). Начальное задание: CLI
`--task-text`/`--task-file`, env `TEST_USER_TASK`, `out/task.txt` или
`out/issue.json`; без задания схема падает fail-closed.

## Проводка в workflow и вердикт (daily-ready)

- Шаг `Browser scheme task (issue title+body)` (до browser-probe, при
  `browser_steps != 'false'`) запускает `scripts/test_user_task.py`:
  читает учредительное issue issue-токеном (`steps.issue-token`) и пишет
  `out/task.txt` (`# title\n\nbody`, run-сводка вырезана) и
  `out/issue.json` (`{title, body}`). Fail-soft: issue не прочитан/пуст →
  файлов нет, задание пустое, шаг не падает (секреты в лог не попадают).
- Browser-probe получает `TEST_USER_TASK_OPTIONAL=1`: при пустом задании
  схема деградирует — кандидат A (explore) и ассемблер C (verify) идут без
  цели, goal-кандидат B пропускается (`scheme-report.json:
  skipped_candidates`). Без флага пустое задание остаётся fail-closed.
- Шаг `Ingest confirmed browser findings` (после probe) вызывает
  `python scripts/test_user.py ... --ingest-browser-only` (при входе
  workflow `dry_run: true` добавляется `--dry-run`):
  `confirmed` из `out/test-user-browser-findings.json` вливаются в
  `out/test-user-findings.json` и `out/verdict.json` как находки
  `kind: "browser"`, `status: "confirmed"` (считаются в `mismatches`);
  `unconfirmed` игнорируются; битый/отсутствующий файл — прежний путь.
  Если confirmed-находки есть и это не dry-run, перерендеривается полный
  вердикт-комментарий (`render_comment` с merged findings/counts, секция
  «Подтверждено браузером», тем же контекстом dedup/retry из
  `out/test-user-dedup.json`) и публикуется в учредительное issue, если
  такого канонического текста ещё нет (`verdict_comment_exists`): повторный
  прогон с теми же находками комментарий не дублирует; LLM не вызывается.
  Ошибка публикации (нет токена/API) — fail-closed (шаг падает, артефакты
  уже записаны). В `dry_run` — только артефакты, ноль GitHub-записей.
  Основной запуск `test_user.py` также вливает confirmed-находки, если файл
  уже есть в `out/`.
- `browser_steps` — `true` по умолчанию (владелец 2026-12-23): daily-dispatch
  из core (передаёт `browser_steps: "true"`, fah-core#461) и ручной запуск без
  входа выполняют browser-шаги; явный opt-out — `browser_steps: false`.
