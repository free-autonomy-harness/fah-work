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
  (`model_stop` / `max_steps_reached` / `error`), `ok`, `error`,
  `actions_seen`, allowlists.

## Безопасность

- Allowlist действий: `click`, `scroll`, `back`, `stop`, `goto` (read-only
  навигация). Неизвестное действие → fail-closed, без попытки исполнения.
- Target allowlist: только `https://`-префиксы fain Pages; `goto` на чужой URL
  и переход после `click` вне списка → fail-closed, сессия останавливается.
- Credential/destructive селекторы (`password`, `payment`, `token`, …)
  блокируются по подсказке, до исполнения.
- Cookies/localStorage/заголовки не читаются; URL в артефактах без
  query/fragment; весь текст артефактов через `redact()`.
- Тесты — на мок-драйвере (`tests/test_test_user_browser.py`), без Chrome;
  production-адаптер — Playwright (уже в workflow), без него fail-closed.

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
