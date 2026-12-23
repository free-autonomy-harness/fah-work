# FreeLLMAPI runner smoke (issue #323, llm=freellmapi)

SMOKE-OK

- Provider: `freellmapi` — in-job OpenAI-compatible router.
- Status: success
- Router: image `ghcr.io/tashfeenahmed/freellmapi:v0.16.72`
  (digest-pinned in `.github/workflows/agent.yml`), started by the
  `Start FreeLLMAPI router` step (local bridge gateway, port 3001); here
  base_url resolved to `172.17.0.1:3001/v1` (`HERMES_BASE_URL`). Stopped
  by `Stop FreeLLMAPI router`.
- Unified key: from env `FREELLMAPI_KEY` (router step output; format
  `freellmapi-<48hex>`, length 59). Value NOT recorded here; no secrets in this file.
- Model: `auto` (router-selected, per `scripts/model_chain.freellmapi.json`).

## Evidence (live check in the job, 2026-12-22 ~12:03 UTC)

1. Router pull+health+login: container up; `GET /api/ping` -> HTTP 200
   `{"status":"ok"}`. Pull + 180s health loop in the Start step completed;
   the unified key authenticates, which only happens after the Start step's
   admin login + api-key fetch succeeded.
2. Auth: `GET /v1/models` with the unified key -> HTTP 200, 368 models
   served (`auto`, `fusion`, ...), i.e. router authentication works.
3. End-to-end chat through the router (not auth-only):
   `POST /v1/chat/completions`, model `auto`, prompt
   "Answer in one short sentence: what is an API router?"
   -> HTTP 200 in ~2.9 s, `finish_reason: stop`,
   usage prompt=25 / completion=30 / total=55.
   Response (verbatim, complete, adequate, one sentence):
   "An API router is a mechanism that directs incoming HTTP requests to the
   specific functions or code handlers responsible for processing them based
   on their URL and method."
   Route reported by the router itself (`_routed_via`): platform `routeway`,
   model `gemma-4-26b-a4b-it-meromero:free` — the answer came through
   FreeLLMAPI, with the router disclosing its internal route (no silent routing).
4. No fallback: the single chat request went only to the FreeLLMAPI router
   endpoint (`HERMES_BASE_URL` / `steps.router.outputs.base_url`); no
   alternative provider route was used on the caller side.

Constraints respected:
- Exactly one artifact file: this runbook; no other files changed.
- No secrets / unified key / provider key values included (redacted by design).
