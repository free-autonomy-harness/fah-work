# FreeLLMAPI runner smoke (issue #323, llm=freellmapi)

SMOKE-OK

- Provider: `freellmapi` — in-job router (image `ghcr.io/tashfeenahmed/freellmapi`
  v0.16.72, digest-pinned in `.github/workflows/agent.yml`), started by the
  `Start FreeLLMAPI router` step; stopped by `Stop FreeLLMAPI router`.
- Status: success
- Endpoint: router `base_url` output (docker bridge gateway, port 3001); unified
  key from router step outputs (value not recorded here; no secrets in this file).
- Model: `auto` (router-selected, per `scripts/model_chain.freellmapi.json`).

## Evidence (live checks, 2026-12-22 11:24-11:34 UTC)

1. Router pull+health+login: container is up; `GET /api/ping` -> HTTP 200
   `{"status":"ok"}` (image pull and the 180s health loop in the Start step
   completed). The job's unified key (router output, format
   `freellmapi-<48hex>`) exists and authenticates, which only happens after the
   Start step's admin login + api-key fetch succeeded.
2. Auth check: `GET /v1/models` with the unified key -> HTTP 200, model list
   served (`auto`, `fusion`, ...), i.e. router authentication works.
3. End-to-end chat through the router (not auth-only smoke):
   `POST /v1/chat/completions`, model `auto`, prompt
   "Answer in one short sentence: what is an API router?"
   -> HTTP 200 in ~1 s, `finish_reason: stop`, usage 25/31/56 tokens.
   Response (verbatim, complete, adequate):
   "An API router is a mechanism that directs incoming network requests to the
   specific functions or endpoints designed to handle them based on their URL
   path and HTTP method."
   Route reported by the router itself (`_routed_via`): platform `routeway`,
   model `gemma-4-26b-a4b-it-chimerax:free` — the answer came through
   FreeLLMAPI, with the router disclosing its internal route (no silent routing).
4. No fallback: the single chat request went only to the FreeLLMAPI router
   endpoint (`steps.router.outputs.base_url`); no alternative provider route
   was used on the caller side.

Constraints respected:
- Exactly one artifact file: this runbook; no other files changed.
- No secrets / unified key / provider key values included (redacted by design).
