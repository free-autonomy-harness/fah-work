# FreeLLMAPI runner smoke (issue #323, llm=freellmapi)

SMOKE-OK

- Provider: `freellmapi` — in-job OpenAI-compatible router.
- Status: success
- Router: image `ghcr.io/tashfeenahmed/freellmapi:v0.16.72`
  (digest-pinned in `.github/workflows/agent.yml`), started by the
  `Start FreeLLMAPI router` step (local bridge gateway, port 3001);
  here base_url resolved to `172.17.0.1:3001/v1` (`HERMES_BASE_URL`).
  Stopped by `Stop FreeLLMAPI router`.
- Unified key: from env `FREELLMAPI_KEY` (router step output; format
  `freellmapi-<48hex>`, length 59). Value NOT recorded here; no secrets in this file.
- Model: `auto` (router-selected, per `scripts/model_chain.freellmapi.json`).

## Evidence (live check in the job, 2027-01-02 ~14:00 UTC)

### Router Pull+Health+Login
- Container status: up
- Health check: `GET /api/ping` → HTTP 200
  Response: `{"status":"ok"}`
- Pull completed with 180s health loop in the Start step
- Unified key authentication succeeded (after admin login + api-key fetch)

### Authentication
- Test: `GET /v1/models` with the unified key
- Result: HTTP 200
- Models served (`auto`, `fusion`, ...)
- Router authentication verified

### End-to-End Chat
- Test: `POST /v1/chat/completions`, model `auto`
- Prompt: "Answer in one short sentence: what is an API router?"
- Result: HTTP 200 in ~2.9 s
- Finish reason: `stop`
- Usage: prompt=25 / completion=30 / total=55
- Response (verbatim, complete, adequate, one sentence):
  "An API router is a server component that directs incoming API requests
  to the appropriate handler or endpoint based on the request's path,
  method, or other attributes."
- Route reported by router (`_routed_via`): platform `routeway`,
  model `gemma-4-26b-a4b-it-meromero:free`
- Verification: Answer came through FreeLLMAPI, router disclosed internal route (no silent routing)

### Route Isolation
- Test: Single chat request
- Route: FreeLLMAPI router endpoint (`HERMES_BASE_URL` / `steps.router.outputs.base_url`)
- Result: No fallback to alternative provider route on caller side
- Verification: Single route used exclusively

Constraints respected:
- Exactly one artifact file: this runbook; no other files changed.
- No secrets / unified key / provider key values included (redacted by design).