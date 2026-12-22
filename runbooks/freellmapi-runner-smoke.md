# FreeLLMAPI runner smoke (issue #323, llm=freellmapi)

SMOKE-OK

- Provider: `freellmapi` — in-job router (image `ghcr.io/tashfeenahmed/freellmapi` v0.16.72,
  digest-pinned in `.github/workflows/agent.yml`), started by the `Start FreeLLMAPI router` step.
- Endpoint: router `base_url` output (docker bridge gateway, port 3001); unified key taken from
  router step outputs (value not recorded here; no secrets in this file).
- Model: `auto` (router-selected, per `scripts/model_chain.freellmapi.json`).

## Evidence (live checks, 2026-12-22 ~10:57 UTC)

1. Router pull+health: container is up and `GET /api/ping` -> HTTP 200
   (`{"status":"ok"}`), so the image pull and health-loop in the Start step completed.
2. Login/auth: `GET /v1/models` with the unified key -> HTTP 200, model list served
   (`auto`, `fusion`, ...), i.e. router authentication works.
3. End-to-end chat through the router (not auth-only smoke):
   `POST /v1/chat/completions`, model `auto`, prompt
   "Answer in one short sentence: what does a FreeLLMAPI router do?"
   -> HTTP 200 in ~2.0 s, `finish_reason: stop`, response:
   "A FreeLLMAPI router directs incoming prompts to the most available or
   cost-effective free large language model currently online."
   (verbatim router answer, complete)
   Routed via: platform `routeway`, model `gemma-4-26b-a4b-it-darksoul:free`
   (reported by the router in `_routed_via`).
4. No silent fallback: the single chat request went only to the FreeLLMAPI router endpoint;
   no alternative provider route was used and the router reported the route it used.

Constraints respected:
- Exactly one artifact file created: this runbook.
- No secrets / unified key / token values included (redacted by design).
