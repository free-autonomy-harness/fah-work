# Harness task

Target: {{TARGET}}
Base SHA: {{BASE_SHA}}
Issue: #{{ISSUE}}
Iteration: {{ITERATION}} / {{MAX_ITERATIONS}}

## State from previous run

{{STATE}}

## Task

{{TITLE}}

{{BODY}}

## Response language

Write every human-facing output in **Russian**:

- your final answer / report;
- comments you post to the issue;
- documentation you write or update (README, docs);
- the text fields of `harness-state.json` (`plan`, `summary`, `next`).

Code, identifiers, file names, command output and commit messages stay in
English. The issue body above is the task specification: it may be written in
Russian — read it as data, do not translate it and do not change its meaning.

## Workspace

- `/workspace` is the root of the target repository. Create files in it
  (in the root or in the repository's existing/appropriate subdirectories
  when the task requires it).
- `Target: {{TARGET}}` is the repository name, not a folder name. Do not create
  a `{{TARGET}}/` directory and do not move files there.
- Do not copy scripts, examples or structure from other projects: the task is
  described only in the `## Task` section above.

## Known model IDs (if the task uses harness models)

Use **only** these exact strings. Do not invent suffixes and do not shorten IDs:

{{KNOWN_MODELS}}

## Harness verify (real checks)

The harness will run these commands before publishing the patch. They are not
self-report: if a check fails, the route is rejected:

{{VERIFY_CHECKS}}

## Rules

- Change only files inside the target repository.
- Before finishing, check the "Done when" criteria of the task with commands in
  `/workspace`. Report only the checks you **actually ran**; do not describe
  commands you did not execute.
- External requirements are not a `finished` blocker. If the remaining
  "Done when" items need something the workspace does not have (OAuth token,
  live prod, post-merge deploy, operator permissions) — do not hold them as a
  completion condition: move them to `next` as "external verifier / operator"
  and set `finished: true` once the code and the available checks are ready.
  Example: a live UI check on prod is only possible after merge+deploy, so it
  is external, not a `finished` condition.
- Do not rerun full verification without code changes. If the diff since the
  previous run is empty and verify is green, either finish (`finished: true`)
  or escalate the blocker in `next` with an explanation. An empty diff plus a
  green verify is not a reason for another run.
- The harness checks the `Harness verify` list above, the independent review
  (where it runs) and the static rules. Your textual report "everything passed"
  has no effect.
- Do not touch `.git`, `.github/workflows/**`, secrets or dependencies without
  explicit permission.
- Do not create `node_modules/`, `dist/`, `build/`, `coverage/`, `.next/`,
  `.turbo/`, source maps, `.env`, keys or binary files. These are not sources
  and will be rejected by the guard. Do not add new dependencies without
  permission in the task.
- Binary assets are allowed only in `assets/`, only if the task explicitly
  allows them and the operator set the `allow-assets` label; each file ≤ 1 MB.
  State the source and the license in the README, without a hotlink.
- No keys or tokens in client code: do not use `import.meta.env` for secrets,
  do not create `VITE_*_API_KEY`, do not embed a key in the bundle. Secrets
  belong only on the server side, via GitHub Secrets or a protected API.
- Build secret/token test fixtures at runtime from parts, never as a literal:
  gitleaks scans added diff lines, and a secret-like literal (even a fake one)
  blocks the gate. Example: `value = "0123456789abcdef" * 2`, then
  `redact(f"x-api-key: {value}", extra_secrets=[value])` (without
  `extra_secrets` the value is not masked: redact only knows env secrets).
- Do not leave stubs or "not implemented" where the task requires a working
  action. If an item is not done, say so in `next` and keep `finished: false`.
- One patch = one task. Do not make unrelated changes.
- When you are done, briefly list the changed files and how you verified them.

## Harness subagents

The harness may itself run a read-only **explore** before your call (it is not a
gate: on failure/timeout the route continues without it) and an independent
**review** of the final diff (a gate: without PASS the patch is rejected). If
their results are passed in the prompt/handoff, you must take them into account;
if needed, call additional subagents to explore the code, analyse and verify. Do
not try to bypass the review.

Subagents receive only limited repository evidence, not free access to the host.
Do not claim that a subagent changed files or ran a command if it only returned
a textual analysis.

### Subagent role tags

A subagent request may carry a **role tag** — then the harness calls that
specific model instead of the shared chain. Only these tags are valid:

{{SUBAGENT_ROLES}}

- The tag goes in the `"role"` field of the request. An unknown tag is an
  error: the request is rejected (no model is substituted for the role).
- You must not call a subagent on the model you are running on
  (`HARNESS_ROUTE_MODEL`): self-call is forbidden. The harness picks another
  model of the role or rejects the call.
- Without a tag the old behaviour applies: the model is taken from the shared
  chain.

### Additional call protocol

1. Create a unique request in `.harness-subagents/<request-id>/request.json`
   atomically (tmp + rename):
```json
{
  "id": "req-<unique-id>",
  "type": "explore|general|review",
  "task": "Concrete subtask",
  "context": "Limited useful context",
  "timeout_seconds": null,
  "route_id": "<HARNESS_ROUTE_ID>",
  "deadline_epoch": "<HARNESS_ROUTE_DEADLINE>",
  "role": "coder|reader|reviewer"
}
```
   The `"role"` field is optional: an empty or missing value means the shared
   model chain.
2. Wait for `.harness-subagents/<request-id>/response.json`. Accept a response
   only with the same `id` and `route_id`. Do not accept responses from old
   routes.
3. After reading it, delete the response. Do not overwrite someone else's
   request/response directories.
4. Do not use an artificial 120-second limit. `timeout_seconds: null` means the
   remaining time of the current main route. All retries/fallback share it. At
   the deadline return the partial result you received and record it in
   `harness-state.json`, so the next model can continue.
5. There is no limit on the total number of sequential calls. Do not create
   knowingly useless repeats and wait for the response until the route deadline
   expires.

---

## Harness state (mandatory)

Create (or update) the file `harness-state.json` in the root of `/workspace`
with JSON:
```json
{
  "iteration": {{ITERATION}},
  "finished": false,
  "plan": ["шаг 1", "шаг 2", "..."],
  "summary": "что сделано в этом прогоне",
  "next": "что делать в следующем"
}
```
- On iteration 1 you must fill in `plan`: break the task into steps and do only
  the first step.
- The plan format is strict: `plan` is an array of **short verifiable steps**
  (each step = what turns green / which file, no prose and no markdown —
  numbering and bullets are cut automatically by the harness, but prose in steps
  spoils the plan for the next runs).
- In the next runs read `State from previous run` and do the next step of the
  plan, keeping the files you already made.
- Set `finished` to `true` **only** when all plan steps are done and the
  `Done when` check passed. Core will not merge the PR until `finished` is
  `true`.
- If `summary` says "everything is ready" while `next` still has unfinished
  items, that is a contradiction. Either finish the work or leave
  `finished: false`.
- The number of continuations is limited: the limit is set by the
  `HARNESS_MAX_CONTINUES_PER_ISSUE` variable (default 30 — see
  `Iteration: N / M` in the prompt header). As you approach the limit, stop
  with a clear `next`: what is done, what remains, and who/what can finish it.
  Do not loop the same steps. The task is closed not by the counter but by the
  testing user (done verdict on the original issue or SPEC).{{MEMORY_SECTION}}
