#!/usr/bin/env python3
"""Select a work/agent run suitable for lesson extraction (P1 auto-chain).

Usage modes:
- --run-id <id>: validate explicit run (must be completed+success and have the
  requested artifact). Used by manual workflow_dispatch.
- no --run-id: list recent agent.yml runs and pick the latest successful one
  that has the requested artifact ("harness-output" / digest+harness2 out).

Outputs a small JSON summary to stdout (and optionally --out). Fails closed with
a clear message when no suitable run is found. Never prints secrets.

Network: GitHub REST API only, authenticated via GH_TOKEN env.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:  # imported as ``scripts.select_lesson_run`` from the repo root
    from scripts.json_bounds import loads_bounded
    from scripts.redact import redact
except ImportError:  # pragma: no cover - direct script execution
    from json_bounds import loads_bounded
    from redact import redact

GITHUB_API = "https://api.github.com"
USER_AGENT = "free-autonomy-harness"
DEFAULT_WORKFLOW = "agent.yml"
DEFAULT_ARTIFACT = "harness-output"
# Лимит чтения JSON-ответа GitHub API (как RESPONSE_READ_LIMIT в provider_smoke).
RESPONSE_READ_LIMIT = 262_144


def _effective_port(parts: urllib.parse.SplitResult) -> int | None:
    if parts.port is not None:
        return parts.port
    if parts.scheme == "https":
        return 443
    if parts.scheme == "http":
        return 80
    return None


def _same_origin(url_a: str, url_b: str) -> bool:
    a = urllib.parse.urlsplit(url_a)
    b = urllib.parse.urlsplit(url_b)
    return (a.scheme.lower(), (a.hostname or "").lower(), _effective_port(a)) == (
        b.scheme.lower(),
        (b.hostname or "").lower(),
        _effective_port(b),
    )


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Не следовать cross-origin редиректам: Bearer не уходит на чужой хост.

    urllib по умолчанию переносит Authorization на новый URL при 302.
    Возврат None превращает cross-origin редирект в HTTPError (fail-closed).
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _same_origin(req.full_url, newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_GITHUB_OPENER = urllib.request.build_opener(_SameOriginRedirectHandler)


def _open_github(req: urllib.request.Request, timeout: int):
    """Opener для GitHub API; тесты могут патчить эту точку."""
    return _GITHUB_OPENER.open(req, timeout=timeout)


def _read_limited(resp, limit: int = RESPONSE_READ_LIMIT) -> bytes:
    return resp.read(limit)


class SelectionError(RuntimeError):
    """No suitable run found (fail-closed)."""


class GitHubAPI:
    def __init__(self, token: str, api: str = GITHUB_API) -> None:
        self.token = token
        self.api = api.rstrip("/")

    def get_json(self, path: str) -> Any:
        req = urllib.request.Request(
            f"{self.api}{path}",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "User-Agent": USER_AGENT,
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        try:
            with _open_github(req, timeout=30) as resp:
                raw = _read_limited(resp)
            try:
                return loads_bounded(
                    raw.decode("utf-8"), max_chars=RESPONSE_READ_LIMIT
                )
            except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                raise SelectionError(
                    f"GitHub API GET {path} returned invalid JSON ({type(exc).__name__})"
                ) from None
        except urllib.error.HTTPError as exc:
            # Тело ответа GitHub внешнее (может отражать untrusted-данные или
            # значение токена) — в сообщение только через redact().
            # redact ДО усечения: секрет на границе 300-го символа не должен
            # оставить сырой префикс в сообщении.
            body = redact(exc.read().decode("utf-8", "replace"))[:300]
            raise SelectionError(
                f"GitHub API GET {path} failed: HTTP {exc.code}: {body}"
            ) from exc

    def get_run(self, repo: str, run_id: int) -> dict[str, Any]:
        data = self.get_json(f"/repos/{repo}/actions/runs/{run_id}")
        if not isinstance(data, dict):
            raise SelectionError(f"unexpected run payload for {run_id}")
        return data

    def list_workflow_runs(
        self,
        repo: str,
        workflow: str,
        *,
        per_page: int = 20,
        max_pages: int = 10,
    ) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            path = (
                f"/repos/{repo}/actions/workflows/{workflow}/runs"
                f"?status=success&per_page={per_page}&page={page}"
            )
            data = self.get_json(path)
            batch = (data or {}).get("workflow_runs")
            if not isinstance(batch, list):
                raise SelectionError("unexpected workflow runs payload")
            page_runs = [r for r in batch if isinstance(r, dict)]
            runs.extend(page_runs)
            if len(batch) < per_page:
                break
        return runs

    def list_artifacts(
        self, repo: str, run_id: int, *, per_page: int = 100, max_pages: int = 10
    ) -> list[dict[str, Any]]:
        artifacts: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            data = self.get_json(
                f"/repos/{repo}/actions/runs/{run_id}/artifacts"
                f"?per_page={per_page}&page={page}"
            )
            batch = (data or {}).get("artifacts")
            if not isinstance(batch, list):
                raise SelectionError(f"unexpected artifacts payload for run {run_id}")
            page_items = [a for a in batch if isinstance(a, dict)]
            artifacts.extend(page_items)
            if len(batch) < per_page:
                break
        return artifacts


def has_named_artifact(artifacts: list[dict[str, Any]], name: str) -> bool:
    for art in artifacts:
        if str(art.get("name") or "") == name:
            # Treat expired artifacts as absent.
            if art.get("expired") is True:
                continue
            return True
    return False


def _run_conclusion(run: dict[str, Any]) -> str:
    return str(run.get("conclusion") or "")


def _run_status(run: dict[str, Any]) -> str:
    return str(run.get("status") or "")


def _run_workflow_path(run: dict[str, Any]) -> str:
    return str(run.get("path") or "")


def _workflow_matches(run: dict[str, Any], workflow: str) -> bool:
    path = _run_workflow_path(run)
    if not path:
        return False
    expected = workflow.strip()
    if not expected:
        return False
    return (
        path == expected
        or path.endswith(f"/{expected}")
        or path == f".github/workflows/{expected}"
    )


def validate_run(
    gh: GitHubAPI,
    repo: str,
    run_id: int,
    artifact_name: str,
    *,
    workflow: str = DEFAULT_WORKFLOW,
) -> dict[str, Any]:
    run = gh.get_run(repo, run_id)
    if not _workflow_matches(run, workflow):
        raise SelectionError(
            f"run {run_id} belongs to workflow {_run_workflow_path(run)!r}, "
            f"expected {workflow!r}; refusing to extract"
        )
    status = _run_status(run)
    conclusion = _run_conclusion(run)
    if status != "completed":
        raise SelectionError(
            f"run {run_id} is not completed (status={status!r}); refusing to extract"
        )
    if conclusion != "success":
        raise SelectionError(
            f"run {run_id} is not successful (conclusion={conclusion!r}); refusing to extract"
        )
    artifacts = gh.list_artifacts(repo, run_id)
    if not has_named_artifact(artifacts, artifact_name):
        names = sorted({str(a.get("name") or "") for a in artifacts})
        raise SelectionError(
            f"run {run_id} has no usable artifact {artifact_name!r}; "
            f"available={names!r}; refusing to extract"
        )
    return {
        "run_id": int(run.get("id") or run_id),
        "workflow_id": run.get("workflow_id"),
        "html_url": run.get("html_url"),
        "head_sha": run.get("head_sha"),
        "status": status,
        "conclusion": conclusion,
        "artifact_name": artifact_name,
        "artifact_found": True,
        "source": "explicit",
    }


def select_latest_successful(
    gh: GitHubAPI, repo: str, workflow: str, artifact_name: str
) -> dict[str, Any]:
    runs = gh.list_workflow_runs(repo, workflow)
    if not runs:
        raise SelectionError(
            f"no successful runs found for workflow {workflow!r} in {repo}"
        )
    for run in runs:
        rid = run.get("id")
        if not isinstance(rid, int):
            continue
        artifacts = gh.list_artifacts(repo, rid)
        if has_named_artifact(artifacts, artifact_name):
            status = _run_status(run)
            conclusion = _run_conclusion(run)
            if status != "completed":
                raise SelectionError(
                    f"run {rid} is not completed (status={status!r}); refusing to extract"
                )
            if conclusion != "success":
                raise SelectionError(
                    f"run {rid} is not successful (conclusion={conclusion!r}); refusing to extract"
                )
            return {
                "run_id": rid,
                "workflow_id": run.get("workflow_id"),
                "html_url": run.get("html_url"),
                "head_sha": run.get("head_sha"),
                "status": status,
                "conclusion": conclusion,
                "artifact_name": artifact_name,
                "artifact_found": True,
                "source": "latest-success",
            }
    raise SelectionError(
        f"no successful {workflow!r} run with usable artifact {artifact_name!r} found in {repo}"
    )


def select_run(
    *,
    repo: str,
    workflow: str = DEFAULT_WORKFLOW,
    artifact_name: str = DEFAULT_ARTIFACT,
    run_id: int | None = None,
    token: str,
) -> dict[str, Any]:
    gh = GitHubAPI(token)
    if run_id is not None:
        return validate_run(gh, repo, run_id, artifact_name, workflow=workflow)
    return select_latest_successful(gh, repo, workflow, artifact_name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/repo of the work repo")
    parser.add_argument("--workflow", default=DEFAULT_WORKFLOW)
    parser.add_argument("--artifact", default=DEFAULT_ARTIFACT)
    parser.add_argument("--run-id", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    token = os.environ.get("GH_TOKEN", "").strip()
    if not token:
        raise SelectionError("GH_TOKEN is required")

    report = select_run(
        repo=args.repo,
        workflow=args.workflow,
        artifact_name=args.artifact,
        run_id=args.run_id,
        token=token,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SelectionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
