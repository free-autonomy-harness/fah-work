#!/usr/bin/env python3
"""Harness² work-side primitives: two candidates + assembler.

Container-free building blocks used by ``run_chain.py`` when the Harness²
loop is enabled:

  * ``read_config``/``parse_config`` -- validate the Harness² config
    (exactly two candidates ``A``/``B``, distinct routes and strategies);
  * ``resolve_models`` -- resolve routes against the model chain and enforce
    distinct candidate models and a distinct assembler model;
  * ``parse_decision`` -- read the assembler ``DECISION`` strictly as data;
  * ``rank_candidates``/``decide`` -- deterministic fallback ranking
    (verify pass > fail, attempts ascending, patch size ascending, name);
  * ``write_run_dir`` -- write the run directory consumed by fah-shell
    ``scripts/candidate_report.py`` (schema documented there).

Wiring into ``run_chain.py``/``agent.yml`` is intentionally NOT part of this
module yet: those files are held by open PRs (#28/#53/#55/#59/#65).

TODO(t122-wire) run_chain.py, imports (~L38): import harness2.
TODO(t122-wire) run_chain.py, argparse (~L1685): add --harness2-config and
    --candidate-report (env defaults HARNESS2_CONFIG / HARNESS2_CANDIDATE_REPORT).
TODO(t122-wire) run_chain.py, after available_routes is computed (~L1764):
    branch to run_harness2(...) before the ordinary route loop.
TODO(t122-wire) agent.yml, "Run Hermes model chain" env (~L286): pass
    HARNESS2_CONFIG and HARNESS2_CANDIDATE_REPORT from repo variables.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.redact import redact  # noqa: E402

SCHEMA = "harness2-work/v1"
REPORT_SCHEMA = "harness2-candidate-report/v1"
CANDIDATE_NAMES = ("A", "B")
DECISIONS = ("A", "B", "MERGED", "REWRITTEN")
VERDICTS = ("pass", "fail")
ASSEMBLER_DIR = "assembler"
META_FILE = "meta.json"
PATCH_FILE = "patch.diff"
DECISION_FILE = "decision.md"

# DECISION is a data marker at the start of a line; only the first token is
# the decision. The regex is deliberately identical to candidate_report.py so
# run_chain and the report can never disagree about what a DECISION line is.
DECISION_RE = re.compile(r"^[ \t]*DECISION[ \t]*:[ \t]*(\S+)")

# Strategy -> prompt suffix. The taxonomy belongs to the plan (T122/T123);
# an unknown strategy is rejected instead of silently behaving like "direct".
STRATEGY_PROMPTS: dict[str, str] = {
    "direct": "",
    "self-review": (
        "\n\n## Strategy: self-review\n"
        "After you finish the implementation, re-read your own diff as a strict "
        "reviewer, fix what you find, and only then finalize. Do not claim checks "
        "you did not run."
    ),
    "plan-then-code": (
        "\n\n## Strategy: plan-then-code\n"
        "Before editing, write a short plan (files, changes, checks) and follow "
        "it. Keep the plan in harness-state.json, not in the final answer."
    ),
}


class Harness2Error(RuntimeError):
    """Fail-closed Harness² input error; the CLI turns it into exit code 2."""

    exit_code = 2


def _non_empty_str(mapping: dict, key: str, where: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise Harness2Error(f"{where}: '{key}' must be a non-empty string")
    return value.strip()


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class CandidateSpec:
    name: str
    route: str
    strategy: str
    model: str = ""


@dataclass(frozen=True)
class AssemblerSpec:
    route: str
    strategy: str
    model: str = ""


@dataclass(frozen=True)
class Harness2Config:
    candidates: tuple[CandidateSpec, ...]
    assembler: AssemblerSpec


def parse_config(document: Any) -> Harness2Config:
    """Validate a Harness² config document (fail closed)."""
    if not isinstance(document, dict):
        raise Harness2Error("harness2 config must be a JSON object")
    schema = document.get("schema")
    if schema is not None and schema != SCHEMA:
        raise Harness2Error(
            f"harness2 config: schema must be {SCHEMA!r}, got {schema!r}"
        )

    raw_candidates = document.get("candidates")
    if not isinstance(raw_candidates, list):
        raise Harness2Error("harness2 config: 'candidates' must be a list")
    if len(raw_candidates) != 2:
        raise Harness2Error(
            f"harness2 config: exactly 2 candidates required, got {len(raw_candidates)}"
        )
    specs: list[CandidateSpec] = []
    for item in raw_candidates:
        if not isinstance(item, dict):
            raise Harness2Error("harness2 config: each candidate must be an object")
        name = item.get("name")
        if name not in CANDIDATE_NAMES:
            raise Harness2Error(
                f"harness2 config: candidate name must be one of {CANDIDATE_NAMES}, "
                f"got {name!r}"
            )
        strategy = _non_empty_str(item, "strategy", "candidate")
        if strategy not in STRATEGY_PROMPTS:
            raise Harness2Error(
                f"harness2 config: unknown candidate strategy {strategy!r}; "
                f"allowed: {sorted(STRATEGY_PROMPTS)}"
            )
        specs.append(
            CandidateSpec(
                name=name,
                route=_non_empty_str(item, "route", "candidate"),
                strategy=strategy,
            )
        )
    if len({spec.name for spec in specs}) != 2:
        raise Harness2Error("harness2 config: candidate names must be unique (A and B)")
    specs.sort(key=lambda spec: spec.name)
    if specs[0].route == specs[1].route:
        raise Harness2Error("harness2 config: candidates must use different routes")
    if specs[0].strategy == specs[1].strategy:
        raise Harness2Error("harness2 config: candidates must use different strategies")

    raw_assembler = document.get("assembler")
    if not isinstance(raw_assembler, dict):
        raise Harness2Error("harness2 config: 'assembler' must be an object")
    assembler = AssemblerSpec(
        route=_non_empty_str(raw_assembler, "route", "assembler"),
        strategy=_non_empty_str(raw_assembler, "strategy", "assembler"),
    )
    if assembler.route in {spec.route for spec in specs}:
        raise Harness2Error(
            "harness2 config: assembler route must differ from both candidates"
        )
    return Harness2Config(candidates=tuple(specs), assembler=assembler)


def _read_config_text(path: Path) -> str:
    """Read a config file as UTF-8; every read failure is a Harness2Error."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise Harness2Error(
            f"cannot read harness2 config {path}: config is not valid UTF-8 ({exc})"
        ) from exc
    except OSError as exc:
        raise Harness2Error(f"cannot read harness2 config {path}: {exc}") from exc


def read_config(value: str | Path) -> Harness2Config:
    """Read a config from a path, or parse inline JSON.

    ``HARNESS2_CONFIG`` may be either a repository variable with the JSON
    document or a path to a checked-in file; both forms go through the same
    validation.
    """
    if isinstance(value, Path):
        text = _read_config_text(value)
    else:
        raw = str(value).strip()
        if not raw:
            raise Harness2Error("harness2 config is empty")
        if raw.startswith(("{", "[")):
            text = raw
        else:
            path = Path(raw)
            if not path.is_file():
                raise Harness2Error(
                    f"harness2 config is neither inline JSON nor an existing file: {raw!r}"
                )
            text = _read_config_text(path)
    try:
        document = json.loads(text)
    except ValueError as exc:
        # JSONDecodeError is a ValueError, but not the only one json.loads can
        # raise: an integer literal above sys.get_int_max_str_digits() raises a
        # plain ValueError. Both mean the config is invalid -> fail closed.
        raise Harness2Error(f"invalid harness2 config JSON: {exc}") from exc
    return parse_config(document)


def resolve_models(
    config: Harness2Config, chain: Sequence[dict[str, Any]]
) -> Harness2Config:
    """Resolve candidate/assembler routes against the chain (fail closed).

    Enforces the identity rules of candidate_report: the two candidates must
    end up with different models and the assembler must not share a model with
    either candidate. "Smarter assembler" is an operator choice, not something
    this code can validate.
    """
    routes: dict[str, dict[str, Any]] = {}
    for route in chain:
        if isinstance(route, dict) and isinstance(route.get("name"), str):
            routes[route["name"]] = route

    def model_of(route_name: str) -> str:
        route = routes.get(route_name)
        if route is None:
            raise Harness2Error(
                f"harness2 config: route not found in chain: {route_name}"
            )
        model = route.get("model")
        if not isinstance(model, str) or not model.strip():
            raise Harness2Error(
                f"harness2 config: route {route_name} has no non-empty model"
            )
        return model.strip()

    candidates = tuple(
        replace(spec, model=model_of(spec.route)) for spec in config.candidates
    )
    if candidates[0].model == candidates[1].model:
        raise Harness2Error(
            "harness2 config: candidates must resolve to different models"
        )
    assembler = replace(config.assembler, model=model_of(config.assembler.route))
    if assembler.model in {spec.model for spec in candidates}:
        raise Harness2Error(
            "harness2 config: assembler model must differ from both candidate models"
        )
    return Harness2Config(candidates=candidates, assembler=assembler)


def strategy_prompt(strategy: str) -> str:
    """Prompt suffix for a candidate strategy; unknown strategies fail closed."""
    try:
        return STRATEGY_PROMPTS[strategy]
    except KeyError as exc:
        raise Harness2Error(
            f"unknown candidate strategy {strategy!r}; allowed: {sorted(STRATEGY_PROMPTS)}"
        ) from exc


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class CandidateResult:
    name: str
    model: str
    strategy: str
    patch: bytes
    verify_verdict: str = "fail"
    attempts: int = 1


@dataclass(frozen=True)
class AssemblerResult:
    text: str = ""
    model: str | None = None
    strategy: str | None = None
    patch: bytes = b""


def validate_results(results: Sequence[CandidateResult]) -> list[CandidateResult]:
    """Validate exactly two candidate results; returns them ordered A, B."""
    if len(results) != 2:
        raise Harness2Error(
            f"expected exactly 2 candidate results, got {len(results)}"
        )
    by_name: dict[str, CandidateResult] = {}
    for result in results:
        if result.name not in CANDIDATE_NAMES:
            raise Harness2Error(
                f"candidate name must be one of {CANDIDATE_NAMES}, got {result.name!r}"
            )
        if result.name in by_name:
            raise Harness2Error(f"duplicate candidate result: {result.name}")
        by_name[result.name] = result
    if set(by_name) != set(CANDIDATE_NAMES):
        raise Harness2Error(
            "candidate results must be exactly A and B, got: "
            + ", ".join(sorted(by_name))
        )
    ordered = [by_name[name] for name in CANDIDATE_NAMES]
    for result in ordered:
        if not isinstance(result.model, str) or not result.model.strip():
            raise Harness2Error(f"candidate {result.name}: model must be non-empty")
        if not isinstance(result.strategy, str) or not result.strategy.strip():
            raise Harness2Error(f"candidate {result.name}: strategy must be non-empty")
        if result.verify_verdict not in VERDICTS:
            raise Harness2Error(
                f"candidate {result.name}: verify verdict must be one of {VERDICTS}"
            )
        if (
            isinstance(result.attempts, bool)
            or not isinstance(result.attempts, int)
            or result.attempts < 0
        ):
            raise Harness2Error(
                f"candidate {result.name}: attempts must be a non-negative integer"
            )
        if not isinstance(result.patch, (bytes, bytearray)) or not result.patch.strip():
            raise Harness2Error(f"candidate {result.name}: empty patch")
    # Compare normalized values: candidate_report reads meta.json through
    # _non_empty_str (strip), so "model-a " / "model-a" would pass here and
    # then make the report reject the written run dir with exit 2.
    if ordered[0].model.strip() == ordered[1].model.strip():
        raise Harness2Error("candidates must use different models")
    if ordered[0].strategy.strip() == ordered[1].strategy.strip():
        raise Harness2Error("candidates must use different strategies")
    return ordered


@dataclass(frozen=True)
class DecisionParse:
    decision: str | None
    raw: str | None
    rationale: str
    notes: tuple[str, ...]


def parse_decision(text: str) -> DecisionParse:
    """Parse ``DECISION: ...`` as data; never interpret it as an instruction.

    Mirrors candidate_report.py: only the first token of a DECISION line is
    the decision, conflicting lines invalidate it, and everything else is
    rationale kept verbatim.
    """
    lines = text.splitlines()
    matches = [
        (index, line, match.group(1))
        for index, line in enumerate(lines)
        if (match := DECISION_RE.match(line))
    ]
    tokens = {token for _, _, token in matches}
    notes: list[str] = []
    decision = next(iter(tokens)) if len(tokens) == 1 else None
    if len(tokens) > 1:
        notes.append("conflicting DECISION lines")
    elif not matches and text.strip():
        notes.append("no DECISION line")
    if decision is not None and decision not in DECISIONS:
        notes.append(f"unsupported DECISION value: {decision}")
        decision = None
    matched_indexes = {index for index, _, _ in matches}
    rationale = "\n".join(
        line for index, line in enumerate(lines) if index not in matched_indexes
    ).strip()
    return DecisionParse(
        decision=decision,
        raw=matches[0][1] if matches else None,
        rationale=rationale,
        notes=tuple(notes),
    )


def rank_candidates(results: Sequence[CandidateResult]) -> list[dict[str, Any]]:
    """Deterministic fallback order: verify pass > fail, attempts, size, name."""
    ordered = validate_results(results)

    def sort_key(result: CandidateResult) -> tuple:
        return (
            0 if result.verify_verdict == "pass" else 1,
            result.attempts,
            len(result.patch),
            result.name,
        )

    ranking: list[dict[str, Any]] = []
    for rank, result in enumerate(sorted(ordered, key=sort_key), start=1):
        ranking.append(
            {
                "rank": rank,
                "name": result.name,
                "verify": result.verify_verdict,
                "attempts": result.attempts,
                "patch_bytes": len(result.patch),
            }
        )
    return ranking


@dataclass(frozen=True)
class AssemblyDecision:
    decision: str
    source: str  # "assembler" | "fallback"
    final_patch_source: str  # "A" | "B" | "assembler"
    fallback_decision: str | None
    notes: tuple[str, ...] = ()


def decide(
    results: Sequence[CandidateResult], assembler: AssemblerResult | None = None
) -> AssemblyDecision:
    """Effective decision: a valid assembler verdict, else deterministic rank.

    An assembler patch is only accepted for MERGED/REWRITTEN; for A|B it must
    be absent/empty. Malformed assembler output falls back to the ranking;
    invalid assembler provenance (a model collision or a blank model/strategy)
    still fails closed with ``Harness2Error``.
    """
    ordered = validate_results(results)
    ranking = rank_candidates(ordered)
    fallback = ranking[0]["name"]
    notes: list[str] = []
    if assembler is not None:
        if not isinstance(assembler.text, str):
            raise Harness2Error("assembler text must be a string")
        if not isinstance(assembler.patch, (bytes, bytearray)):
            raise Harness2Error("assembler patch must be bytes")
        if assembler.model is not None:
            if not isinstance(assembler.model, str) or not assembler.model.strip():
                raise Harness2Error(
                    "assembler model must be a non-empty string when present"
                )
            if assembler.model.strip() in {
                result.model.strip() for result in ordered
            }:
                raise Harness2Error(
                    "assembler model must differ from both candidate models"
                )
        if assembler.strategy is not None:
            if not isinstance(assembler.strategy, str) or not assembler.strategy.strip():
                raise Harness2Error(
                    "assembler strategy must be a non-empty string when present"
                )
        parsed = parse_decision(assembler.text)
        notes.extend(parsed.notes)
        if parsed.decision in ("A", "B"):
            if assembler.patch.strip():
                notes.append("assembler patch must be empty for DECISION A|B")
            else:
                return AssemblyDecision(
                    decision=parsed.decision,
                    source="assembler",
                    final_patch_source=parsed.decision,
                    fallback_decision=None,
                    notes=tuple(notes),
                )
        elif parsed.decision in ("MERGED", "REWRITTEN"):
            if not assembler.patch.strip():
                notes.append(
                    f"DECISION {parsed.decision} requires a non-empty assembler patch"
                )
            else:
                return AssemblyDecision(
                    decision=parsed.decision,
                    source="assembler",
                    final_patch_source="assembler",
                    fallback_decision=None,
                    notes=tuple(notes),
                )
    return AssemblyDecision(
        decision=fallback,
        source="fallback",
        final_patch_source=fallback,
        fallback_decision=fallback,
        notes=tuple(notes),
    )


def select_final_patch(
    results: Sequence[CandidateResult],
    assembler: AssemblerResult | None,
    decision: AssemblyDecision,
) -> tuple[str, bytes]:
    """Return (source, patch bytes) for the effective decision."""
    if decision.final_patch_source == "assembler":
        if assembler is None or not assembler.patch.strip():
            raise Harness2Error("assembler decision has no assembler patch")
        return "assembler", assembler.patch
    by_name = {result.name: result for result in validate_results(results)}
    source = decision.final_patch_source
    if source not in by_name:
        raise Harness2Error(f"decision points at unknown candidate: {source}")
    return source, by_name[source].patch


def exit_status(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> int:
    """Process exit code for calling ``func``: 2 on invalid Harness² input.

    The ``run_chain.py`` wiring calls ``sys.exit(exit_status(...))``; keeping
    the mapping here makes the fail-closed code testable without spawning a
    process. Unexpected exceptions are not swallowed.
    """
    try:
        func(*args, **kwargs)
    except Harness2Error as exc:
        return exc.exit_code
    return 0


# --------------------------------------------------------------------------- run dir
def write_run_dir(
    run_dir: Path,
    results: Sequence[CandidateResult],
    assembler: AssemblerResult | None = None,
) -> AssemblyDecision:
    """Write the Harness² run directory for fah-shell candidate_report.

    Validation happens before anything is written: invalid candidates,
    models/strategies or assembler provenance leave no run directory behind.
    Text fields are redacted; patches are kept byte-exact (they are code, and
    candidate_report hashes them).
    """
    ordered = validate_results(results)
    decision = decide(ordered, assembler)

    staging = run_dir.parent / f".{run_dir.name}.tmp-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        for result in ordered:
            candidate_dir = staging / result.name
            candidate_dir.mkdir()
            (candidate_dir / PATCH_FILE).write_bytes(bytes(result.patch))
            meta = {
                "model": redact(result.model.strip()),
                "strategy": redact(result.strategy.strip()),
                "verify": {
                    "verdict": result.verify_verdict,
                    "attempts": result.attempts,
                },
            }
            (candidate_dir / META_FILE).write_text(
                json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        if assembler is not None and (
            assembler.text.strip() or assembler.patch.strip() or assembler.model
        ):
            assembler_dir = staging / ASSEMBLER_DIR
            assembler_dir.mkdir()
            if assembler.model:
                meta = {"model": redact(assembler.model.strip())}
                if assembler.strategy is not None:
                    meta["strategy"] = redact(assembler.strategy.strip())
                (assembler_dir / META_FILE).write_text(
                    json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            if assembler.text.strip():
                (assembler_dir / DECISION_FILE).write_text(
                    redact(assembler.text), encoding="utf-8"
                )
            # Persist the assembler patch whenever one was produced, even if
            # the decision was rejected. candidate_report re-applies the same
            # rules to this directory, so dropping a rejected patch here would
            # make it accept e.g. "DECISION: A" + patch while decide() falls
            # back to the ranking.
            if assembler.patch.strip():
                (assembler_dir / PATCH_FILE).write_bytes(bytes(assembler.patch))
        if run_dir.exists():
            shutil.rmtree(run_dir)
        os.replace(staging, run_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return decision


def report_patch_source(report: Any) -> str:
    """Validate candidate_report JSON and return its final patch source."""
    if not isinstance(report, dict):
        raise Harness2Error("candidate report must be a JSON object")
    if report.get("schema") != REPORT_SCHEMA:
        raise Harness2Error(
            f"candidate report schema must be {REPORT_SCHEMA!r}, "
            f"got {report.get('schema')!r}"
        )
    final = report.get("final_patch")
    if not isinstance(final, dict):
        raise Harness2Error("candidate report has no final_patch object")
    source = final.get("source")
    if source not in (*CANDIDATE_NAMES, "assembler"):
        raise Harness2Error(f"candidate report has invalid final_patch.source: {source!r}")
    return str(source)
