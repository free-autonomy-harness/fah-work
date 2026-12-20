#!/usr/bin/env python3
"""T129: assembler/bench layer above the single task-runner template.

Pure orchestration, no network and no workflow calls:

  * ``CandidatePlan`` -- two candidates for one task. Candidate ``A`` runs
    *with* memory lessons (``memory_mode`` retrieved|playbook), candidate
    ``B`` runs *without* memory (baseline|shadow). Everything except memory is
    identical (the same task-spec); model and strategy differ, which is the
    A/B comparison the assembler judges. Each candidate is exactly one
    task-runner call (task-spec ``kind`` issue|pr-fix).
  * ``validate_candidates`` -- fail closed unless there are exactly two
    candidates A/B, the models/strategies differ, and the task inputs are
    identical apart from memory.
  * ``run_candidates`` -- explicit ``run_candidates(candidates, executor)``
    interface: both calls are submitted at once to a thread pool, so they run
    concurrently, and results are returned in deterministic A, B order.
  * ``decide``/``AssemblerDecision`` -- assemble the two results (verify
    pass/fail, attempts, patch size, model name) plus an optional assembler
    verdict into ``A|B|MERGED|REWRITTEN`` with a rationale.
  * ``build_candidate_report`` -- candidate_report-compatible dict
    (``harness2-candidate-report/v1``) with patch size/sha256 only; every
    string is redacted, so secret values never reach the report.

Assembler contract and the live fallback
----------------------------------------
The canonical assembler contract lives in ``scripts/harness2.py`` (T122,
fah-work#68, merged into main). ``load_harness2_contract`` checks the
checked-out tree read-only at runtime: when ``harness2.py`` is present,
``decide`` delegates to its ``decide``/``rank_candidates`` contract; when it
is absent (older checkout) this module uses its own deterministic fallback
ranking::

    verify pass > fail, attempts ascending, patch size ascending, name.

The local ranking is therefore an explicit fallback, not a second source of
truth. The T128/#81 wiring connects this layer to the template.

``DECISION:`` lines are parsed strictly as data (the first token of a line,
mirroring ``harness2.py``/``candidate_report.py``); they are never executed.
A missing, conflicting or unsupported decision falls back to the ranking.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:  # imported as ``scripts.assembler_layer`` from the repo root
    from scripts.redact import redact
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.redact import redact

CANDIDATE_NAMES = ("A", "B")
MEMORY_MODES_WITH = ("retrieved", "playbook")
MEMORY_MODES_WITHOUT = ("baseline", "shadow")
MEMORY_MODES = MEMORY_MODES_WITH + MEMORY_MODES_WITHOUT
TASK_KINDS = ("issue", "pr-fix")
DECISIONS = ("A", "B", "MERGED", "REWRITTEN")
VERDICTS = ("pass", "fail")
REPORT_SCHEMA = "harness2-candidate-report/v1"
DECISION_SOURCES = ("assembler", "fallback")
FINAL_PATCH_SOURCES = ("A", "B", "assembler")

# Same marker as harness2.py/candidate_report.py: DECISION is data at the
# start of a line and only the first token is the decision.
DECISION_RE = re.compile(r"^[ \t]*DECISION[ \t]*:[ \t]*(\S+)")

# Memory lives beside the task-spec (see CandidatePlan.runner_input), but the
# validation fingerprint also ignores these keys if a caller embeds memory in
# the spec: "same inputs except memory" must hold either way.
MEMORY_FIELDS = frozenset({"memory", "memory_mode", "lessons", "playbook"})

FALLBACK_RATIONALE = (
    "deterministic fallback ranking: verify pass > fail, attempts ascending, "
    "patch size ascending, candidate name ascending"
)

_AUTO = object()


class AssemblerLayerError(ValueError):
    """Fail-closed input error; messages never include secret values."""


# --------------------------------------------------------------------------- helpers
def _non_empty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AssemblerLayerError(f"{where} must be a non-empty string")
    return value.strip()


def _safe(text: str) -> str:
    return redact(text)


def _redact_obj(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {key: _redact_obj(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_obj(item) for item in value]
    return value


def _strip_memory(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _strip_memory(item)
            for key, item in value.items()
            if key not in MEMORY_FIELDS
        }
    if isinstance(value, (list, tuple)):
        return [_strip_memory(item) for item in value]
    return value


def _canonical(value: Any, where: str) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise AssemblerLayerError(f"{where} must be JSON-serializable") from exc


def _input_fingerprint(plan: "CandidatePlan") -> str:
    return _canonical(_strip_memory(plan.task_spec), "task-spec")


def _patch_bytes(patch: Any, where: str) -> bytes:
    if not isinstance(patch, (bytes, bytearray)):
        raise AssemblerLayerError(f"{where} patch must be bytes")
    return bytes(patch)


def _patch_summary(patch: bytes) -> dict:
    return {
        "bytes": len(patch),
        "lines": len(patch.splitlines()),
        "sha256": hashlib.sha256(patch).hexdigest(),
    }


# --------------------------------------------------------------------------- candidates
@dataclass(frozen=True)
class CandidatePlan:
    """One task-runner call for one candidate of the same task.

    ``task_spec`` is the shared JSON spec (kind issue|pr-fix); ``memory_mode``
    and ``lessons``/``playbook`` are the only inputs allowed to differ between
    ``A`` (with memory) and ``B`` (without). ``model``/``strategy`` differ by
    design -- that is what makes the two runs comparable.
    """

    name: str
    memory_mode: str
    task_spec: Mapping[str, Any]
    model: str
    strategy: str
    lessons: tuple[str, ...] = ()
    playbook: str = ""

    def runner_input(self) -> dict[str, Any]:
        """Payload for one task-runner call: shared task-spec + memory.

        ``task_spec`` goes to ``task-runner.yml`` unchanged; ``memory`` is the
        extra prompt context (fah-shell lessons/playbook) the caller folds
        into the prompt. Keeping memory outside the spec preserves
        ``task_spec.py``'s strict top-level schema.
        """
        return {
            "task_spec": json.loads(
                json.dumps(self.task_spec, sort_keys=True, ensure_ascii=False)
            ),
            "memory": {
                "mode": self.memory_mode,
                "lessons": list(self.lessons),
                "playbook": self.playbook,
            },
        }


def build_candidate_plan(
    task_spec: Mapping[str, Any],
    *,
    model_a: str,
    model_b: str,
    strategy_a: str,
    strategy_b: str,
    memory_mode_a: str = "retrieved",
    memory_mode_b: str = "baseline",
    lessons_a: Sequence[str] = (),
    lessons_b: Sequence[str] = (),
    playbook_a: str = "",
    playbook_b: str = "",
) -> tuple[CandidatePlan, CandidatePlan]:
    """Build the two-candidate plan for one task and validate it."""
    plans = (
        CandidatePlan(
            name="A",
            memory_mode=memory_mode_a,
            task_spec=task_spec,
            model=model_a,
            strategy=strategy_a,
            lessons=tuple(lessons_a),
            playbook=playbook_a,
        ),
        CandidatePlan(
            name="B",
            memory_mode=memory_mode_b,
            task_spec=task_spec,
            model=model_b,
            strategy=strategy_b,
            lessons=tuple(lessons_b),
            playbook=playbook_b,
        ),
    )
    return validate_candidates(plans)


def validate_candidates(
    candidates: Sequence[CandidatePlan],
) -> tuple[CandidatePlan, CandidatePlan]:
    """Validate exactly two candidates; return them ordered A, B.

    Fail-closed rules: exactly two, names A/B once each, A carries memory
    (retrieved|playbook), B is memory-free (baseline|shadow, no lessons), the
    models and strategies differ, and every other task input is identical.
    """
    if len(candidates) != 2:
        raise AssemblerLayerError(
            f"expected exactly 2 candidates, got {len(candidates)}"
        )
    by_name: dict[str, CandidatePlan] = {}
    for plan in candidates:
        if not isinstance(plan, CandidatePlan):
            raise AssemblerLayerError("candidate must be a CandidatePlan")
        if plan.name not in CANDIDATE_NAMES:
            raise AssemblerLayerError(
                f"candidate name must be one of {CANDIDATE_NAMES}, got {plan.name!r}"
            )
        if plan.name in by_name:
            raise AssemblerLayerError(f"duplicate candidate: {plan.name}")
        by_name[plan.name] = plan
    if set(by_name) != set(CANDIDATE_NAMES):
        raise AssemblerLayerError(
            "candidates must be exactly A and B, got: "
            + (", ".join(sorted(by_name)) or "none")
        )
    a, b = (by_name["A"], by_name["B"])

    if a.memory_mode not in MEMORY_MODES_WITH:
        raise AssemblerLayerError(
            "candidate A memory_mode must be one of "
            f"{MEMORY_MODES_WITH}, got {a.memory_mode!r}"
        )
    if b.memory_mode not in MEMORY_MODES_WITHOUT:
        raise AssemblerLayerError(
            "candidate B memory_mode must be one of "
            f"{MEMORY_MODES_WITHOUT}, got {b.memory_mode!r}"
        )
    if b.lessons or b.playbook.strip():
        raise AssemblerLayerError("candidate B must not carry memory lessons/playbook")

    for plan in (a, b):
        _non_empty_str(plan.model, f"candidate {plan.name} model")
        _non_empty_str(plan.strategy, f"candidate {plan.name} strategy")
        if not isinstance(plan.task_spec, Mapping):
            raise AssemblerLayerError(
                f"candidate {plan.name} task_spec must be a mapping"
            )
        kind = plan.task_spec.get("kind")
        if kind not in TASK_KINDS:
            raise AssemblerLayerError(
                f"candidate {plan.name} task_spec kind must be one of "
                f"{TASK_KINDS}, got {kind!r}"
            )

    if a.model.strip() == b.model.strip():
        raise AssemblerLayerError("candidates must use different models")
    if a.strategy.strip() == b.strategy.strip():
        raise AssemblerLayerError("candidates must use different strategies")
    if _input_fingerprint(a) != _input_fingerprint(b):
        raise AssemblerLayerError(
            "candidate inputs must be identical except for memory"
        )
    return a, b


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class CandidateOutcome:
    """Result of one task-runner call, as consumed by the assembler."""

    name: str
    model: str
    strategy: str
    verify_verdict: str = "fail"
    attempts: int = 1
    patch: bytes = b""


def validate_outcomes(
    outcomes: Sequence[CandidateOutcome],
) -> tuple[CandidateOutcome, CandidateOutcome]:
    """Validate exactly two results; return them ordered A, B."""
    if len(outcomes) != 2:
        raise AssemblerLayerError(
            f"expected exactly 2 candidate results, got {len(outcomes)}"
        )
    by_name: dict[str, CandidateOutcome] = {}
    for outcome in outcomes:
        if not isinstance(outcome, CandidateOutcome):
            raise AssemblerLayerError("candidate result must be a CandidateOutcome")
        if outcome.name not in CANDIDATE_NAMES:
            raise AssemblerLayerError(
                "candidate result name must be one of "
                f"{CANDIDATE_NAMES}, got {outcome.name!r}"
            )
        if outcome.name in by_name:
            raise AssemblerLayerError(f"duplicate candidate result: {outcome.name}")
        by_name[outcome.name] = outcome
    if set(by_name) != set(CANDIDATE_NAMES):
        raise AssemblerLayerError(
            "candidate results must be exactly A and B, got: "
            + (", ".join(sorted(by_name)) or "none")
        )
    ordered = (by_name["A"], by_name["B"])
    for outcome in ordered:
        _non_empty_str(outcome.model, f"candidate {outcome.name} model")
        _non_empty_str(outcome.strategy, f"candidate {outcome.name} strategy")
        if not isinstance(outcome.verify_verdict, str) or (
            outcome.verify_verdict.strip().lower() not in VERDICTS
        ):
            raise AssemblerLayerError(
                f"candidate {outcome.name} verify verdict must be one of {VERDICTS}"
            )
        if (
            isinstance(outcome.attempts, bool)
            or not isinstance(outcome.attempts, int)
            or outcome.attempts < 0
        ):
            raise AssemblerLayerError(
                f"candidate {outcome.name} attempts must be a non-negative integer"
            )
        patch = _patch_bytes(outcome.patch, f"candidate {outcome.name}")
        if not patch.strip():
            raise AssemblerLayerError(f"candidate {outcome.name} patch is empty")
    if ordered[0].model.strip() == ordered[1].model.strip():
        raise AssemblerLayerError("candidates must use different models")
    if ordered[0].strategy.strip() == ordered[1].strategy.strip():
        raise AssemblerLayerError("candidates must use different strategies")
    return ordered


def _verdict(outcome: CandidateOutcome) -> str:
    return outcome.verify_verdict.strip().lower()


def rank_candidates(outcomes: Sequence[CandidateOutcome]) -> list[dict[str, Any]]:
    """Deterministic fallback order: verify pass > fail, attempts, size, name."""
    ordered = validate_outcomes(outcomes)

    def sort_key(outcome: CandidateOutcome) -> tuple:
        return (
            0 if _verdict(outcome) == "pass" else 1,
            outcome.attempts,
            len(_patch_bytes(outcome.patch, f"candidate {outcome.name}")),
            outcome.name,
        )

    ranking: list[dict[str, Any]] = []
    for rank, outcome in enumerate(sorted(ordered, key=sort_key), start=1):
        ranking.append(
            {
                "rank": rank,
                "name": outcome.name,
                "verify": _verdict(outcome),
                "attempts": outcome.attempts,
                "patch_bytes": len(bytes(outcome.patch)),
            }
        )
    return ranking


def run_candidates(
    candidates: Sequence[CandidatePlan],
    executor: Callable[[CandidatePlan], CandidateOutcome],
    *,
    timeout: float | None = None,
) -> tuple[CandidateOutcome, CandidateOutcome]:
    """Run both candidates in parallel through an injected executor.

    ``executor`` performs one task-runner call (tests use a fake; production
    wiring passes the template caller). Both calls are submitted before any
    result is collected, so they run concurrently. Results are returned in
    deterministic A, B order regardless of completion order. If an executor
    raises, the error is surfaced after both calls settle.

    ``timeout`` bounds the wall clock of this call: when the candidates are
    not done by the deadline, the call fails closed with the names of the
    unfinished candidates and does not wait for them. The pool is shut down
    without waiting, so a slow executor cannot stretch the call past the
    deadline (it keeps running in its thread until it returns). ``timeout``
    must be a finite positive number or ``None``.
    """
    ordered = validate_candidates(candidates)
    if not callable(executor):
        raise AssemblerLayerError("executor must be callable")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise AssemblerLayerError(
            "timeout must be a finite positive number or None"
        )

    pool = ThreadPoolExecutor(
        max_workers=len(ordered), thread_name_prefix="candidate"
    )
    try:
        futures = {plan.name: pool.submit(executor, plan) for plan in ordered}
        _, not_done = wait(futures.values(), timeout=timeout)
        if not_done:
            unfinished = [
                name for name, future in futures.items() if future in not_done
            ]
            raise AssemblerLayerError(
                f"candidates did not finish within {timeout} seconds: "
                + ", ".join(unfinished)
            )
        results: list[CandidateOutcome] = []
        errors: list[tuple[str, BaseException]] = []
        for plan in ordered:
            try:
                results.append(futures[plan.name].result())
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                errors.append((plan.name, exc))
        if errors:
            name, exc = errors[0]
            detail = _safe(str(exc))[:200]
            suffix = f": {detail}" if detail else ""
            raise AssemblerLayerError(
                f"candidate {name} executor failed ({type(exc).__name__}){suffix}"
            ) from exc
        return validate_outcomes(results)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


# --------------------------------------------------------------------------- assembler
@dataclass(frozen=True)
class AssemblerOutput:
    """Optional assembler verdict; text is the DECISION + rationale."""

    text: str = ""
    model: str | None = None
    strategy: str | None = None
    patch: bytes = b""


@dataclass(frozen=True)
class DecisionParse:
    decision: str | None
    raw: str | None
    rationale: str
    notes: tuple[str, ...]


def parse_decision(text: str) -> DecisionParse:
    """Parse ``DECISION:`` as data; never interpret it as an instruction."""
    if not isinstance(text, str):
        raise AssemblerLayerError("assembler text must be a string")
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


@dataclass(frozen=True)
class AssemblerDecision:
    """Effective decision: assembler verdict when valid, else the ranking."""

    decision: str
    source: str  # "assembler" | "fallback"
    final_patch_source: str  # "A" | "B" | "assembler"
    fallback_decision: str | None
    rationale: str
    notes: tuple[str, ...] = ()


_HARNESS2_MODULE_NAME = "_fah_work_harness2_contract"


def load_harness2_contract(path: str | Path | None = None):
    """Read-only import of ``scripts/harness2.py`` when it is present.

    ``harness2.py`` is on origin/main since fah-work#68 merged, so ``decide``
    delegates to its contract whenever the file is in the checked-out tree.
    Returns ``None`` only when the file is absent: that is the documented
    local fallback. A file that exists but cannot be imported, or that lacks
    the required API, fails closed with ``AssemblerLayerError`` -- a broken
    contract is never silently mistaken for "no contract". No file is
    written and no network call is made. ``path`` overrides the module
    location for tests; the default is ``harness2.py`` next to this file.
    """
    module_path = (
        Path(path).expanduser()
        if path is not None
        else Path(__file__).resolve().parent / "harness2.py"
    )
    if not module_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(
        _HARNESS2_MODULE_NAME, module_path
    )
    if spec is None or spec.loader is None:
        raise AssemblerLayerError("harness2 contract has no importable spec")
    module = importlib.util.module_from_spec(spec)
    # dataclasses (and other decorators) look the module up in sys.modules
    # while executing; without this registration harness2.py fails to
    # import on Python 3.13/3.14.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - re-raised as a fail-closed error
        sys.modules.pop(spec.name, None)
        raise AssemblerLayerError(
            f"harness2 contract failed to import ({type(exc).__name__})"
        ) from exc
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    required = ("CandidateResult", "AssemblerResult", "rank_candidates", "decide")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        sys.modules.pop(spec.name, None)
        raise AssemblerLayerError(
            "harness2 contract is missing: " + ", ".join(missing)
        )
    return module


def _validate_assembler(
    assembler: AssemblerOutput, ordered: Sequence[CandidateOutcome]
) -> None:
    if not isinstance(assembler, AssemblerOutput):
        raise AssemblerLayerError("assembler output must be AssemblerOutput")
    if not isinstance(assembler.text, str):
        raise AssemblerLayerError("assembler text must be a string")
    _patch_bytes(assembler.patch, "assembler")
    if assembler.model is not None:
        model = _non_empty_str(assembler.model, "assembler model")
        if model in {outcome.model.strip() for outcome in ordered}:
            raise AssemblerLayerError(
                "assembler model must differ from both candidate models"
            )
    if assembler.strategy is not None:
        _non_empty_str(assembler.strategy, "assembler strategy")


def _decide_fallback(
    ordered: tuple[CandidateOutcome, CandidateOutcome],
    assembler: AssemblerOutput | None,
) -> AssemblerDecision:
    ranking = rank_candidates(ordered)
    fallback = ranking[0]["name"]
    notes: list[str] = []
    rationale = ""
    if assembler is not None:
        _validate_assembler(assembler, ordered)
        parsed = parse_decision(assembler.text)
        notes.extend(parsed.notes)
        rationale = parsed.rationale
        patch = _patch_bytes(assembler.patch, "assembler")
        if parsed.decision in ("A", "B"):
            if patch.strip():
                notes.append("assembler patch must be empty for DECISION A|B")
            else:
                return AssemblerDecision(
                    decision=parsed.decision,
                    source="assembler",
                    final_patch_source=parsed.decision,
                    fallback_decision=None,
                    rationale=_safe(rationale) or f"assembler chose {parsed.decision}",
                    notes=tuple(notes),
                )
        elif parsed.decision in ("MERGED", "REWRITTEN"):
            if not patch.strip():
                notes.append(
                    f"DECISION {parsed.decision} requires a non-empty assembler patch"
                )
            else:
                return AssemblerDecision(
                    decision=parsed.decision,
                    source="assembler",
                    final_patch_source="assembler",
                    fallback_decision=None,
                    rationale=_safe(rationale)
                    or f"assembler chose {parsed.decision}",
                    notes=tuple(notes),
                )
        if parsed.decision is None and assembler.text.strip():
            notes.append("using deterministic fallback ranking")
    return AssemblerDecision(
        decision=fallback,
        source="fallback",
        final_patch_source=fallback,
        fallback_decision=fallback,
        rationale=_safe(rationale) or FALLBACK_RATIONALE,
        notes=tuple(notes),
    )


def _decide_with_contract(
    contract: Any,
    ordered: tuple[CandidateOutcome, CandidateOutcome],
    assembler: AssemblerOutput | None,
) -> AssemblerDecision:
    if assembler is not None:
        _validate_assembler(assembler, ordered)
    try:
        results = [
            contract.CandidateResult(
                name=outcome.name,
                model=outcome.model,
                strategy=outcome.strategy,
                patch=bytes(outcome.patch),
                verify_verdict=_verdict(outcome),
                attempts=outcome.attempts,
            )
            for outcome in ordered
        ]
        assembler_result = None
        if assembler is not None:
            assembler_result = contract.AssemblerResult(
                text=assembler.text,
                model=assembler.model,
                strategy=assembler.strategy,
                patch=bytes(assembler.patch),
            )
        contract_decision = contract.decide(results, assembler_result)
    except AssemblerLayerError:
        raise
    except Exception as exc:  # noqa: BLE001 - fail closed, keep provenance
        raise AssemblerLayerError(
            f"assembler contract rejected input ({type(exc).__name__})"
        ) from exc

    decision = getattr(contract_decision, "decision", None)
    source = getattr(contract_decision, "source", None)
    final_patch_source = getattr(contract_decision, "final_patch_source", None)
    if decision not in DECISIONS:
        raise AssemblerLayerError(
            f"assembler contract returned invalid decision: {decision!r}"
        )
    if source not in DECISION_SOURCES:
        raise AssemblerLayerError(
            f"assembler contract returned invalid source: {source!r}"
        )
    if final_patch_source not in FINAL_PATCH_SOURCES:
        raise AssemblerLayerError(
            "assembler contract returned invalid final patch source: "
            f"{final_patch_source!r}"
        )
    parsed = (
        parse_decision(assembler.text)
        if assembler is not None
        else DecisionParse(None, None, "", ())
    )
    return AssemblerDecision(
        decision=decision,
        source=source,
        final_patch_source=final_patch_source,
        fallback_decision=getattr(contract_decision, "fallback_decision", None),
        rationale=_safe(parsed.rationale) or FALLBACK_RATIONALE,
        notes=tuple(getattr(contract_decision, "notes", ())),
    )


def decide(
    outcomes: Sequence[CandidateOutcome],
    assembler: AssemblerOutput | None = None,
    *,
    contract: Any = _AUTO,
) -> AssemblerDecision:
    """Effective decision: valid assembler verdict, else deterministic rank.

    ``contract`` defaults to the read-only runtime check
    (``load_harness2_contract``); pass ``contract=None`` to force the local
    fallback ranking. A malformed DECISION falls back; invalid provenance
    (blank/colliding assembler model, bad types) fails closed.
    """
    ordered = validate_outcomes(outcomes)
    if contract is _AUTO:
        contract = load_harness2_contract()
    if contract is not None:
        return _decide_with_contract(contract, ordered, assembler)
    return _decide_fallback(ordered, assembler)


def select_final_patch(
    outcomes: Sequence[CandidateOutcome],
    assembler: AssemblerOutput | None,
    decision: AssemblerDecision,
) -> tuple[str, bytes]:
    """Return (source, patch bytes) for the effective decision."""
    ordered = validate_outcomes(outcomes)
    if not isinstance(decision, AssemblerDecision):
        raise AssemblerLayerError("decision must be an AssemblerDecision")
    if decision.final_patch_source == "assembler":
        if assembler is None or not bytes(assembler.patch).strip():
            raise AssemblerLayerError("assembler decision has no assembler patch")
        return "assembler", bytes(assembler.patch)
    by_name = {outcome.name: outcome for outcome in ordered}
    source = decision.final_patch_source
    if source not in by_name:
        raise AssemblerLayerError(f"decision points at unknown candidate: {source}")
    return source, bytes(by_name[source].patch)


# --------------------------------------------------------------------------- report
def _candidate_summary(outcome: CandidateOutcome) -> dict[str, Any]:
    patch = _patch_bytes(outcome.patch, f"candidate {outcome.name}")
    return {
        "name": outcome.name,
        "model": outcome.model,
        "strategy": outcome.strategy,
        "verify": {"verdict": _verdict(outcome), "attempts": outcome.attempts},
        "patch": _patch_summary(patch),
    }


def _assembler_summary(
    assembler: AssemblerOutput | None,
    decision: AssemblerDecision,
) -> dict[str, Any] | None:
    if assembler is None:
        return None
    parsed = parse_decision(assembler.text)
    patch = bytes(assembler.patch)
    patch_summary = None
    if patch:
        summary = _patch_summary(patch)
        summary["empty"] = not patch.strip()
        patch_summary = summary
    valid = decision.source == "assembler"
    return {
        "present": True,
        "valid": valid,
        "decision": parsed.decision,
        "decision_raw": parsed.raw,
        "rationale": parsed.rationale or None,
        "patch": patch_summary,
        "final_patch_source": decision.final_patch_source if valid else None,
        "notes": list(decision.notes),
    }


def build_candidate_report(
    outcomes: Sequence[CandidateOutcome],
    assembler: AssemblerOutput | None = None,
    *,
    decision: AssemblerDecision | None = None,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a candidate_report-compatible document (redacted).

    The schema matches fah-shell ``scripts/candidate_report.py``
    (``harness2-candidate-report/v1``): candidates carry model/strategy/
    verify/patch size+sha256, the optional assembler block mirrors
    decision.md/patch.diff, and decision/decision_source/fallback_decision/
    ranking/final_patch describe the effective choice. Patch contents and
    task-spec values are never included, and every string is redacted.
    """
    ordered = validate_outcomes(outcomes)
    if decision is None:
        decision = decide(ordered, assembler)
    elif not isinstance(decision, AssemblerDecision):
        raise AssemblerLayerError("decision must be an AssemblerDecision")
    ranking = rank_candidates(ordered)
    source, patch = select_final_patch(ordered, assembler, decision)
    report = {
        "schema": REPORT_SCHEMA,
        "run_dir": str(run_dir) if run_dir is not None else "",
        "candidates": [_candidate_summary(outcome) for outcome in ordered],
        "assembler": _assembler_summary(assembler, decision),
        "decision": decision.decision,
        "decision_source": decision.source,
        "fallback_decision": decision.fallback_decision,
        "ranking": ranking,
        "final_patch": {
            "source": source,
            "bytes": len(patch),
            "sha256": hashlib.sha256(patch).hexdigest(),
        },
    }
    return _redact_obj(report)
