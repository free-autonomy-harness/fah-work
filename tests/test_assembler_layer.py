"""Tests for T129: assembler/bench layer above the task-runner template."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import scripts.assembler_layer as assembler_layer
from scripts.assembler_layer import (
    ASSEMBLY_PATCH_FILE,
    ASSEMBLY_REPORT_FILE,
    ASSEMBLY_SCHEMA,
    REPORT_SCHEMA,
    AssemblerDecision,
    AssemblerLayerError,
    AssemblerOutput,
    AssemblyRun,
    CandidateFailure,
    CandidateOutcome,
    CandidatePlan,
    assemble,
    build_assembly_report,
    build_candidate_plan,
    build_candidate_report,
    decide,
    load_harness2_contract,
    parse_decision,
    rank_candidates,
    run_candidates,
    run_parallel_ordered,
    run_candidates_tolerant,
    select_final_patch,
    validate_candidates,
    validate_outcomes,
    write_assembly_artifact,
)


def task_spec(**overrides) -> dict:
    spec = {
        "kind": "issue",
        "repo": "free-autonomy-harness/fah-work",
        "issue": 129,
        "pr": None,
        "base_sha": "a" * 40,
        "head_sha": None,
        "head_ref": None,
        "spec": {
            "title": "T129 assembler layer",
            "summary": "bench two candidates",
            "points": ["run candidates in parallel"],
            "instruction": "implement the layer",
            "capped": False,
            "review_run_id": None,
            "details_url": None,
        },
        "constraints": {"no_repeat_sha": True, "max_attempts": 2},
        "token_scope": {
            "contents": "read",
            "pull_requests": "read",
            "actions": "read",
        },
    }
    spec.update(overrides)
    return spec


def plan(
    name: str,
    *,
    memory_mode: str | None = None,
    model: str | None = None,
    strategy: str | None = None,
    spec: dict | None = None,
    lessons: tuple[str, ...] = (),
    playbook: str = "",
) -> CandidatePlan:
    if memory_mode is None:
        memory_mode = "retrieved" if name == "A" else "baseline"
    return CandidatePlan(
        name=name,
        memory_mode=memory_mode,
        task_spec=spec if spec is not None else task_spec(),
        model=model if model is not None else f"model-{name.lower()}",
        strategy=strategy if strategy is not None else f"strategy-{name.lower()}",
        lessons=lessons,
        playbook=playbook,
    )


def plans() -> tuple[CandidatePlan, CandidatePlan]:
    return plan("A"), plan("B")


def outcome(
    name: str,
    *,
    verdict: str = "pass",
    attempts: int = 1,
    patch: bytes | None = None,
    model: str | None = None,
    strategy: str | None = None,
) -> CandidateOutcome:
    if patch is None:
        patch = f"diff --git a/{name} b/{name}\n+{name}\n".encode()
    return CandidateOutcome(
        name=name,
        model=model if model is not None else f"model-{name.lower()}",
        strategy=strategy if strategy is not None else f"strategy-{name.lower()}",
        verify_verdict=verdict,
        attempts=attempts,
        patch=patch,
    )


class CandidatePlanTest(unittest.TestCase):
    def test_build_returns_validated_ab_plan(self):
        a, b = build_candidate_plan(
            task_spec(),
            model_a="m-a",
            model_b="m-b",
            strategy_a="s-a",
            strategy_b="s-b",
            lessons_a=["lesson-1"],
        )
        self.assertEqual((a.name, b.name), ("A", "B"))
        self.assertEqual(a.memory_mode, "retrieved")
        self.assertEqual(b.memory_mode, "baseline")
        self.assertEqual(a.runner_input()["task_spec"], task_spec())
        self.assertEqual(b.runner_input()["task_spec"], task_spec())
        self.assertNotEqual(a.runner_input()["memory"], b.runner_input()["memory"])

    def test_runner_input_is_a_copy(self):
        a, _ = plans()
        payload = a.runner_input()
        payload["task_spec"]["issue"] = 999
        self.assertEqual(a.task_spec["issue"], 129)

    def test_b_with_lessons_is_rejected(self):
        with self.assertRaisesRegex(AssemblerLayerError, "must not carry memory"):
            validate_candidates((plan("A"), plan("B", lessons=("leak",))))

    def test_b_with_playbook_is_rejected(self):
        with self.assertRaisesRegex(AssemblerLayerError, "must not carry memory"):
            validate_candidates((plan("A"), plan("B", playbook="do this")))

    def test_a_without_memory_mode_is_rejected(self):
        with self.assertRaisesRegex(AssemblerLayerError, "candidate A memory_mode"):
            validate_candidates((plan("A", memory_mode="baseline"), plan("B")))

    def test_b_with_memory_mode_is_rejected(self):
        with self.assertRaisesRegex(AssemblerLayerError, "candidate B memory_mode"):
            validate_candidates((plan("A"), plan("B", memory_mode="retrieved")))

    def test_meta_review_kind_is_rejected(self):
        with self.assertRaisesRegex(AssemblerLayerError, "kind"):
            build_candidate_plan(
                task_spec(kind="meta-review"),
                model_a="m-a",
                model_b="m-b",
                strategy_a="s-a",
                strategy_b="s-b",
            )

    def test_non_json_task_spec_is_rejected(self):
        spec = task_spec()
        spec["bad"] = object()
        with self.assertRaisesRegex(AssemblerLayerError, "JSON-serializable"):
            validate_candidates((plan("A", spec=spec), plan("B", spec=spec)))


class ValidateCandidatesTest(unittest.TestCase):
    def test_zero_candidates(self):
        with self.assertRaisesRegex(AssemblerLayerError, "exactly 2"):
            validate_candidates(())

    def test_one_candidate(self):
        with self.assertRaisesRegex(AssemblerLayerError, "exactly 2"):
            validate_candidates((plan("A"),))

    def test_three_candidates(self):
        with self.assertRaisesRegex(AssemblerLayerError, "exactly 2"):
            validate_candidates((plan("A"), plan("B"), plan("A")))

    def test_duplicate_names(self):
        with self.assertRaisesRegex(AssemblerLayerError, "duplicate candidate"):
            validate_candidates((plan("A"), plan("A")))

    def test_unknown_name(self):
        unknown = CandidatePlan(
            name="C",
            memory_mode="baseline",
            task_spec=task_spec(),
            model="model-c",
            strategy="strategy-c",
        )
        with self.assertRaisesRegex(AssemblerLayerError, "candidate name"):
            validate_candidates((plan("A"), unknown))

    def test_same_model_allowed_single_model_mode(self):
        # Aligned with harness2/run_chain: same model is allowed when strategies differ.
        a, b = validate_candidates((plan("A", model="same"), plan("B", model="same")))
        self.assertEqual(a.model, "same")
        self.assertEqual(b.model, "same")

    def test_same_strategy(self):
        with self.assertRaisesRegex(AssemblerLayerError, "different strategies"):
            validate_candidates(
                (plan("A", strategy="same"), plan("B", strategy="same"))
            )

    def test_different_task_inputs(self):
        with self.assertRaisesRegex(AssemblerLayerError, "identical except for memory"):
            validate_candidates(
                (
                    plan("A", spec=task_spec(issue=129)),
                    plan("B", spec=task_spec(issue=130)),
                )
            )

    def test_memory_only_difference_is_allowed(self):
        spec_a = task_spec()
        spec_a["memory"] = {"lessons": ["lesson-1"]}
        spec_b = task_spec()
        spec_b["memory"] = {"lessons": []}
        a, b = validate_candidates(
            (
                plan("B", spec=spec_b),
                plan("A", spec=spec_a, lessons=("lesson-1",)),
            )
        )
        self.assertEqual((a.name, b.name), ("A", "B"))

    def test_blank_model(self):
        with self.assertRaisesRegex(AssemblerLayerError, "model must be a non-empty"):
            validate_candidates((plan("A", model="  "), plan("B")))

    def test_blank_strategy(self):
        with self.assertRaisesRegex(
            AssemblerLayerError, "strategy must be a non-empty"
        ):
            validate_candidates((plan("A"), plan("B", strategy=" ")))

    def test_non_candidate_object(self):
        with self.assertRaisesRegex(AssemblerLayerError, "CandidatePlan"):
            validate_candidates((plan("A"), {"name": "B"}))

    def test_ordered_ab_even_for_reversed_input(self):
        a, b = validate_candidates((plan("B"), plan("A")))
        self.assertEqual((a.name, b.name), ("A", "B"))


class ValidateOutcomesTest(unittest.TestCase):
    def test_zero(self):
        with self.assertRaisesRegex(AssemblerLayerError, "exactly 2"):
            validate_outcomes(())

    def test_one(self):
        with self.assertRaisesRegex(AssemblerLayerError, "exactly 2"):
            validate_outcomes((outcome("A"),))

    def test_three(self):
        with self.assertRaisesRegex(AssemblerLayerError, "exactly 2"):
            validate_outcomes((outcome("A"), outcome("B"), outcome("A")))

    def test_duplicate(self):
        with self.assertRaisesRegex(AssemblerLayerError, "duplicate"):
            validate_outcomes((outcome("A"), outcome("A")))

    def test_same_model_allowed_single_model_mode(self):
        # Aligned with harness2/run_chain: same model is allowed when strategies differ.
        a, b = validate_outcomes((outcome("A", model="same"), outcome("B", model="same")))
        self.assertEqual(a.model, "same")
        self.assertEqual(b.model, "same")

    def test_same_strategy(self):
        with self.assertRaisesRegex(AssemblerLayerError, "different strategies"):
            validate_outcomes(
                (outcome("A", strategy="same"), outcome("B", strategy="same"))
            )

    def test_empty_patch(self):
        with self.assertRaisesRegex(AssemblerLayerError, "patch is empty"):
            validate_outcomes((outcome("A", patch=b"  \n"), outcome("B")))

    def test_invalid_verdict(self):
        with self.assertRaisesRegex(AssemblerLayerError, "verify verdict"):
            validate_outcomes((outcome("A", verdict="maybe"), outcome("B")))

    def test_negative_attempts(self):
        with self.assertRaisesRegex(AssemblerLayerError, "attempts"):
            validate_outcomes((outcome("A", attempts=-1), outcome("B")))

    def test_bool_attempts(self):
        with self.assertRaisesRegex(AssemblerLayerError, "attempts"):
            validate_outcomes((outcome("A", attempts=True), outcome("B")))

    def test_non_bytes_patch(self):
        with self.assertRaisesRegex(AssemblerLayerError, "patch must be bytes"):
            validate_outcomes((outcome("A", patch="diff"), outcome("B")))

    def test_ordered_ab(self):
        a, b = validate_outcomes((outcome("B"), outcome("A")))
        self.assertEqual((a.name, b.name), ("A", "B"))


class RunCandidatesTest(unittest.TestCase):
    def test_candidates_start_before_either_finishes(self):
        barrier = threading.Barrier(2, timeout=5)
        started: list[str] = []
        lock = threading.Lock()

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            with lock:
                started.append(candidate.name)
            barrier.wait()
            return outcome(
                candidate.name, model=candidate.model, strategy=candidate.strategy
            )

        results = run_candidates(plans(), executor)
        self.assertEqual([result.name for result in results], ["A", "B"])
        self.assertEqual(sorted(started), ["A", "B"])

    def test_results_are_ab_ordered_regardless_of_completion(self):
        b_done = threading.Event()

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            if candidate.name == "B":
                b_done.set()
            else:
                self.assertTrue(b_done.wait(timeout=5), "B did not run concurrently")
            return outcome(
                candidate.name, model=candidate.model, strategy=candidate.strategy
            )

        results = run_candidates(plans(), executor)
        self.assertEqual([result.name for result in results], ["A", "B"])

    def test_executor_error_is_surfaced(self):
        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            if candidate.name == "A":
                raise RuntimeError("boom")
            return outcome("B")

        with self.assertRaisesRegex(AssemblerLayerError, "candidate A executor failed"):
            run_candidates(plans(), executor)

    def test_executor_error_redacts_secret(self):
        secret = "sk-very-secret-value-123456"

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            if candidate.name == "A":
                raise RuntimeError(f"failed with {secret}")
            return outcome("B")

        with mock.patch.dict(os.environ, {"FAKE_API_KEY": secret}, clear=False):
            with self.assertRaises(AssemblerLayerError) as ctx:
                run_parallel_ordered(["A"], lambda item: executor(plan("A")))
        message = str(ctx.exception)
        self.assertNotIn(secret, message)
        self.assertIn("***", message)

    def test_executor_must_be_callable(self):
        with self.assertRaisesRegex(AssemblerLayerError, "must be callable"):
            run_candidates(plans(), None)  # type: ignore[arg-type]

    def test_invalid_executor_result_fails_closed(self):
        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            return outcome("A")  # both calls claim to be A

        with self.assertRaises(AssemblerLayerError):
            run_candidates(plans(), executor)

    def test_candidates_are_validated_before_running(self):
        started: list[str] = []

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            started.append(candidate.name)
            return outcome(candidate.name)

        with self.assertRaises(AssemblerLayerError):
            run_candidates((plan("A"),), executor)
        self.assertEqual(started, [])

    def test_timeout_bounds_wall_clock(self):
        release = threading.Event()

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            release.wait(timeout=5)
            return outcome(
                candidate.name, model=candidate.model, strategy=candidate.strategy
            )

        started = time.monotonic()
        try:
            with self.assertRaisesRegex(
                AssemblerLayerError, r"did not finish.*: A, B"
            ):
                run_candidates(plans(), executor, timeout=0.2)
        finally:
            release.set()
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.2 + 1.0, f"timeout not honored: {elapsed:.2f}s")

    def test_timeout_error_names_unfinished_candidates(self):
        release = threading.Event()

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            if candidate.name == "B":
                release.wait(timeout=5)
            return outcome(candidate.name)

        try:
            with self.assertRaisesRegex(AssemblerLayerError, r"seconds: B$"):
                run_candidates(plans(), executor, timeout=0.2)
        finally:
            release.set()

    def test_timeout_must_be_finite_positive(self):
        for bad in (0, -1, -0.5, True, "1", float("nan"), float("inf"), float("-inf")):
            with self.subTest(timeout=bad):
                with self.assertRaisesRegex(AssemblerLayerError, "timeout"):
                    run_candidates(
                        plans(),
                        lambda candidate: outcome(candidate.name),
                        timeout=bad,  # type: ignore[arg-type]
                    )


class TolerantRunTest(unittest.TestCase):
    def test_a_failing_keeps_b(self):
        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            if candidate.name == "A":
                raise RuntimeError("boom")
            return outcome(
                "B", model=candidate.model, strategy=candidate.strategy
            )

        survivors, failures = run_candidates_tolerant(plans(), executor)
        self.assertEqual([result.name for result in survivors], ["B"])
        self.assertEqual(
            [(failure.name, failure.error_type) for failure in failures],
            [("A", "RuntimeError")],
        )
        self.assertEqual(failures[0].detail, "boom")

    def test_b_failing_keeps_a(self):
        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            if candidate.name == "B":
                raise ValueError("no result")
            return outcome(
                "A", model=candidate.model, strategy=candidate.strategy
            )

        survivors, failures = run_candidates_tolerant(plans(), executor)
        self.assertEqual([result.name for result in survivors], ["A"])
        self.assertEqual(
            [(failure.name, failure.error_type) for failure in failures],
            [("B", "ValueError")],
        )

    def test_both_succeed_in_ab_order(self):
        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            return outcome(
                candidate.name, model=candidate.model, strategy=candidate.strategy
            )

        survivors, failures = run_candidates_tolerant(plans(), executor)
        self.assertEqual([result.name for result in survivors], ["A", "B"])
        self.assertEqual(failures, ())

    def test_candidates_still_run_in_parallel(self):
        barrier = threading.Barrier(2, timeout=5)

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            barrier.wait()
            return outcome(
                candidate.name, model=candidate.model, strategy=candidate.strategy
            )

        survivors, failures = run_candidates_tolerant(plans(), executor)
        self.assertEqual([result.name for result in survivors], ["A", "B"])
        self.assertEqual(failures, ())

    def test_timeout_keeps_finished_candidate(self):
        release = threading.Event()

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            if candidate.name == "A":
                release.wait(timeout=5)
            return outcome(
                candidate.name, model=candidate.model, strategy=candidate.strategy
            )

        try:
            survivors, failures = run_candidates_tolerant(
                plans(), executor, timeout=0.2
            )
        finally:
            release.set()
        self.assertEqual([result.name for result in survivors], ["B"])
        self.assertEqual(
            [(failure.name, failure.error_type) for failure in failures],
            [("A", "TimeoutError")],
        )

    def test_invalid_survivor_result_fails_closed(self):
        def executor(candidate: CandidatePlan):
            if candidate.name == "A":
                raise RuntimeError("boom")
            return {"name": "B"}

        with self.assertRaisesRegex(AssemblerLayerError, "CandidateOutcome"):
            run_candidates_tolerant(plans(), executor)

    def test_invalid_pair_fails_closed(self):
        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            return outcome("A")  # both calls claim to be A

        with self.assertRaisesRegex(AssemblerLayerError, "duplicate"):
            run_candidates_tolerant(plans(), executor)

    def test_candidates_are_validated_before_running(self):
        started: list[str] = []

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            started.append(candidate.name)
            return outcome(candidate.name)

        with self.assertRaises(AssemblerLayerError):
            run_candidates_tolerant((plan("A"),), executor)
        self.assertEqual(started, [])


class ParseDecisionTest(unittest.TestCase):
    def test_simple_decision(self):
        parsed = parse_decision("DECISION: own_version\nbecause my version is better")
        self.assertEqual(parsed.decision, "own_version")
        self.assertEqual(parsed.raw, "DECISION: own_version")
        self.assertEqual(parsed.rationale, "because my version is better")
        self.assertEqual(parsed.notes, ())

    def test_conflicting_decisions(self):
        parsed = parse_decision("DECISION: own_version\nDECISION: A")
        self.assertIsNone(parsed.decision)
        self.assertIn("conflicting DECISION lines", parsed.notes)

    def test_unsupported_decision(self):
        parsed = parse_decision("DECISION: NOPE")
        self.assertIsNone(parsed.decision)
        self.assertIn("unsupported DECISION value: NOPE", parsed.notes)

    def test_missing_decision(self):
        parsed = parse_decision("just rationale")
        self.assertIsNone(parsed.decision)
        self.assertIn("no DECISION line", parsed.notes)

    def test_only_first_token_is_the_decision(self):
        parsed = parse_decision("DECISION: own_version because better")
        self.assertEqual(parsed.decision, "own_version")

    def test_marker_must_start_the_line(self):
        parsed = parse_decision("text DECISION: A")
        self.assertIsNone(parsed.decision)

    def test_empty_text_has_no_notes(self):
        parsed = parse_decision("")
        self.assertIsNone(parsed.decision)
        self.assertEqual(parsed.notes, ())

    def test_non_string_text(self):
        with self.assertRaisesRegex(AssemblerLayerError, "must be a string"):
            parse_decision(None)  # type: ignore[arg-type]


class RankCandidatesTest(unittest.TestCase):
    def test_verify_pass_beats_fail(self):
        ranking = rank_candidates((outcome("A", verdict="fail"), outcome("B")))
        self.assertEqual([entry["name"] for entry in ranking], ["B", "A"])

    def test_attempts_ascending(self):
        ranking = rank_candidates(
            (outcome("A", attempts=2), outcome("B", attempts=1))
        )
        self.assertEqual([entry["name"] for entry in ranking], ["B", "A"])

    def test_patch_size_ascending(self):
        ranking = rank_candidates(
            (outcome("A", patch=b"123456"), outcome("B", patch=b"123"))
        )
        self.assertEqual([entry["name"] for entry in ranking], ["B", "A"])

    def test_name_tiebreak(self):
        ranking = rank_candidates(
            (outcome("B", patch=b"1234"), outcome("A", patch=b"abcd"))
        )
        self.assertEqual([entry["name"] for entry in ranking], ["A", "B"])

    def test_ranking_shape(self):
        ranking = rank_candidates((outcome("A"), outcome("B", verdict="fail")))
        self.assertEqual(
            set(ranking[0]),
            {"rank", "name", "verify", "attempts", "patch_bytes"},
        )
        self.assertEqual([entry["rank"] for entry in ranking], [1, 2])


class DecideTest(unittest.TestCase):
    def test_fallback_without_assembler(self):
        decision = decide((outcome("A"), outcome("B", verdict="fail")), contract=None)
        self.assertEqual(decision.decision, "A")
        self.assertEqual(decision.source, "fallback")
        self.assertEqual(decision.final_patch_source, "A")
        self.assertEqual(decision.fallback_decision, "A")
        self.assertIn("fallback", decision.rationale)

    def test_assembler_own_version_wins_over_ranking(self):
        decision = decide(
            (outcome("A", verdict="fail"), outcome("B")),
            AssemblerOutput(
                text="DECISION: own_version\nreason", patch=b"diff --git a/x b/x\n+own\n"
            ),
            contract=None,
        )
        self.assertEqual(decision.decision, "own_version")
        self.assertEqual(decision.source, "assembler")
        self.assertEqual(decision.final_patch_source, "assembler")
        self.assertIsNone(decision.fallback_decision)
        self.assertEqual(decision.rationale, "reason")

    def test_assembler_ab_takes_are_retired_and_fall_back(self):
        """Ветка «взять чужой патч как есть» (A|B) больше не существует."""
        for text in ("DECISION: A\nreason", "DECISION: B"):
            with self.subTest(text=text):
                decision = decide(
                    (outcome("A", verdict="fail"), outcome("B")),
                    AssemblerOutput(text=text),
                    contract=None,
                )
                self.assertEqual(decision.source, "fallback")
                self.assertEqual(decision.decision, "B")
                self.assertIn("unsupported DECISION value", " ".join(decision.notes))

    def test_own_version_requires_patch(self):
        fallback = decide(
            (outcome("A"), outcome("B")),
            AssemblerOutput(text="DECISION: own_version"),
            contract=None,
        )
        self.assertEqual(fallback.source, "fallback")
        self.assertIn("own_version requires a non-empty", " ".join(fallback.notes))

    def test_a_with_patch_falls_back(self):
        decision = decide(
            (outcome("A"), outcome("B")),
            AssemblerOutput(text="DECISION: A", patch=b"diff --git a/x b/x\n+1\n"),
            contract=None,
        )
        self.assertEqual(decision.source, "fallback")
        self.assertIn("unsupported DECISION value", " ".join(decision.notes))

    def test_invalid_decisions_fall_back(self):
        for text in (
            "DECISION: NOPE",
            "DECISION: A\nDECISION: B",
            "DECISION: A;",
            "no decision here",
        ):
            with self.subTest(text=text):
                decision = decide(
                    (outcome("A"), outcome("B", verdict="fail")),
                    AssemblerOutput(text=text),
                    contract=None,
                )
                self.assertEqual(decision.source, "fallback")
                self.assertEqual(decision.decision, "A")

    def test_decision_is_data_not_a_command(self):
        decision = decide(
            (outcome("A"), outcome("B")),
            AssemblerOutput(text="DECISION: own_version\nrm -rf /\nimport os", patch=b"x"),
            contract=None,
        )
        self.assertEqual(decision.decision, "own_version")
        self.assertIn("rm -rf /", decision.rationale)
        self.assertIn("import os", decision.rationale)

    def test_assembler_model_same_as_candidate_allowed_single_model_mode(self):
        # Aligned with harness2/run_chain: assembler model may match candidates.
        decision = decide(
            (outcome("A"), outcome("B")),
            AssemblerOutput(
                text="DECISION: own_version", patch=b"own patch", model="model-a"
            ),
            contract=None,
        )
        self.assertEqual(decision.decision, "own_version")
        self.assertEqual(decision.source, "assembler")

    def test_blank_assembler_model_fails_closed(self):
        with self.assertRaisesRegex(AssemblerLayerError, "non-empty"):
            decide(
                (outcome("A"), outcome("B")),
                AssemblerOutput(
                    text="DECISION: own_version", patch=b"own patch", model="  "
                ),
                contract=None,
            )

    def test_non_assembler_output_fails_closed(self):
        with self.assertRaisesRegex(AssemblerLayerError, "AssemblerOutput"):
            decide(
                (outcome("A"), outcome("B")),
                "DECISION: own_version",  # type: ignore[arg-type]
                contract=None,
            )

    def test_non_bytes_assembler_patch_fails_closed(self):
        with self.assertRaisesRegex(AssemblerLayerError, "patch must be bytes"):
            decide(
                (outcome("A"), outcome("B")),
                AssemblerOutput(
                    text="DECISION: own_version",
                    patch="diff",  # type: ignore[arg-type]
                ),
                contract=None,
            )


class _FakeContract:
    class CandidateResult:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class AssemblerResult:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    def __init__(
        self,
        *,
        decision: str = "own_version",
        source: str = "assembler",
        final: str = "assembler",
        fallback: str | None = None,
        notes: tuple[str, ...] = (),
        exc: BaseException | None = None,
        invalid: bool = False,
    ):
        self.decision = decision
        self.source = source
        self.final = final
        self.fallback = fallback
        self.notes = notes
        self.exc = exc
        self.invalid = invalid
        self.calls: list[tuple[list, object]] = []

    def decide(self, results, assembler=None):
        self.calls.append((list(results), assembler))
        if self.exc is not None:
            raise self.exc
        if self.invalid:
            return SimpleNamespace(
                decision="NOPE",
                source="assembler",
                final_patch_source="A",
                fallback_decision=None,
            )
        return SimpleNamespace(
            decision=self.decision,
            source=self.source,
            final_patch_source=self.final,
            fallback_decision=self.fallback,
            notes=self.notes,
        )


class ContractTest(unittest.TestCase):
    def test_contract_is_called_when_provided(self):
        contract = _FakeContract(decision="own_version", final="assembler")
        decision = decide(
            (outcome("A"), outcome("B")),
            AssemblerOutput(
                text="DECISION: own_version\nbecause", patch=b"own improved patch"
            ),
            contract=contract,
        )
        self.assertEqual(decision.decision, "own_version")
        self.assertEqual(decision.final_patch_source, "assembler")
        self.assertEqual(len(contract.calls), 1)
        results, assembler = contract.calls[0]
        self.assertEqual([result.name for result in results], ["A", "B"])
        self.assertEqual(assembler.text, "DECISION: own_version\nbecause")

    def test_contract_is_optional(self):
        contract = _FakeContract()
        decide((outcome("A"), outcome("B")), contract=contract)
        results, assembler = contract.calls[0]
        self.assertIsNone(assembler)
        self.assertEqual(len(results), 2)

    def test_contract_error_fails_closed(self):
        with self.assertRaisesRegex(AssemblerLayerError, "contract rejected"):
            decide(
                (outcome("A"), outcome("B")),
                contract=_FakeContract(exc=RuntimeError("bad input")),
            )

    def test_invalid_contract_decision_fails_closed(self):
        with self.assertRaisesRegex(AssemblerLayerError, "invalid decision"):
            decide(
                (outcome("A"), outcome("B")),
                contract=_FakeContract(invalid=True),
            )

    def test_loader_matches_harness2_presence(self):
        harness2 = Path(assembler_layer.__file__).resolve().parent / "harness2.py"
        contract = load_harness2_contract()
        if harness2.is_file():
            self.assertIsNotNone(contract)
            self.assertTrue(hasattr(contract, "decide"))
        else:
            self.assertIsNone(contract)


CONTRACT_SOURCE = '''\
"""Synthetic harness2 contract for loader tests."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateResult:
    name: str
    model: str = "m"
    strategy: str = "s"
    patch: bytes = b"patch"
    verify_verdict: str = "pass"
    attempts: int = 1


@dataclass(frozen=True)
class AssemblerResult:
    text: str = ""
    model: str | None = None
    strategy: str | None = None
    patch: bytes = b""


@dataclass(frozen=True)
class AssemblyDecision:
    decision: str = "own_version"
    source: str = "assembler"
    final_patch_source: str = "assembler"
    fallback_decision: str | None = None
    notes: tuple[str, ...] = ()


def rank_candidates(results):
    return [{"rank": 1, "name": results[0].name}]


def decide(results, assembler=None):
    return AssemblyDecision()
'''


class LoadHarness2ContractTest(unittest.TestCase):
    def _write(self, directory: str, source: str = CONTRACT_SOURCE) -> Path:
        path = Path(directory) / "harness2.py"
        path.write_text(source, encoding="utf-8")
        return path

    def test_missing_module_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(load_harness2_contract(Path(tmp) / "harness2.py"))

    def test_dataclass_contract_is_imported(self):
        # dataclasses look their module up in sys.modules while executing; a
        # loader that does not register the module raises AttributeError and
        # would swallow a present contract as "absent".
        with tempfile.TemporaryDirectory() as tmp:
            contract = load_harness2_contract(self._write(tmp))
        self.assertIsNotNone(contract)
        self.assertTrue(hasattr(contract, "CandidateResult"))
        self.assertTrue(hasattr(contract, "decide"))

    def test_loaded_contract_is_used_by_decide(self):
        with tempfile.TemporaryDirectory() as tmp:
            contract = load_harness2_contract(self._write(tmp))
        with mock.patch.object(
            assembler_layer, "load_harness2_contract", return_value=contract
        ):
            decision = decide((outcome("A"), outcome("B", verdict="fail")))
        # The fallback ranking would pick A; the loaded contract returns
        # its own version (the synthetic contract's default decision).
        self.assertEqual(decision.decision, "own_version")
        self.assertEqual(decision.source, "assembler")

    def test_incomplete_contract_fails_closed(self):
        source = "def decide(results, assembler=None):\n    return None\n"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(AssemblerLayerError, "missing"):
                load_harness2_contract(self._write(tmp, source))
            self.assertNotIn("_fah_work_harness2_contract", sys.modules)

    def test_import_error_fails_closed(self):
        source = "raise RuntimeError('broken contract')\n"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(AssemblerLayerError, "failed to import"):
                load_harness2_contract(self._write(tmp, source))
            self.assertNotIn("_fah_work_harness2_contract", sys.modules)


class SelectFinalPatchTest(unittest.TestCase):
    def test_assembler_source_requires_patch(self):
        decision = AssemblerDecision(
            decision="own_version",
            source="assembler",
            final_patch_source="assembler",
            fallback_decision=None,
            rationale="",
        )
        with self.assertRaisesRegex(AssemblerLayerError, "no assembler patch"):
            select_final_patch(
                (outcome("A"), outcome("B")),
                AssemblerOutput(text="DECISION: own_version"),
                decision,
            )

    def test_candidate_source(self):
        decision = AssemblerDecision(
            decision="B",
            source="fallback",
            final_patch_source="B",
            fallback_decision="B",
            rationale="",
        )
        source, patch = select_final_patch(
            (outcome("A"), outcome("B", patch=b"diff --git a/y b/y\n+2\n")),
            None,
            decision,
        )
        self.assertEqual(source, "B")
        self.assertEqual(patch, b"diff --git a/y b/y\n+2\n")


class ReportTest(unittest.TestCase):
    def _args(self):
        outcomes = (outcome("A"), outcome("B", verdict="fail"))
        return outcomes, decide(outcomes, contract=None)

    def test_report_shape(self):
        outcomes, decision = self._args()
        report = build_candidate_report(outcomes, decision=decision)
        self.assertEqual(report["schema"], REPORT_SCHEMA)
        self.assertEqual(
            set(report),
            {
                "schema",
                "run_dir",
                "candidates",
                "assembler",
                "decision",
                "decision_source",
                "fallback_decision",
                "ranking",
                "final_patch",
            },
        )
        self.assertEqual([entry["name"] for entry in report["candidates"]], ["A", "B"])
        for candidate in report["candidates"]:
            self.assertEqual(
                set(candidate),
                {"name", "model", "strategy", "verify", "patch"},
            )
            self.assertEqual(set(candidate["patch"]), {"bytes", "lines", "sha256"})
        self.assertIsNone(report["assembler"])
        self.assertEqual(report["decision"], "A")
        self.assertEqual(report["decision_source"], "fallback")
        self.assertEqual(report["fallback_decision"], "A")
        self.assertEqual(report["final_patch"]["source"], "A")

    def test_report_assembly_merged(self):
        assembler = AssemblerOutput(
            text="DECISION: own_version\ncombine and improve both",
            patch=b"diff --git a/x b/x\n+own version\n",
        )
        outcomes = (outcome("A"), outcome("B"))
        decision = decide(outcomes, assembler, contract=None)
        report = build_candidate_report(outcomes, assembler, decision=decision)
        self.assertTrue(report["assembler"]["valid"])
        self.assertEqual(report["decision"], "own_version")
        self.assertEqual(report["final_patch"]["source"], "assembler")
        self.assertEqual(report["assembler"]["decision"], "own_version")
        self.assertIn("combine and improve both", report["assembler"]["rationale"])

    def test_report_ranking_matches_fallback(self):
        outcomes, decision = self._args()
        report = build_candidate_report(outcomes, decision=decision)
        self.assertEqual(report["ranking"][0]["name"], "A")
        self.assertEqual(report["ranking"][0]["rank"], 1)

    def test_report_does_not_leak_secrets(self):
        secret = "unit-test-secret-value-123"
        patch = f"diff --git a/x b/x\n+token={secret}\n".encode()
        outcomes = (outcome("A", patch=patch), outcome("B"))
        assembler = AssemblerOutput(
            text=f"DECISION: own_version\nrationale mentions {secret}",
            patch=b"diff --git a/x b/x\n+own work\n",
        )
        with mock.patch.dict(os.environ, {"UNIT_TEST_API_KEY": secret}):
            decision = decide(outcomes, assembler, contract=None)
            report = build_candidate_report(outcomes, assembler, decision=decision)
        blob = json.dumps(report)
        self.assertNotIn(secret, blob)
        self.assertNotIn("diff --git", blob)
        self.assertIn("***", blob)

    def test_report_is_deterministic(self):
        outcomes, decision = self._args()
        first = build_candidate_report(outcomes, decision=decision)
        second = build_candidate_report(outcomes, decision=decision)
        self.assertEqual(first, second)
        self.assertEqual(decision, decide(outcomes, contract=None))


class AssembleTest(unittest.TestCase):
    def ok(self, candidate: CandidatePlan) -> CandidateOutcome:
        return outcome(
            candidate.name, model=candidate.model, strategy=candidate.strategy
        )

    def test_assembler_choice_wins(self):
        run = assemble(
            plans(),
            self.ok,
            AssemblerOutput(
                text="DECISION: own_version\nB is cleaner", patch=b"own improved patch"
            ),
            contract=None,
        )
        self.assertEqual(run.decision.decision, "own_version")
        self.assertEqual(run.decision.source, "assembler")
        self.assertEqual(run.final_patch, b"own improved patch")
        self.assertEqual(run.report["decision"], "own_version")
        self.assertEqual(run.report["final_patch"]["source"], "assembler")

    def test_verify_pass_wins_over_candidate_name(self):
        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            return outcome(
                candidate.name,
                verdict="fail" if candidate.name == "A" else "pass",
                model=candidate.model,
                strategy=candidate.strategy,
            )

        run = assemble(plans(), executor, contract=None)
        self.assertEqual(run.decision.decision, "B")
        self.assertEqual(run.decision.source, "fallback")
        self.assertEqual(run.final_patch, outcome("B").patch)

    def test_tie_break_prefers_a_deterministically(self):
        run = assemble(plans(), self.ok, contract=None)
        self.assertEqual(run.decision.decision, "A")
        self.assertEqual(run.decision.final_patch_source, "A")
        self.assertEqual(
            [entry["name"] for entry in run.report["ranking"]], ["A", "B"]
        )
        self.assertEqual(run.final_patch, outcome("A").patch)

    def test_one_failure_uses_the_survivor(self):
        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            if candidate.name == "A":
                raise RuntimeError("boom")
            return self.ok(candidate)

        run = assemble(
            plans(),
            executor,
            AssemblerOutput(
                text="DECISION: own_version", patch=b"own improved patch"
            ),
            contract=None,
        )
        self.assertEqual(run.decision.decision, "B")
        self.assertEqual(run.decision.source, "fallback")
        self.assertEqual(run.decision.final_patch_source, "B")
        self.assertEqual(run.final_patch, outcome("B").patch)
        self.assertEqual([failure.name for failure in run.failures], ["A"])
        self.assertIn("skipped", " ".join(run.decision.notes))
        entries = {entry["name"]: entry for entry in run.report["candidates"]}
        self.assertEqual(entries["A"]["status"], "failed")
        self.assertEqual(entries["A"]["error"]["type"], "RuntimeError")
        self.assertEqual(entries["B"]["status"], "ok")
        self.assertEqual(run.report["ranking"], [])
        # Nothing to compare against: the assembler output is not consulted.
        self.assertIsNone(run.report["assembler"])

    def test_both_failures_fail_closed(self):
        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            if candidate.name == "A":
                raise RuntimeError("a boom")
            raise ValueError("b boom")

        with self.assertRaisesRegex(
            AssemblerLayerError,
            r"both candidates failed: A \(RuntimeError\), B \(ValueError\)",
        ):
            assemble(plans(), executor)

    def test_both_failures_message_is_redacted(self):
        secret = "assemble-secret-value-456"

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            raise RuntimeError(f"auth failed: {secret}")

        with mock.patch.dict(os.environ, {"ASSEMBLE_TEST_API_KEY": secret}):
            with self.assertRaises(AssemblerLayerError) as caught:
                assemble(plans(), executor)
        self.assertNotIn(secret, str(caught.exception))

    def test_run_fields_are_ab_ordered(self):
        run = assemble(plans(), self.ok, contract=None)
        self.assertIsInstance(run, AssemblyRun)
        self.assertEqual([result.name for result in run.outcomes], ["A", "B"])
        self.assertEqual(run.failures, ())


class AssemblyReportTest(unittest.TestCase):
    def test_result_and_failure_for_same_candidate_is_rejected(self):
        decision = AssemblerDecision(
            decision="A",
            source="fallback",
            final_patch_source="A",
            fallback_decision="A",
            rationale="",
        )
        failure = CandidateFailure(
            name="A", model="m", strategy="s", error_type="RuntimeError"
        )
        with self.assertRaisesRegex(AssemblerLayerError, "both result and failure"):
            build_assembly_report(
                (outcome("A"),), (failure,), decision, outcome("A").patch
            )

    def test_missing_candidate_is_rejected(self):
        decision = AssemblerDecision(
            decision="A",
            source="fallback",
            final_patch_source="A",
            fallback_decision="A",
            rationale="",
        )
        with self.assertRaisesRegex(AssemblerLayerError, "neither result nor failure"):
            build_assembly_report((outcome("A"),), (), decision, outcome("A").patch)

    def test_empty_final_patch_is_rejected(self):
        decision = AssemblerDecision(
            decision="A",
            source="fallback",
            final_patch_source="A",
            fallback_decision="A",
            rationale="",
        )
        failure = CandidateFailure(
            name="B", model="m", strategy="s", error_type="RuntimeError"
        )
        with self.assertRaisesRegex(AssemblerLayerError, "final patch is empty"):
            build_assembly_report((outcome("A"),), (failure,), decision, b"  \n")


class ArtifactTest(unittest.TestCase):
    def run_ok(self) -> AssemblyRun:
        return assemble(
            plans(),
            lambda candidate: outcome(
                candidate.name,
                model=candidate.model,
                strategy=candidate.strategy,
            ),
            contract=None,
        )

    def test_layout_and_determinism(self):
        run = self.run_ok()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            returned = write_assembly_artifact(target, run)
            self.assertEqual(returned, target)
            report_text = (target / ASSEMBLY_REPORT_FILE).read_text(encoding="utf-8")
            report = json.loads(report_text)
            self.assertEqual(report["schema"], ASSEMBLY_SCHEMA)
            self.assertEqual(report["decision"], "A")
            self.assertEqual(report["final_patch"]["source"], "A")
            self.assertEqual(
                (target / ASSEMBLY_PATCH_FILE).read_bytes(), run.final_patch
            )
            # A second write of the same run is byte-identical.
            write_assembly_artifact(target, run)
            self.assertEqual(
                (target / ASSEMBLY_REPORT_FILE).read_text(encoding="utf-8"),
                report_text,
            )

    def test_existing_artifact_is_replaced_as_a_whole(self):
        run = self.run_ok()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            target.mkdir()
            (target / "stale.txt").write_text("old", encoding="utf-8")
            write_assembly_artifact(target, run)
            self.assertFalse((target / "stale.txt").exists())
            self.assertTrue((target / ASSEMBLY_REPORT_FILE).is_file())

    def test_failure_detail_is_redacted_in_artifact(self):
        secret = "artifact-secret-value-987"

        def executor(candidate: CandidatePlan) -> CandidateOutcome:
            if candidate.name == "B":
                raise RuntimeError(f"auth failed for {secret}")
            return outcome(
                "A", model=candidate.model, strategy=candidate.strategy
            )

        with mock.patch.dict(os.environ, {"ARTIFACT_TEST_API_KEY": secret}):
            run = assemble(plans(), executor, contract=None)
            with tempfile.TemporaryDirectory() as tmp:
                target = write_assembly_artifact(Path(tmp) / "run", run)
                blob = (target / ASSEMBLY_REPORT_FILE).read_text(encoding="utf-8")
        self.assertNotIn(secret, blob)
        self.assertIn("***", blob)
        self.assertEqual(run.decision.decision, "A")

    def test_invalid_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            with self.assertRaisesRegex(AssemblerLayerError, "AssemblyRun"):
                write_assembly_artifact(target, "not a run")
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_non_mapping_report_writes_nothing(self):
        run = AssemblyRun(
            outcomes=(),
            failures=(),
            decision=AssemblerDecision(
                decision="A",
                source="fallback",
                final_patch_source="A",
                fallback_decision="A",
                rationale="",
            ),
            final_patch=b"diff --git a/x b/x\n+1\n",
            report="not a mapping",
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            with self.assertRaisesRegex(AssemblerLayerError, "mapping"):
                write_assembly_artifact(target, run)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
