"""Harness² work-side primitives: config, DECISION parsing, ranking, run dir."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import harness2  # noqa: E402


def config_document(
    *,
    a_route: str = "route-a",
    b_route: str = "route-b",
    a_strategy: str = "direct",
    b_strategy: str = "self-review",
    assembler_route: str = "route-asm",
) -> dict:
    return {
        "schema": harness2.SCHEMA,
        "candidates": [
            {"name": "A", "route": a_route, "strategy": a_strategy},
            {"name": "B", "route": b_route, "strategy": b_strategy},
        ],
        "assembler": {"route": assembler_route, "strategy": "assemble"},
    }


def chain() -> list[dict]:
    return [
        {"name": "route-a", "model": "model-a"},
        {"name": "route-b", "model": "model-b"},
        {"name": "route-asm", "model": "model-assembler"},
    ]


def candidate(
    name: str,
    *,
    model: str | None = None,
    strategy: str | None = None,
    patch: bytes = b"--- a/f\n+++ b/f\n@@ -1 +1 @@\n-old\n+new\n",
    verdict: str = "pass",
    attempts: int = 1,
) -> harness2.CandidateResult:
    return harness2.CandidateResult(
        name=name,
        model=model or f"model-{name.lower()}",
        strategy=strategy or f"strategy-{name.lower()}",
        patch=patch,
        verify_verdict=verdict,
        attempts=attempts,
    )


def two_candidates(**overrides) -> list[harness2.CandidateResult]:
    values = {
        "A": candidate("A", verdict="pass", attempts=0, patch=b"a" * 100),
        "B": candidate("B", verdict="fail", attempts=2, patch=b"b" * 50),
    }
    values.update(overrides)
    return [values["A"], values["B"]]


DECISION_RE = re.compile(r"^[ \t]*DECISION[ \t]*:[ \t]*(\S+)")


def report_view(run_dir: Path) -> tuple[str, str]:
    """Mirror fah-shell candidate_report decision rules for a written run dir.

    candidate_report.py lives in another repository, so this keeps a local
    copy of its documented rules and asserts both sides read the same
    directory the same way.
    """
    candidates = []
    for name in ("A", "B"):
        meta = json.loads((run_dir / name / "meta.json").read_text(encoding="utf-8"))
        candidates.append(
            (
                name,
                meta["verify"]["verdict"],
                meta["verify"]["attempts"],
                len((run_dir / name / "patch.diff").read_bytes()),
            )
        )
    ranking = sorted(
        candidates,
        key=lambda item: (0 if item[1] == "pass" else 1, item[2], item[3], item[0]),
    )
    fallback = ranking[0][0]

    assembler_dir = run_dir / "assembler"
    decision_path = assembler_dir / "decision.md"
    patch_path = assembler_dir / "patch.diff"
    meta_path = assembler_dir / "meta.json"
    if meta_path.exists():
        # candidate_report rejects a malformed assembler meta.json with exit 2.
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise AssertionError(f"{meta_path}: meta.json must be a JSON object")
        model = meta.get("model")
        if not isinstance(model, str) or not model.strip():
            raise AssertionError(f"{meta_path}: 'model' must be a non-empty string")
        strategy = meta.get("strategy")
        if strategy is not None and (
            not isinstance(strategy, str) or not strategy.strip()
        ):
            raise AssertionError(
                f"{meta_path}: 'strategy' must be a non-empty string when present"
            )
    if not decision_path.is_file() and not patch_path.is_file():
        return fallback, fallback
    text = decision_path.read_text(encoding="utf-8") if decision_path.is_file() else ""
    tokens = {
        match.group(1)
        for line in text.splitlines()
        if (match := DECISION_RE.match(line))
    }
    decision = next(iter(tokens)) if len(tokens) == 1 else None
    if decision is not None and decision not in harness2.DECISIONS:
        decision = None
    patch_exists = patch_path.is_file()
    patch_empty = not patch_exists or not patch_path.read_bytes().strip()
    if decision == "own_version" and not patch_empty:
        return decision, "assembler"
    return fallback, fallback


class ConfigTest(unittest.TestCase):
    def test_valid_config(self) -> None:
        config = harness2.parse_config(config_document())
        self.assertEqual([c.name for c in config.candidates], ["A", "B"])
        self.assertEqual(config.assembler.route, "route-asm")

    def test_exactly_two_candidates_required(self) -> None:
        for count in (0, 1, 3):
            with self.subTest(count=count):
                document = config_document()
                base = document["candidates"][0]
                document["candidates"] = [
                    dict(base, name=name) for name in ("A", "B", "C")[:count]
                ]
                with self.assertRaises(harness2.Harness2Error):
                    harness2.parse_config(document)

    def test_candidate_names_must_be_a_and_b(self) -> None:
        document = config_document()
        document["candidates"][1]["name"] = "C"
        with self.assertRaises(harness2.Harness2Error):
            harness2.parse_config(document)
        document = config_document()
        document["candidates"][1]["name"] = "A"
        with self.assertRaises(harness2.Harness2Error):
            harness2.parse_config(document)

    def test_candidates_need_distinct_routes_and_strategies(self) -> None:
        # Одно-модельная цепь: одинаковый route допустим, стратегия — нет.
        parsed = harness2.parse_config(config_document(b_route="route-a"))
        self.assertEqual(parsed.candidates[1].route, "route-a")
        with self.assertRaises(harness2.Harness2Error):
            harness2.parse_config(config_document(b_strategy="direct"))

    def test_unknown_strategy_fails_closed(self) -> None:
        with self.assertRaises(harness2.Harness2Error):
            harness2.parse_config(config_document(b_strategy="invented"))

    def test_assembler_route_may_match_candidate_route(self) -> None:
        # Одно-модельная цепь: assembler на том же роуте допустим.
        parsed = harness2.parse_config(config_document(assembler_route="route-a"))
        self.assertEqual(parsed.assembler.route, "route-a")

    def test_missing_fields_fail_closed(self) -> None:
        document = config_document()
        document["candidates"][0]["route"] = "  "
        with self.assertRaises(harness2.Harness2Error):
            harness2.parse_config(document)
        document = config_document()
        document["assembler"] = {}
        with self.assertRaises(harness2.Harness2Error):
            harness2.parse_config(document)

    def test_non_object_document_fails_closed(self) -> None:
        for document in ([], "x", None):
            with self.subTest(document=document):
                with self.assertRaises(harness2.Harness2Error):
                    harness2.parse_config(document)

    def test_wrong_schema_fails_closed(self) -> None:
        document = config_document()
        document["schema"] = "harness2-work/v0"
        with self.assertRaises(harness2.Harness2Error):
            harness2.parse_config(document)

    def test_candidates_must_be_a_list(self) -> None:
        document = config_document()
        document["candidates"] = 5
        with self.assertRaises(harness2.Harness2Error):
            harness2.parse_config(document)

    def test_read_config_inline_and_file(self) -> None:
        text = json.dumps(config_document())
        self.assertEqual(
            harness2.read_config(text).assembler.route, "route-asm"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "harness2.json"
            path.write_text(text, encoding="utf-8")
            self.assertEqual(
                harness2.read_config(str(path)).assembler.route, "route-asm"
            )
            self.assertEqual(
                harness2.read_config(path).assembler.route, "route-asm"
            )

    def test_read_config_rejects_bad_json_and_missing_file(self) -> None:
        for value in ("{not json", "/nonexistent/harness2.json", "   "):
            with self.subTest(value=value):
                with self.assertRaises(harness2.Harness2Error):
                    harness2.read_config(value)

    def test_read_config_rejects_huge_integer_fail_closed(self) -> None:
        # json.loads raises a plain ValueError (not JSONDecodeError) for an
        # integer literal above sys.get_int_max_str_digits(); the config
        # reader must still fail closed with Harness2Error, not a traceback.
        huge = '{"schema": ' + "1" * 5000 + "}"
        with self.assertRaises(harness2.Harness2Error):
            harness2.read_config(huge)

    def test_read_config_rejects_non_utf8_file(self) -> None:
        # A config file that is not valid UTF-8 must fail closed as
        # Harness2Error, not leak UnicodeDecodeError from read_text().
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "harness2.json"
            path.write_bytes(b"\xff\xfe")
            for value in (path, str(path)):
                with self.subTest(value=value):
                    with self.assertRaises(harness2.Harness2Error) as raised:
                        harness2.read_config(value)
                    self.assertIn("not valid UTF-8", str(raised.exception))
            # Valid multibyte UTF-8 still reads fine.
            document = config_document()
            document["comment"] = "конфиг ✓"
            path.write_text(
                json.dumps(document, ensure_ascii=False), encoding="utf-8"
            )
            self.assertEqual(harness2.read_config(path).assembler.route, "route-asm")
            self.assertEqual(
                harness2.read_config(str(path)).assembler.route, "route-asm"
            )

    def test_read_config_rejects_oversize_and_symlink_fail_closed(self) -> None:
        text = json.dumps(config_document())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "harness2.json"
            at_limit = text + " " * (harness2.MAX_CONFIG_BYTES - len(text))
            path.write_text(at_limit, encoding="utf-8")
            # Ровно на лимите — валидный конфиг читается.
            self.assertEqual(harness2.read_config(path).assembler.route, "route-asm")
            # На байт больше — Harness2Error (fail closed), не MemoryError.
            path.write_text(at_limit + " ", encoding="utf-8")
            with self.assertRaises(harness2.Harness2Error) as raised:
                harness2.read_config(path)
            self.assertIn("cannot read harness2 config", str(raised.exception))
            # Симлинк наружу не разыменовывается.
            victim = root / "victim.json"
            victim.write_text(text, encoding="utf-8")
            link = root / "link.json"
            link.symlink_to(victim)
            with self.assertRaises(harness2.Harness2Error) as raised:
                harness2.read_config(link)
            self.assertIn("cannot read harness2 config", str(raised.exception))

    def test_resolve_models(self) -> None:
        config = harness2.resolve_models(
            harness2.parse_config(config_document()), chain()
        )
        self.assertEqual([c.model for c in config.candidates], ["model-a", "model-b"])
        self.assertEqual(config.assembler.model, "model-assembler")

    def test_resolve_models_requires_known_routes(self) -> None:
        config = harness2.parse_config(config_document())
        with self.assertRaises(harness2.Harness2Error):
            harness2.resolve_models(config, chain()[:2])

    def test_resolve_models_allows_same_candidate_model(self) -> None:
        routes = chain()
        routes[1]["model"] = routes[0]["model"]
        resolved = harness2.resolve_models(
            harness2.parse_config(config_document()), routes
        )
        self.assertEqual(resolved.candidates[0].model, resolved.candidates[1].model)

    def test_resolve_models_allows_assembler_model_collision(self) -> None:
        routes = chain()
        routes[2]["model"] = routes[0]["model"]
        resolved = harness2.resolve_models(
            harness2.parse_config(config_document()), routes
        )
        self.assertEqual(resolved.assembler.model, resolved.candidates[0].model)


class DecisionParseTest(unittest.TestCase):
    def test_decision_line_is_parsed(self) -> None:
        parsed = harness2.parse_decision("DECISION: own_version\nrationale here")
        self.assertEqual(parsed.decision, "own_version")
        self.assertEqual(parsed.raw, "DECISION: own_version")
        self.assertEqual(parsed.rationale, "rationale here")
        self.assertEqual(parsed.notes, ())

    def test_all_supported_values(self) -> None:
        for value in harness2.DECISIONS:
            with self.subTest(value=value):
                self.assertEqual(
                    harness2.parse_decision(f"DECISION: {value}").decision, value
                )

    def test_conflicting_decisions_invalidate(self) -> None:
        parsed = harness2.parse_decision("DECISION: A\nDECISION: B")
        self.assertIsNone(parsed.decision)
        self.assertIn("conflicting DECISION lines", parsed.notes)

    def test_unsupported_value_is_data_not_instruction(self) -> None:
        parsed = harness2.parse_decision("DECISION: EXEC rm -rf /")
        self.assertIsNone(parsed.decision)
        self.assertIn("unsupported DECISION value: EXEC", parsed.notes)
        # The raw line is kept verbatim; nothing is executed or stripped.
        self.assertEqual(parsed.raw, "DECISION: EXEC rm -rf /")

    def test_decision_must_start_the_line(self) -> None:
        parsed = harness2.parse_decision("rationale says DECISION: A is fine")
        self.assertIsNone(parsed.decision)
        self.assertIn("no DECISION line", parsed.notes)

    def test_empty_text_has_no_notes(self) -> None:
        parsed = harness2.parse_decision("")
        self.assertIsNone(parsed.decision)
        self.assertEqual(parsed.notes, ())

    def test_first_token_only(self) -> None:
        parsed = harness2.parse_decision("DECISION: own_version # trailing words")
        self.assertEqual(parsed.decision, "own_version")

    def test_declared_contract_is_own_version_only(self) -> None:
        # The agent workflow pins fah-shell candidate_report.py to a commit
        # whose DECISIONS contract is ("own_version",). The work-side mirror
        # must match so the bench never rejects the assembler contract, and
        # the retired A|B|MERGED|REWRITTEN values stay unsupported data.
        self.assertEqual(harness2.DECISIONS, ("own_version",))
        for stale in ("A", "B", "MERGED", "REWRITTEN"):
            with self.subTest(stale=stale):
                parsed = harness2.parse_decision(f"DECISION: {stale}")
                self.assertIsNone(parsed.decision)
                self.assertTrue(
                    any(
                        note.startswith(
                            f"unsupported DECISION value: {stale}"
                        )
                        for note in parsed.notes
                    ),
                    parsed.notes,
                )


class RankingTest(unittest.TestCase):
    def test_verify_pass_beats_fail(self) -> None:
        ranking = harness2.rank_candidates(two_candidates())
        self.assertEqual([row["name"] for row in ranking], ["A", "B"])

    def test_attempts_then_size_then_name(self) -> None:
        results = [
            candidate("A", verdict="pass", attempts=3, patch=b"a" * 10),
            candidate("B", verdict="pass", attempts=1, patch=b"b" * 90),
        ]
        self.assertEqual(
            [row["name"] for row in harness2.rank_candidates(results)], ["B", "A"]
        )
        results = [
            candidate("A", verdict="pass", attempts=1, patch=b"a" * 90),
            candidate("B", verdict="pass", attempts=1, patch=b"b" * 10),
        ]
        self.assertEqual(
            [row["name"] for row in harness2.rank_candidates(results)], ["B", "A"]
        )
        results = [
            candidate("B", verdict="pass", attempts=1, patch=b"b" * 10),
            candidate("A", verdict="pass", attempts=1, patch=b"a" * 10),
        ]
        self.assertEqual(
            [row["name"] for row in harness2.rank_candidates(results)], ["A", "B"]
        )

    def test_ranking_is_order_independent(self) -> None:
        first = harness2.rank_candidates(two_candidates())
        second = harness2.rank_candidates(list(reversed(two_candidates())))
        self.assertEqual(first, second)


class ResultsValidationTest(unittest.TestCase):
    def test_exactly_two_results_required(self) -> None:
        # The error must be the count check, not the name/duplicate checks.
        for results in (
            [],
            [candidate("A")],
            [candidate("A"), candidate("B"), candidate("B")],
        ):
            with self.subTest(count=len(results)):
                with self.assertRaises(harness2.Harness2Error) as raised:
                    harness2.validate_results(results)
                self.assertIn("exactly 2 candidate results", str(raised.exception))

    def test_duplicate_names_fail_closed(self) -> None:
        with self.assertRaises(harness2.Harness2Error):
            harness2.validate_results([candidate("A"), candidate("A")])

    def test_empty_patch_allowed_as_noop(self) -> None:
        # No-op допустим: задача уже удовлетворена, реальных изменений нет.
        # Раньше это маскировалось утёкшим harness-state.json в патче.
        for patch in (b"", b"  \n"):
            with self.subTest(patch=patch):
                ordered = harness2.validate_results(
                    two_candidates(A=candidate("A", patch=patch))
                )
                self.assertEqual([r.name for r in ordered], ["A", "B"])

    def test_same_model_or_strategy_fails_closed(self) -> None:
        # Одна модель у обоих кандидатов допустима (одно-модельная цепь,
        # кандидаты различаются стратегией); одинаковые стратегии — отказ.
        ordered = harness2.validate_results(
            [candidate("A", model="same"), candidate("B", model="same")]
        )
        self.assertEqual([r.name for r in ordered], ["A", "B"])
        with self.assertRaises(harness2.Harness2Error):
            harness2.validate_results(
                [candidate("A", strategy="same"), candidate("B", strategy="same")]
            )

    def test_whitespace_variants_are_the_same_model_or_strategy(self) -> None:
        # Стратегия: whitespace-варианты равны — отказ. Модель: совпадение
        # допустимо (одно-модельная цепь), варианты проходят валидацию.
        for left, right in (
            ("model-x ", "model-x"),
            ("\tmodel-x\n", "model-x"),
            ("model-x", " model-x "),
        ):
            with self.subTest(model=(left, right)):
                ordered = harness2.validate_results(
                    [
                        candidate("A", model=left),
                        candidate("B", model=right),
                    ]
                )
                self.assertEqual([r.name for r in ordered], ["A", "B"])
        for field in ("strategy",):
            for left, right in (
                (f"{field}-x ", f"{field}-x"),
                (f"\t{field}-x\n", f"{field}-x"),
                (f"{field}-x", f" {field}-x "),
            ):
                with self.subTest(field=field, left=left, right=right):
                    with self.assertRaises(harness2.Harness2Error):
                        harness2.validate_results(
                            [
                                candidate("A", **{field: left}),
                                candidate("B", **{field: right}),
                            ]
                        )

    def test_bad_verify_and_attempts_fail_closed(self) -> None:
        for kwargs in ({"verdict": "maybe"}, {"attempts": -1}, {"attempts": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(harness2.Harness2Error):
                    harness2.validate_results(
                        two_candidates(A=candidate("A", **kwargs))
                    )

    def test_empty_model_or_strategy_fails_closed(self) -> None:
        for kwargs in ({"model": "  "}, {"strategy": "  "}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(harness2.Harness2Error):
                    harness2.validate_results(
                        two_candidates(A=candidate("A", **kwargs))
                    )


class ExitStatusTest(unittest.TestCase):
    def test_exit_2_for_invalid_inputs(self) -> None:
        for count in (0, 1, 3):
            document = config_document()
            base = document["candidates"][0]
            document["candidates"] = [
                dict(base, name=name) for name in ("A", "B", "C")[:count]
            ]
            with self.subTest(case="candidates", count=count):
                self.assertEqual(
                    harness2.exit_status(harness2.parse_config, document), 2
                )
        # Одинаковая модель допустима (одно-модельная цепь). Пустой патч
        # (no-op) тоже допустим. Одинаковая стратегия — нет.
        self.assertEqual(
            harness2.exit_status(
                harness2.validate_results,
                [candidate("A", model="same"), candidate("B", model="same")],
            ),
            0,
        )
        self.assertEqual(
            harness2.exit_status(
                harness2.validate_results,
                two_candidates(A=candidate("A", patch=b"")),
            ),
            0,
        )
        for results in (
            [candidate("A", strategy="same"), candidate("B", strategy="same")],
        ):
            with self.subTest(results=results):
                self.assertEqual(
                    harness2.exit_status(harness2.validate_results, results), 2
                )
        routes = chain()
        routes[1]["model"] = routes[0]["model"]
        self.assertEqual(
            harness2.exit_status(
                harness2.resolve_models,
                harness2.parse_config(config_document()),
                routes,
            ),
            0,
        )

    def test_exit_0_for_valid_input(self) -> None:
        self.assertEqual(
            harness2.exit_status(harness2.parse_config, config_document()), 0
        )
        self.assertEqual(harness2.Harness2Error("boom").exit_code, 2)


class DecideTest(unittest.TestCase):
    def test_valid_own_version_wins(self) -> None:
        decision = harness2.decide(
            two_candidates(),
            harness2.AssemblerResult(
                text="DECISION: own_version", patch=b"own improved patch"
            ),
        )
        self.assertEqual(decision.decision, "own_version")
        self.assertEqual(decision.source, "assembler")
        self.assertEqual(decision.final_patch_source, "assembler")
        self.assertIsNone(decision.fallback_decision)

    def test_assembler_ab_takes_are_retired_and_fall_back(self) -> None:
        """Ветка «взять чужой патч как есть» (A|B) больше не существует."""
        for value in ("A", "B"):
            with self.subTest(value=value):
                decision = harness2.decide(
                    two_candidates(),
                    harness2.AssemblerResult(text=f"DECISION: {value}"),
                )
                self.assertEqual(decision.source, "fallback")
                self.assertEqual(decision.decision, "A")  # A also happens to be rank 1
                self.assertIn("unsupported DECISION value", " ".join(decision.notes))

    def test_own_version_requires_patch(self) -> None:
        decision = harness2.decide(
            two_candidates(),
            harness2.AssemblerResult(text="DECISION: own_version"),
        )
        self.assertEqual(decision.source, "fallback")
        self.assertIn(
            "DECISION own_version requires a non-empty assembler patch", decision.notes
        )

    def test_invalid_decision_falls_back_to_rank(self) -> None:
        decision = harness2.decide(
            two_candidates(), harness2.AssemblerResult(text="DECISION: RUN rm -rf /")
        )
        self.assertEqual(decision.source, "fallback")
        self.assertEqual(decision.decision, "A")
        self.assertEqual(decision.fallback_decision, "A")

    def test_missing_assembler_falls_back(self) -> None:
        decision = harness2.decide(two_candidates())
        self.assertEqual(decision.source, "fallback")
        self.assertEqual(decision.decision, "A")

    def test_assembler_model_collision_allowed_single_model(self) -> None:
        # Одно-модельная цепь: модель assembler может совпадать.
        decision = harness2.decide(
            two_candidates(),
            harness2.AssemblerResult(
                text="DECISION: own_version", patch=b"own", model="model-a"
            ),
        )
        self.assertEqual(decision.decision, "own_version")

    def test_assembler_model_collision_after_strip_allowed(self) -> None:
        decision = harness2.decide(
            two_candidates(),
            harness2.AssemblerResult(
                text="DECISION: own_version", patch=b"own", model=" model-a\t"
            ),
        )
        self.assertEqual(decision.decision, "own_version")

    def test_assembler_text_and_patch_types_fail_closed(self) -> None:
        # Wrong types must be Harness2Error, not AttributeError.
        for kwargs in (
            {"text": None},
            {"text": 5},
            {"patch": "not-bytes"},
            {"patch": None},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(harness2.Harness2Error):
                    harness2.decide(
                        two_candidates(), harness2.AssemblerResult(**kwargs)
                    )

    def test_select_final_patch(self) -> None:
        results = two_candidates()
        decision = harness2.decide(results)
        self.assertEqual(
            harness2.select_final_patch(results, None, decision)[0], "A"
        )
        assembler = harness2.AssemblerResult(
            text="DECISION: own_version", patch=b"own improved"
        )
        decision = harness2.decide(results, assembler)
        self.assertEqual(
            harness2.select_final_patch(results, assembler, decision),
            ("assembler", b"own improved"),
        )


class RunDirTest(unittest.TestCase):
    def test_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "harness2"
            assembler = harness2.AssemblerResult(
                text="DECISION: own_version\nmy improved version",
                model="model-assembler",
                strategy="assemble",
                patch=b"own improved patch",
            )
            decision = harness2.write_run_dir(
                run_dir, two_candidates(), assembler
            )
            self.assertEqual(decision.final_patch_source, "assembler")
            self.assertEqual(
                sorted(path.name for path in run_dir.iterdir()),
                ["A", "B", "assembler"],
            )
            meta_a = json.loads((run_dir / "A" / "meta.json").read_text())
            self.assertEqual(
                meta_a,
                {
                    "model": "model-a",
                    "strategy": "strategy-a",
                    "verify": {"verdict": "pass", "attempts": 0},
                },
            )
            self.assertEqual((run_dir / "A" / "patch.diff").read_bytes(), b"a" * 100)
            self.assertEqual(
                (run_dir / "assembler" / "patch.diff").read_bytes(), b"own improved patch"
            )
            meta_asm = json.loads((run_dir / "assembler" / "meta.json").read_text())
            self.assertEqual(meta_asm, {"model": "model-assembler", "strategy": "assemble"})

    def test_meta_fields_are_written_stripped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "harness2"
            results = [
                candidate("A", model=" model-a ", strategy=" strategy-a\t"),
                candidate("B", model="model-b\n", strategy="\tstrategy-b "),
            ]
            harness2.write_run_dir(
                run_dir,
                results,
                harness2.AssemblerResult(
                    text="DECISION: own_version",
                    model=" model-assembler ",
                    strategy=" assemble\n",
                ),
            )
            meta_a = json.loads((run_dir / "A" / "meta.json").read_text())
            self.assertEqual(meta_a["model"], "model-a")
            self.assertEqual(meta_a["strategy"], "strategy-a")
            meta_b = json.loads((run_dir / "B" / "meta.json").read_text())
            self.assertEqual(meta_b["model"], "model-b")
            self.assertEqual(meta_b["strategy"], "strategy-b")
            meta_asm = json.loads((run_dir / "assembler" / "meta.json").read_text())
            self.assertEqual(
                meta_asm, {"model": "model-assembler", "strategy": "assemble"}
            )
            # candidate_report отклонит own_version без патча и уйдёт в fallback.
            self.assertEqual(report_view(run_dir), ("A", "A"))

    def test_own_version_writes_assembler_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "harness2"
            harness2.write_run_dir(
                run_dir,
                two_candidates(),
                harness2.AssemblerResult(
                    text="DECISION: own_version\nbetter than both",
                    patch=b"own improved patch",
                    model="model-assembler",
                ),
            )
            self.assertEqual(
                (run_dir / "assembler" / "patch.diff").read_bytes(), b"own improved patch"
            )
            self.assertTrue((run_dir / "assembler" / "decision.md").exists())
            self.assertEqual(report_view(run_dir), ("own_version", "assembler"))

    def test_ab_decision_writes_no_assembler_patch(self) -> None:
        """Старая ветка A|B невалидна: решение отклонено, патч сохраняется."""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "harness2"
            decision = harness2.write_run_dir(
                run_dir,
                two_candidates(),
                harness2.AssemblerResult(
                    text="DECISION: B", patch=b"stray patch", model="model-assembler"
                ),
            )
            self.assertEqual(decision.source, "fallback")
            self.assertTrue((run_dir / "assembler" / "patch.diff").exists())
            self.assertTrue((run_dir / "assembler" / "decision.md").exists())

    def test_run_dir_semantics_match_candidate_report(self) -> None:
        assembler_cases = [
            None,
            harness2.AssemblerResult(
                text="DECISION: own_version", patch=b"own improved"
            ),
            harness2.AssemblerResult(text="DECISION: own_version"),
            harness2.AssemblerResult(text="DECISION: A"),
            harness2.AssemblerResult(text="DECISION: B"),
            harness2.AssemblerResult(text="DECISION: MERGED", patch=b"merged"),
            harness2.AssemblerResult(text="DECISION: REWRITTEN", patch=b"rewritten"),
            harness2.AssemblerResult(text="DECISION: A", patch=b"unexpected"),
            harness2.AssemblerResult(text="DECISION: B", patch=b"unexpected"),
            harness2.AssemblerResult(text="DECISION: RUN rm -rf /"),
            harness2.AssemblerResult(text="DECISION: A\nDECISION: B"),
            harness2.AssemblerResult(text="", patch=b"orphan"),
            harness2.AssemblerResult(text="rationale says DECISION: A"),
        ]
        # B wins the ranking, so a wrongly accepted A|B declaration diverges.
        results = [
            candidate("A", verdict="fail", attempts=8, patch=b"a" * 100),
            candidate("B", verdict="pass", attempts=2, patch=b"b" * 50),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for index, assembler in enumerate(assembler_cases):
                with self.subTest(case=index, assembler=assembler):
                    run_dir = Path(tmp) / f"case-{index}"
                    decision = harness2.write_run_dir(run_dir, results, assembler)
                    self.assertEqual(
                        (decision.decision, decision.final_patch_source),
                        report_view(run_dir),
                    )

    def test_rejected_ab_decision_keeps_assembler_patch(self) -> None:
        results = [
            candidate("A", verdict="fail", attempts=8, patch=b"a" * 100),
            candidate("B", verdict="pass", attempts=2, patch=b"b" * 50),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "harness2"
            decision = harness2.write_run_dir(
                run_dir,
                results,
                harness2.AssemblerResult(text="DECISION: A", patch=b"unexpected"),
            )
            self.assertEqual(decision.source, "fallback")
            self.assertEqual(decision.decision, "B")
            self.assertEqual(
                (run_dir / "assembler" / "patch.diff").read_bytes(), b"unexpected"
            )
            self.assertEqual(report_view(run_dir), ("B", "B"))

    def test_invalid_results_write_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "harness2"
            with self.assertRaises(harness2.Harness2Error):
                harness2.write_run_dir(
                    run_dir, [candidate("A"), candidate("A")]
                )
            self.assertFalse(run_dir.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_secrets_are_redacted_in_text_fields(self) -> None:
        secret = "supersecretvalue123"
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"HARNESS2_TEST_TOKEN": secret}
        ):
            run_dir = Path(tmp) / "harness2"
            results = [
                candidate("A", model=f"model-{secret}"),
                candidate("B"),
            ]
            harness2.write_run_dir(
                run_dir,
                results,
                harness2.AssemblerResult(
                    text=f"DECISION: own_version\n{secret}", patch=b"own patch"
                ),
            )
            for path in (
                run_dir / "A" / "meta.json",
                run_dir / "assembler" / "decision.md",
            ):
                with self.subTest(path=path.name):
                    self.assertNotIn(secret, path.read_text())
                    self.assertIn("***", path.read_text())

    def test_assembler_strategy_meta_is_accepted_by_candidate_report(self) -> None:
        # candidate_report exits 2 on a present-but-blank assembler strategy, so
        # harness2 must either fail closed or write a normalized value.
        for strategy in (None, "assemble", " assemble ", "\tassemble\n"):
            with self.subTest(strategy=strategy):
                with tempfile.TemporaryDirectory() as tmp:
                    run_dir = Path(tmp) / "harness2"
                    harness2.write_run_dir(
                        run_dir,
                        two_candidates(),
                        harness2.AssemblerResult(
                            text="DECISION: own_version",
                            patch=b"own improved patch",
                            model="model-assembler",
                            strategy=strategy,
                        ),
                    )
                    meta = json.loads(
                        (run_dir / "assembler" / "meta.json").read_text()
                    )
                    if strategy is None:
                        self.assertNotIn("strategy", meta)
                    else:
                        self.assertEqual(meta["strategy"], "assemble")
                    # report_view mirrors candidate_report's meta validation.
                    self.assertEqual(report_view(run_dir), ("own_version", "assembler"))

        for strategy in ("", "   ", "\t\n", 123):
            with self.subTest(strategy=strategy):
                with tempfile.TemporaryDirectory() as tmp:
                    run_dir = Path(tmp) / "harness2"
                    with self.assertRaises(harness2.Harness2Error):
                        harness2.write_run_dir(
                            run_dir,
                            two_candidates(),
                            harness2.AssemblerResult(
                                text="DECISION: own_version",
                                model="model-assembler",
                                strategy=strategy,
                            ),
                        )
                    self.assertFalse(run_dir.exists())

    def test_report_patch_source(self) -> None:
        report = {
            "schema": harness2.REPORT_SCHEMA,
            "final_patch": {"source": "assembler"},
        }
        self.assertEqual(harness2.report_patch_source(report), "assembler")
        for broken in (
            {},
            {"schema": "other", "final_patch": {"source": "A"}},
            {"schema": harness2.REPORT_SCHEMA},
            {"schema": harness2.REPORT_SCHEMA, "final_patch": {"source": "C"}},
        ):
            with self.subTest(report=broken):
                with self.assertRaises(harness2.Harness2Error):
                    harness2.report_patch_source(broken)


class StrategyTest(unittest.TestCase):
    def test_known_strategies(self) -> None:
        self.assertEqual(harness2.strategy_prompt("direct"), "")
        self.assertTrue(harness2.strategy_prompt("self-review"))

    def test_unknown_strategy_fails_closed(self) -> None:
        with self.assertRaises(harness2.Harness2Error):
            harness2.strategy_prompt("invented")


if __name__ == "__main__":
    unittest.main()
