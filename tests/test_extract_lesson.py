"""Регрессия: харнес сам извлекает уроки из артефакта прогона (P1.1).

Сеть не используется: NVIDIA NIM и GitHub API подменены заглушками.
Проверяются: сборка пакета фактов, fail-closed разбор ответа модели,
валидация по схеме structured_memory, карантин невалидного урока,
отсутствие URL/секретов в тексте урока и max_tokens в payload.
"""
from __future__ import annotations

import io
import json
import urllib.request
import os
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import extract_lesson as extractor  # noqa: E402

RUN_ID = "46933134418"
TARGET = "sandbox"
ISSUE = 13

META = {
    "target": TARGET,
    "issue": ISSUE,
    "base_sha": "fa5168a1c0de",
    "created_at": "2026-12-08T10:00:00+00:00",
    "status": "success",
    "route": "minimax",
    "provider": "nvidia",
    "model": "minimaxai/minimax-m3.1-flash",
    "patch_sha256": "abc123",
    "files": ["src/main.tsx", "vite.config.ts"],
    "error": None,
    "attempts": [
        {
            "kind": "preflight",
            "route": "kimi",
            "model": "moonshotai/kimi-k3.1-pro",
            "exit": 0,
            "duration_s": 1.5,
        },
        {
            "kind": "route",
            "route": "minimax",
            "model": "minimaxai/minimax-m3.1-flash",
            "exit": 0,
            "duration_s": 120.0,
            "error": None,
            "verify": [
                {"name": "unit-tests", "ok": True, "duration_s": 12.3, "error": None}
            ],
        },
    ],
    "subagents": {"calls": 2, "failed": 0},
}

ANSWER = "Собран Vite-бандл, страница отдаёт dist вместо исходников."


def valid_lesson(**updates):
    data = {
        "id": "pages-source-only-deploy",
        "target": TARGET,
        "task_type": "frontend-deploy",
        "language": "typescript",
        "symptom": "Страница отдаёт исходный index.html вместо собранного бандла",
        "cause": "В репозитории не было deploy-workflow, Pages собирал исходники",
        "action": "Проверять production HTML до merge и доставлять workflow PR'ом",
        "verify_evidence": "Проверка unit-tests прошла, production HTML без /src/main.tsx",
        "evidence_contrast": "До: страница отдавала index.html с /src/main.tsx; после: отдаёт dist",
        "source_run": f"run-{RUN_ID}",
        "source_issue": ISSUE,
        "created_at": "2026-12-08T10:00:00+00:00",
        "ttl_days": 180,
        "outcomes": {"successes": 1, "failures": 0},
    }
    data.update(updates)
    return data


def write_artifact(directory: Path, meta=None) -> Path:
    artifact = directory / "harness-output"
    artifact.mkdir(parents=True, exist_ok=True)
    (artifact / "meta.json").write_text(
        json.dumps(meta if meta is not None else META, ensure_ascii=False),
        encoding="utf-8",
    )
    (artifact / "route-minimax-answer.md").write_text(ANSWER, encoding="utf-8")
    (artifact / "usage-minimax.json").write_text(
        json.dumps({"model": "minimaxai/minimax-m3.1-flash", "api_calls": 3, "total_tokens": 1200}),
        encoding="utf-8",
    )
    return artifact


class FakeGitHub:
    """Заглушка GitHub API: run + артефакт из локальной директории."""

    def __init__(self, artifact: Path, run=None) -> None:
        self.artifact = artifact
        self.run = run if run is not None else {
            "name": f"agent {TARGET} issue-{ISSUE}",
            "conclusion": "success",
            "run_started_at": "2026-12-08T09:00:00Z",
            "updated_at": "2026-12-08T10:05:00Z",
        }
        self.downloaded: list[tuple[str, str, str]] = []

    def get_run(self, repo: str, run_id: str) -> dict:
        self.downloaded.append(("run", repo, run_id))
        return dict(self.run)

    def download_artifact_named(self, repo: str, run_id: str, name: str, dest: Path) -> Path:
        self.downloaded.append(("artifact", repo, f"{run_id}:{name}"))
        dest.mkdir(parents=True, exist_ok=True)
        for item in self.artifact.iterdir():
            (dest / item.name).write_bytes(item.read_bytes())
        return dest


class NIMStub:
    """Заглушка NVIDIA chat-completions: отдаёт заготовленный ответ."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.payloads: list[dict] = []

    def __call__(self, url, payload, headers, timeout):
        self.payloads.append(payload)
        return {"choices": [{"message": {"content": self.content}}]}


class FactsPackageTest(unittest.TestCase):
    def test_facts_contain_route_attempts_wall_files_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = write_artifact(Path(tmp))
            facts = extractor.build_facts(artifact, run_id=RUN_ID)
        self.assertEqual(facts["run_id"], RUN_ID)
        self.assertEqual(facts["target"], TARGET)
        self.assertEqual(facts["issue"], ISSUE)
        self.assertEqual(facts["status"], "success")
        self.assertEqual(facts["route"], "minimax")
        self.assertEqual(facts["model"], "minimaxai/minimax-m3.1-flash")
        self.assertEqual(facts["files"], ["src/main.tsx", "vite.config.ts"])
        self.assertEqual(len(facts["attempts"]), 2)
        self.assertEqual(facts["attempts"][0]["kind"], "preflight")
        self.assertEqual(facts["attempts"][1]["route"], "minimax")
        self.assertEqual(facts["attempts"][1]["duration_s"], 120.0)
        # Без run-данных wall = сумма длительностей попыток (1.5 + 120.0).
        self.assertEqual(facts["wall_seconds"], 121.5)
        self.assertEqual(facts["verify_evidence"], [
            {"name": "unit-tests", "ok": True, "duration_s": 12.3, "error": None}
        ])
        self.assertIn("Vite", facts["final_summary"])
        self.assertEqual(facts["usage"][0]["api_calls"], 3)

    def test_facts_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = write_artifact(Path(tmp))
            first = extractor.build_facts(artifact, run_id=RUN_ID)
            second = extractor.build_facts(artifact, run_id=RUN_ID)
        self.assertEqual(first, second)

    def test_missing_meta_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty"
            empty.mkdir()
            with self.assertRaises(extractor.ExtractError):
                extractor.build_facts(empty)

    def test_secret_in_artifact_error_is_redacted(self) -> None:
        meta = json.loads(json.dumps(META))
        meta["error"] = "auth failed: nvapi-abcdefghijklmnopqrstuvwxyz012345"
        with tempfile.TemporaryDirectory() as tmp:
            artifact = write_artifact(Path(tmp), meta=meta)
            facts = extractor.build_facts(artifact, run_id=RUN_ID)
        self.assertNotIn("nvapi-", facts["error"])
        self.assertIn("***", facts["error"])

    def test_oversized_meta_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp)
            payload = json.dumps(META) + " " * extractor.MAX_JSON_BYTES
            (artifact / "meta.json").write_text(payload, encoding="utf-8")
            with self.assertRaises(extractor.ExtractError) as raised:
                extractor.build_facts(artifact)
            self.assertIn("cannot read JSON", str(raised.exception))

            # Ровно на лимите — валидный meta.json читается как обычно.
            at_limit = json.dumps(META)
            at_limit += " " * (extractor.MAX_JSON_BYTES - len(at_limit))
            (artifact / "meta.json").write_text(at_limit, encoding="utf-8")
            facts = extractor.build_facts(artifact, run_id=RUN_ID)
            self.assertEqual(facts["status"], "success")

    def test_oversized_usage_and_state_are_skipped_not_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            (artifact / "usage-big.json").write_text(
                json.dumps({"api_calls": 9}) + " " * extractor.MAX_JSON_BYTES,
                encoding="utf-8",
            )
            # usage — справочный факт: огромный файл пропускается, не роняет.
            facts = extractor.build_facts(artifact, run_id=RUN_ID)
            self.assertEqual(
                [row["file"] for row in facts["usage"]], ["usage-minimax.json"]
            )
            self.assertEqual(facts["usage"][0]["api_calls"], 3)

    def test_symlinked_meta_and_answer_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "artifact"
            artifact.mkdir()
            victim = root / "victim.json"
            victim.write_text(json.dumps({**META, "route": "victim"}), encoding="utf-8")
            (artifact / "meta.json").symlink_to(victim)
            with self.assertRaises(extractor.ExtractError):
                extractor.build_facts(artifact)

            # Симлинк answer.md наружу не читается: final_summary пуст.
            answer_victim = root / "victim.md"
            answer_victim.write_text("SECRET-VICTIM-SUMMARY", encoding="utf-8")
            meta = json.loads(json.dumps(META))
            artifact2 = write_artifact(root / "a2", meta=meta)
            for p in artifact2.glob("route-*-answer.md"):
                p.unlink()
            (artifact2 / "route-minimax-answer.md").symlink_to(answer_victim)
            facts = extractor.build_facts(artifact2, run_id=RUN_ID)
            self.assertEqual(facts["final_summary"], "")
            # Огромный answer.md не читается целиком: лимит → пропуск
            # (state в artifact2 нет → сводка пустая, секрет не утёк).
            (artifact2 / "route-minimax-answer.md").unlink()
            (artifact2 / "route-minimax-answer.md").write_text(
                "A" * (extractor.MAX_ANSWER_BYTES + 1), encoding="utf-8"
            )
            facts = extractor.build_facts(artifact2, run_id=RUN_ID)
            self.assertEqual(facts["final_summary"], "")


class FailClosedParsingTest(unittest.TestCase):
    def test_garbage_empty_and_non_json_are_rejected(self) -> None:
        for raw in (
            "",
            "   ",
            "Извините, не могу выполнить запрос",
            "{not json",
            "```json\n{\"lessons\": []}\n```",
            "[1, 2, 3]",
            "{\"lessons\": []}",
            "{\"lessons\": \"ничего\"}",
        ):
            with self.subTest(raw=raw), self.assertRaises(extractor.ExtractError):
                extractor.parse_lessons(raw)

    def test_valid_response_is_parsed(self) -> None:
        parsed = extractor.parse_lessons(json.dumps({"lessons": [valid_lesson()]}))
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["id"], "pages-source-only-deploy")

    def test_empty_nim_answer_is_error(self) -> None:
        stub = NIMStub("")
        original = extractor.post_json
        extractor.post_json = stub
        try:
            with self.assertRaises(extractor.ExtractError):
                extractor.call_nvidia("facts", model="m", api_key="k")
        finally:
            extractor.post_json = original


class SchemaValidationTest(unittest.TestCase):
    def test_valid_lesson_passes(self) -> None:
        lesson, error = extractor.validate_lesson(
            valid_lesson(), run_id=RUN_ID, issue=ISSUE, target=TARGET
        )
        self.assertIsNone(error)
        self.assertIsNotNone(lesson)
        assert lesson is not None
        self.assertEqual(lesson["id"], "pages-source-only-deploy")

    def test_schema_violations_are_rejected(self) -> None:
        cases = {
            "missing field": {k: v for k, v in valid_lesson().items() if k != "cause"},
            "unknown field": valid_lesson(extra="x"),
            "bad id": valid_lesson(id="Bad ID!"),
            "empty text": valid_lesson(action="   "),
            "too long": valid_lesson(action="x" * 900),
            "naive created_at": valid_lesson(created_at="2026-12-08T10:00:00"),
            "bad ttl": valid_lesson(ttl_days=0),
            "bad issue": valid_lesson(source_issue="тринадцать"),
            "bad outcomes": valid_lesson(outcomes={"successes": -1}),
            "no contrast": valid_lesson(evidence_contrast=""),
        }
        for name, raw in cases.items():
            with self.subTest(case=name):
                lesson, error = extractor.validate_lesson(
                    raw, run_id=RUN_ID, issue=ISSUE, target=TARGET
                )
                self.assertIsNone(lesson)
                self.assertTrue(error)

    def test_lesson_must_match_run_facts(self) -> None:
        lesson, error = extractor.validate_lesson(
            valid_lesson(source_run="run-1"), run_id=RUN_ID, issue=ISSUE, target=TARGET
        )
        self.assertIsNone(lesson)
        self.assertIn("source_run", error or "")

        lesson, error = extractor.validate_lesson(
            valid_lesson(source_issue=999), run_id=RUN_ID, issue=ISSUE, target=TARGET
        )
        self.assertIsNone(lesson)
        self.assertIn("source_issue", error or "")

        lesson, error = extractor.validate_lesson(
            valid_lesson(target="other"), run_id=RUN_ID, issue=ISSUE, target=TARGET
        )
        self.assertIsNone(lesson)
        self.assertIn("target", error or "")

        # F2: подстрочное совпадение не считается ссылкой на прогон:
        # run-1<RUN_ID> содержит RUN_ID, но относится к другому прогону.
        lesson, error = extractor.validate_lesson(
            valid_lesson(source_run=f"run-1{RUN_ID}"),
            run_id=RUN_ID,
            issue=ISSUE,
            target=TARGET,
        )
        self.assertIsNone(lesson)
        self.assertIn("source_run", error or "")

        # Нормализация run-<id> ≡ <id>: голый id принимается.
        lesson, error = extractor.validate_lesson(
            valid_lesson(source_run=RUN_ID),
            run_id=RUN_ID,
            issue=ISSUE,
            target=TARGET,
        )
        self.assertIsNone(error)
        self.assertIsNotNone(lesson)


class ProvenanceStampTest(unittest.TestCase):
    """T123: провенанс урока проставляется из FACTS (fah-work#67, fah-shell#45)."""

    def _extract(self, root: Path, artifact: Path, lesson: dict | None = None, **kwargs):
        stub = NIMStub(
            json.dumps({"lessons": [lesson if lesson is not None else valid_lesson()]})
        )
        original = extractor.post_json
        extractor.post_json = stub
        try:
            return extractor.extract_lesson(
                artifact_dir=artifact,
                out_path=root / "draft.json",
                quarantine_dir=root / "quarantine",
                api_key="test-key",
                **kwargs,
            )
        finally:
            extractor.post_json = original

    def test_provenance_from_facts_has_run_and_issue(self) -> None:
        self.assertEqual(
            extractor.provenance_from_facts({"run_id": RUN_ID, "issue": ISSUE}),
            {"run": f"run-{RUN_ID}", "issue": ISSUE},
        )

    def test_run_reference_is_normalized(self) -> None:
        prefixed = extractor.provenance_from_facts(
            {"run_id": f"run-{RUN_ID}", "issue": ISSUE}
        )
        plain = extractor.provenance_from_facts({"run_id": RUN_ID, "issue": ISSUE})
        self.assertEqual(prefixed, plain)
        self.assertEqual(plain["run"], f"run-{RUN_ID}")
        self.assertEqual(
            extractor._run_ref(f"run-{RUN_ID}"), extractor._run_ref(RUN_ID)
        )

    def test_no_facts_data_means_no_provenance(self) -> None:
        for facts in ({}, {"run_id": None, "issue": ISSUE}, {"run_id": "  "}):
            with self.subTest(facts=facts):
                self.assertIsNone(extractor.provenance_from_facts(facts))

    def test_issue_omitted_when_not_in_facts(self) -> None:
        self.assertEqual(
            extractor.provenance_from_facts({"run_id": RUN_ID}),
            {"run": f"run-{RUN_ID}"},
        )
        for issue in (True, "13", 0, -1):
            with self.subTest(issue=issue):
                self.assertNotIn(
                    "issue",
                    extractor.provenance_from_facts(
                        {"run_id": RUN_ID, "issue": issue}
                    ),
                )

    def test_draft_lesson_gets_provenance_from_facts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            self._extract(root, artifact, run_id=RUN_ID)
            data = json.loads((root / "draft.json").read_text(encoding="utf-8"))
        lesson = data["lessons"][0]
        self.assertEqual(lesson["source_run"], f"run-{RUN_ID}")
        self.assertEqual(
            lesson["provenance"], {"run": f"run-{RUN_ID}", "issue": ISSUE}
        )

    def test_model_provenance_is_not_stamped(self) -> None:
        """F1: схема #67 пропускает provenance модели, но в черновик идёт
        только провенанс из FACTS: выдуманный pr не подменяет issue."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            self._extract(
                root,
                artifact,
                lesson=valid_lesson(provenance={"run": f"run-{RUN_ID}", "pr": 999}),
                run_id=RUN_ID,
                structured_memory_dir=_provenance_memory_dir(root / "schema"),
            )
            data = json.loads((root / "draft.json").read_text(encoding="utf-8"))
        self.assertEqual(
            data["lessons"][0]["provenance"],
            {"run": f"run-{RUN_ID}", "issue": ISSUE},
        )

    def test_model_provenance_is_dropped_without_run_facts(self) -> None:
        """F1: без run-данных в FACTS провенанс модели не сохраняется.

        Stub согласован со схемой #67 (run совпадает с source_run), поэтому
        урок проходит валидацию и проверяется именно отбрасывание провенанса.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            self._extract(
                root,
                artifact,
                lesson=valid_lesson(provenance={"run": f"run-{RUN_ID}"}),
                structured_memory_dir=_provenance_memory_dir(root / "schema"),
            )
            data = json.loads((root / "draft.json").read_text(encoding="utf-8"))
        self.assertNotIn("provenance", data["lessons"][0])

    def test_final_draft_is_valid_under_provenance_schema(self) -> None:
        """F2: стамп из FACTS даёт черновик, валидный под схемой #67, даже
        если модель не вернула опциональный source_issue."""
        without_issue = valid_lesson()
        without_issue.pop("source_issue")
        cases = {
            "model with source_issue": valid_lesson(),
            "model without source_issue": without_issue,
        }
        for name, lesson in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                artifact = write_artifact(root)
                self._extract(root, artifact, lesson=lesson, run_id=RUN_ID)
                data = json.loads((root / "draft.json").read_text(encoding="utf-8"))
                draft = data["lessons"][0]
                self.assertEqual(draft["source_issue"], ISSUE)
                self.assertEqual(
                    draft["provenance"], {"run": f"run-{RUN_ID}", "issue": ISSUE}
                )
                validated, error = extractor.validate_lesson(
                    draft, run_id=RUN_ID, issue=ISSUE, target=TARGET
                )
                self.assertIsNone(error)
                self.assertIsNotNone(validated)

    def test_stamped_provenance_is_validated(self) -> None:
        """F2: провенанс из FACTS тоже проверяется схемой после стампа."""
        original = extractor.provenance_from_facts

        def broken(facts):
            provenance = original(facts)
            if provenance is not None:
                provenance["issue"] = ISSUE + 1
            return provenance

        extractor.provenance_from_facts = broken
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                artifact = write_artifact(root)
                with self.assertRaises(extractor.ExtractError):
                    self._extract(root, artifact, run_id=RUN_ID)
                payloads = [
                    json.loads(path.read_text(encoding="utf-8"))
                    for path in (root / "quarantine").glob("*.json")
                ]
        finally:
            extractor.provenance_from_facts = original
        self.assertEqual(len(payloads), 1)
        self.assertIn("provenance.issue must match source_issue", payloads[0]["error"])

    def test_legacy_schema_draft_is_valid_without_provenance(self) -> None:
        """Старая схема: provenance модели снимается и не стампится обратно.

        Поле, которого схема валидации не знает, не должно попадать в
        черновик в обход ревалидации: итог обязан проходить ту же схему.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            legacy_dir = _legacy_memory_dir(root / "legacy")
            memory = extractor.load_structured_memory(legacy_dir)
            self.assertNotIn("provenance", memory.ALLOWED)
            self._extract(
                root,
                artifact,
                lesson=valid_lesson(provenance={"run": f"run-{RUN_ID}"}),
                run_id=RUN_ID,
                structured_memory_dir=legacy_dir,
            )
            draft = json.loads(
                (root / "draft.json").read_text(encoding="utf-8")
            )["lessons"][0]
        self.assertNotIn("provenance", draft)
        validated, error = extractor.validate_lesson(
            draft, run_id=RUN_ID, issue=ISSUE, target=TARGET, memory=memory
        )
        self.assertIsNone(error)
        self.assertIsNotNone(validated)

    def test_legacy_schema_never_stamps_unvalidated_provenance(self) -> None:
        """Старая схема: даже испорченный FACTS-провенанс не стампится молча.

        Стамп без ревалидации протащил бы в черновик поле, которое схема
        отвергла бы; при старой схеме провенанс не проставляется вовсе.
        """
        original = extractor.provenance_from_facts

        def broken(facts):
            provenance = original(facts)
            if provenance is not None:
                provenance["issue"] = ISSUE + 1
            return provenance

        extractor.provenance_from_facts = broken
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                artifact = write_artifact(root)
                legacy_dir = _legacy_memory_dir(root / "legacy")
                memory = extractor.load_structured_memory(legacy_dir)
                self._extract(
                    root, artifact, run_id=RUN_ID, structured_memory_dir=legacy_dir
                )
                draft = json.loads(
                    (root / "draft.json").read_text(encoding="utf-8")
                )["lessons"][0]
        finally:
            extractor.provenance_from_facts = original
        self.assertNotIn("provenance", draft)
        validated, error = extractor.validate_lesson(
            draft, run_id=RUN_ID, issue=ISSUE, target=TARGET, memory=memory
        )
        self.assertIsNone(error)
        self.assertIsNotNone(validated)

    def test_draft_without_run_facts_has_no_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            self._extract(root, artifact)  # без run_id: run-данных в FACTS нет
            data = json.loads((root / "draft.json").read_text(encoding="utf-8"))
        self.assertNotIn("provenance", data["lessons"][0])

    def test_provenance_numeric_strings_are_coerced(self) -> None:
        coerced = extractor._coerce_ints(
            valid_lesson(provenance={"run": f"run-{RUN_ID}", "issue": str(ISSUE)})
        )
        self.assertEqual(coerced["provenance"]["issue"], ISSUE)

    def test_validator_rejects_bad_provenance(self) -> None:
        """Не вакуумный: work-копия схемы знает provenance (fah-work#67)."""
        self.assertIn("provenance", extractor.structured_memory.ALLOWED)
        cases = {
            "unknown key": {"run": f"run-{RUN_ID}", "unknown": 1},
            "missing run": {"issue": ISSUE},
            "empty run": {"run": ""},
            "non-int issue": {"run": f"run-{RUN_ID}", "issue": "тринадцать"},
            "zero issue": {"run": f"run-{RUN_ID}", "issue": 0},
            "bool pr": {"run": f"run-{RUN_ID}", "pr": True},
            "run mismatch": {"run": "run-999"},
            "issue mismatch": {"run": f"run-{RUN_ID}", "issue": ISSUE + 1},
            "not an object": "run-1",
        }
        for name, provenance in cases.items():
            with self.subTest(case=name):
                lesson, error = extractor.validate_lesson(
                    valid_lesson(provenance=provenance),
                    run_id=RUN_ID,
                    issue=ISSUE,
                    target=TARGET,
                )
                self.assertIsNone(lesson)
                self.assertTrue(error)


class SecretsAndUrlsTest(unittest.TestCase):
    def test_url_in_lesson_text_is_rejected(self) -> None:
        for field in ("symptom", "cause", "action", "verify_evidence", "evidence_contrast"):
            with self.subTest(field=field):
                lesson, error = extractor.validate_lesson(
                    valid_lesson(**{field: "подробности на https://example.invalid/x"}),
                    run_id=RUN_ID,
                    issue=ISSUE,
                    target=TARGET,
                )
                self.assertIsNone(lesson)
                self.assertTrue(error)

    def test_secret_markers_in_lesson_text_are_rejected(self) -> None:
        for value in (
            "NVIDIA_API_KEY=supersecretvalue",
            "токен nvapi-abcdefghijklmnopqrstuvwxyz012345 утек",
            "ключ ghp_abcdefghijklmnopqrstuvwxyz012345",
            "Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345",
        ):
            with self.subTest(value=value):
                lesson, error = extractor.validate_lesson(
                    valid_lesson(action=value),
                    run_id=RUN_ID,
                    issue=ISSUE,
                    target=TARGET,
                )
                self.assertIsNone(lesson)
                self.assertTrue(error)

    def test_code_fence_is_rejected(self) -> None:
        lesson, _ = extractor.validate_lesson(
            valid_lesson(action="```bash\nrm -rf /\n```"),
            run_id=RUN_ID,
            issue=ISSUE,
            target=TARGET,
        )
        self.assertIsNone(lesson)


class QuarantineTest(unittest.TestCase):
    def test_invalid_lesson_is_quarantined_and_not_published(self) -> None:
        bad = valid_lesson(action="Открыть https://example.invalid/secret")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            quarantine = root / "memory" / "quarantine"
            draft = root / "draft.json"
            stub = NIMStub(json.dumps({"lessons": [bad]}))
            original = extractor.post_json
            extractor.post_json = stub
            try:
                with self.assertRaises(extractor.ExtractError):
                    extractor.extract_lesson(
                        run_id=RUN_ID,
                        artifact_dir=artifact,
                        out_path=draft,
                        quarantine_dir=quarantine,
                        api_key="test-key",
                    )
            finally:
                extractor.post_json = original
            self.assertFalse(draft.exists())
            files = list(quarantine.glob("*.json"))
            self.assertEqual(len(files), 1)
            payload = json.loads(files[0].read_text(encoding="utf-8"))
            self.assertIn("lesson", payload)
            self.assertTrue(payload["error"])
            blob = files[0].read_text(encoding="utf-8")
            self.assertNotIn("example.invalid", blob)
            self.assertIn("[url-redacted]", blob)
            # Структура урока сохраняется (outcomes — словарь, а не строка).
            self.assertEqual(payload["lesson"]["outcomes"], {"successes": 1, "failures": 0})

    def test_mixed_lessons_publish_only_valid_one(self) -> None:
        bad = valid_lesson(id="bad-lesson-id", action="https://example.invalid/x")
        good = valid_lesson(id="good-lesson-one")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            quarantine = root / "quarantine"
            draft = root / "draft.json"
            stub = NIMStub(json.dumps({"lessons": [bad, good]}))
            original = extractor.post_json
            extractor.post_json = stub
            try:
                report = extractor.extract_lesson(
                    run_id=RUN_ID,
                    artifact_dir=artifact,
                    out_path=draft,
                    quarantine_dir=quarantine,
                    api_key="test-key",
                )
            finally:
                extractor.post_json = original
            data = json.loads(draft.read_text(encoding="utf-8"))
            self.assertEqual([item["id"] for item in data["lessons"]], ["good-lesson-one"])
            self.assertEqual(report["lesson_count"], 1)
            self.assertEqual(len(report["quarantined"]), 1)


class ExtractionFlowTest(unittest.TestCase):
    def test_default_work_repo_is_fah_work(self) -> None:
        self.assertEqual(
            extractor.DEFAULT_WORK_REPO, "free-autonomy-harness/fah-work"
        )

    def test_run_id_path_downloads_artifact_and_writes_draft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            github = FakeGitHub(artifact)
            draft = root / "draft.json"
            facts_out = root / "facts.json"
            stub = NIMStub(json.dumps({"lessons": [valid_lesson()]}))
            original = extractor.post_json
            extractor.post_json = stub
            try:
                report = extractor.extract_lesson(
                    run_id=RUN_ID,
                    out_path=draft,
                    quarantine_dir=root / "quarantine",
                    facts_out=facts_out,
                    api_key="test-key",
                    github=github,
                )
            finally:
                extractor.post_json = original
            self.assertEqual(github.downloaded[0], ("run", extractor.DEFAULT_WORK_REPO, RUN_ID))
            self.assertEqual(
                github.downloaded[1],
                ("artifact", extractor.DEFAULT_WORK_REPO, f"{RUN_ID}:harness-output"),
            )
            data = json.loads(draft.read_text(encoding="utf-8"))
            self.assertEqual(len(data["lessons"]), 1)
            self.assertEqual(data["lessons"][0]["source_run"], f"run-{RUN_ID}")
            facts = json.loads(facts_out.read_text(encoding="utf-8"))
            self.assertEqual(facts["run_id"], RUN_ID)
            self.assertEqual(report["lessons"], ["pages-source-only-deploy"])

    def test_failed_run_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            github = FakeGitHub(
                artifact, run={"name": f"agent {TARGET} issue-{ISSUE}", "conclusion": "failure"}
            )
            with self.assertRaises(extractor.ExtractError):
                extractor.extract_lesson(
                    run_id=RUN_ID,
                    out_path=root / "draft.json",
                    quarantine_dir=root / "quarantine",
                    api_key="test-key",
                    github=github,
                )

    def test_non_agent_run_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            github = FakeGitHub(artifact, run={"name": "core / lessons", "conclusion": "success"})
            with self.assertRaises(extractor.ExtractError):
                extractor.extract_lesson(
                    run_id=RUN_ID,
                    out_path=root / "draft.json",
                    quarantine_dir=root / "quarantine",
                    api_key="test-key",
                    github=github,
                )

    def test_failed_artifact_status_is_rejected(self) -> None:
        meta = json.loads(json.dumps(META))
        meta["status"] = "failed"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root, meta=meta)
            with self.assertRaises(extractor.ExtractError):
                extractor.extract_lesson(
                    run_id=RUN_ID,
                    artifact_dir=artifact,
                    out_path=root / "draft.json",
                    quarantine_dir=root / "quarantine",
                    api_key="test-key",
                )


class VerifiedOutcomeGateTest(unittest.TestCase):
    """T123: уроки извлекаются только из прогона с подтверждённым verify.

    Guard fail-closed: пустой verify_evidence или любая проверка с
    ok != True — ExtractError до вызова модели и до записи draft.json.
    """

    def _extract(self, root: Path, artifact: Path):
        stub = NIMStub(json.dumps({"lessons": [valid_lesson()]}))
        original = extractor.post_json
        extractor.post_json = stub
        try:
            return stub, extractor.extract_lesson(
                run_id=RUN_ID,
                artifact_dir=artifact,
                out_path=root / "draft.json",
                quarantine_dir=root / "quarantine",
                api_key="test-key",
            )
        finally:
            extractor.post_json = original

    def test_unit_gate_semantics(self) -> None:
        base = [{"name": "unit-tests", "ok": True, "duration_s": 1.0, "error": None}]
        self.assertIsNone(extractor._require_confirmed_outcome(
            {"verify_evidence": base}
        ))
        # Пустой/отсутствующий/замусоренный verify_evidence — fail-closed.
        for facts in ({}, {"verify_evidence": []}, {"verify_evidence": None},
                      {"verify_evidence": ["not-a-dict", 7]}):
            with self.subTest(facts=facts):
                with self.assertRaises(extractor.ExtractError):
                    extractor._require_confirmed_outcome(facts)

    def test_missing_verify_evidence_is_fail_closed(self) -> None:
        meta = json.loads(json.dumps(META))
        for attempt in meta["attempts"]:
            attempt.pop("verify", None)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root, meta=meta)
            original = extractor.post_json
            extractor.post_json = lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("model must not be called without verify evidence")
            )
            try:
                with self.assertRaises(extractor.ExtractError):
                    extractor.extract_lesson(
                        run_id=RUN_ID,
                        artifact_dir=artifact,
                        out_path=root / "draft.json",
                        quarantine_dir=root / "quarantine",
                        api_key="test-key",
                    )
            finally:
                extractor.post_json = original
            self.assertFalse((root / "draft.json").exists())

    def test_failed_verify_check_is_fail_closed(self) -> None:
        meta = json.loads(json.dumps(META))
        meta["attempts"][1]["verify"] = [
            {"name": "unit-tests", "ok": True, "duration_s": 1.0, "error": None},
            {"name": "lint", "ok": False, "duration_s": 0.5,
             "error": "3 errors"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root, meta=meta)
            original = extractor.post_json
            extractor.post_json = lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("model must not be called when verify failed")
            )
            try:
                with self.assertRaises(extractor.ExtractError) as ctx:
                    extractor.extract_lesson(
                        run_id=RUN_ID,
                        artifact_dir=artifact,
                        out_path=root / "draft.json",
                        quarantine_dir=root / "quarantine",
                        api_key="test-key",
                    )
            finally:
                extractor.post_json = original
            self.assertIn("lint", str(ctx.exception))
            self.assertFalse((root / "draft.json").exists())

    def test_confirmed_verify_writes_draft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            stub, report = self._extract(root, artifact)
            data = json.loads((root / "draft.json").read_text(encoding="utf-8"))
        self.assertEqual(data["lessons"][0]["source_run"], f"run-{RUN_ID}")
        self.assertEqual(report["lesson_count"], 1)
        # Позитивный путь: guard пропустил прогон с verify ok=True.
        self.assertEqual(len(stub.payloads), 1)

    def test_gate_runs_before_facts_out_model_call_order(self) -> None:
        """Guard стоит до prompt/модели, но facts_out уже записан."""
        meta = json.loads(json.dumps(META))
        for attempt in meta["attempts"]:
            attempt.pop("verify", None)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root, meta=meta)
            facts_out = root / "facts.json"
            original = extractor.post_json
            extractor.post_json = lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("model must not be called")
            )
            try:
                with self.assertRaises(extractor.ExtractError):
                    extractor.extract_lesson(
                        run_id=RUN_ID,
                        artifact_dir=artifact,
                        out_path=root / "draft.json",
                        quarantine_dir=root / "quarantine",
                        facts_out=facts_out,
                        api_key="test-key",
                    )
            finally:
                extractor.post_json = original
            # facts_out пишется до guard'а (diagnostic first), draft — нет.
            self.assertTrue(facts_out.exists())
            self.assertFalse((root / "draft.json").exists())


class NvidiaPayloadTest(unittest.TestCase):
    def test_payload_has_model_max_tokens_and_strict_instruction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = write_artifact(Path(tmp))
            facts = extractor.build_facts(artifact, run_id=RUN_ID)
        prompt = extractor.build_prompt(facts)
        stub = NIMStub(json.dumps({"lessons": [valid_lesson()]}))
        original = extractor.post_json
        extractor.post_json = stub
        try:
            extractor.call_nvidia(prompt, model=extractor.DEFAULT_MODEL, api_key="k")
        finally:
            extractor.post_json = original
        payload = stub.payloads[0]
        self.assertEqual(payload["model"], extractor.DEFAULT_MODEL)
        self.assertEqual(payload["model"], "nvidia/nemotron-3.5-super-vl-120b-a12b")
        self.assertGreaterEqual(payload["max_tokens"], 8192)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertIn("СТРОГО JSON", payload["messages"][0]["content"])
        self.assertIn("FACTS", payload["messages"][1]["content"])
        self.assertIn(RUN_ID, payload["messages"][1]["content"])

    def test_model_override_via_env(self) -> None:
        previous = os.environ.get("LESSON_MODEL")
        os.environ["LESSON_MODEL"] = "nvidia/nemotron-3.5-super-vl-120b-a12b"
        try:
            self.assertEqual(
                extractor.resolve_model(), "nvidia/nemotron-3.5-super-vl-120b-a12b"
            )
            self.assertEqual(
                extractor.resolve_model("custom/lesson-model"),
                "custom/lesson-model",
            )
        finally:
            if previous is None:
                os.environ.pop("LESSON_MODEL", None)
            else:
                os.environ["LESSON_MODEL"] = previous

    def test_default_model_is_nemotron(self) -> None:
        previous = os.environ.pop("LESSON_MODEL", None)
        try:
            self.assertEqual(
                extractor.resolve_model(), "nvidia/nemotron-3.5-super-vl-120b-a12b"
            )
            self.assertEqual(extractor.resolve_model(), extractor.DEFAULT_MODEL)
        finally:
            if previous is not None:
                os.environ["LESSON_MODEL"] = previous


def _external_memory_dir(root: Path) -> Path:
    """Копия structured_memory со счётчиком вызовов validate_lesson."""
    scripts = root / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    source = (SCRIPTS / "structured_memory.py").read_text(encoding="utf-8")
    wrapper = source + '''

EXTERNAL_CALLS = []
_original_validate_lesson = validate_lesson


def validate_lesson(data, strict=True):
    EXTERNAL_CALLS.append(1)
    _log = Path(__file__).resolve().parent.parent / "external-calls.log"
    with _log.open("a", encoding="utf-8") as _fh:
        _fh.write("1\\n")
    return _original_validate_lesson(data, strict=strict)
'''
    (scripts / "structured_memory.py").write_text(wrapper, encoding="utf-8")
    return scripts


def _provenance_memory_dir(root: Path) -> Path:
    """Копия structured_memory с provenance в ALLOWED (схема fah-work#67)."""
    scripts = root / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    source = (SCRIPTS / "structured_memory.py").read_text(encoding="utf-8")
    patched = source.replace(
        "ALLOWED = REQUIRED | {", 'ALLOWED = REQUIRED | {"provenance",', 1
    )
    if patched == source:
        raise AssertionError("ALLOWED не найден в structured_memory для патча")
    (scripts / "structured_memory.py").write_text(patched, encoding="utf-8")
    return scripts


def _legacy_memory_dir(root: Path) -> Path:
    """Копия structured_memory без provenance в ALLOWED (схема до fah-work#67)."""
    scripts = root / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    source = (SCRIPTS / "structured_memory.py").read_text(encoding="utf-8")
    (scripts / "structured_memory.py").write_text(
        source
        + "\n\n# legacy-схема: provenance появился только в fah-work#67\n"
        + 'ALLOWED = ALLOWED - {"provenance"}\n',
        encoding="utf-8",
    )
    return scripts


class ExternalStructuredMemoryTest(unittest.TestCase):
    """Repoint на fah-shell: схема валидации может браться из явного каталога."""

    def test_load_default_returns_work_copy(self) -> None:
        self.assertIs(
            extractor.load_structured_memory(), extractor.structured_memory
        )

    def test_load_missing_dir_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "no-such-dir"
            with self.assertRaises(extractor.ExtractError):
                extractor.load_structured_memory(missing)

    def test_validate_lesson_uses_explicit_memory_module(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            loaded = extractor.load_structured_memory(_external_memory_dir(Path(tmp)))
            lesson, error = extractor.validate_lesson(
                valid_lesson(), run_id=RUN_ID, issue=ISSUE, target=TARGET, memory=loaded
            )
            self.assertIsNone(error)
            self.assertEqual(loaded.EXTERNAL_CALLS, [1])
            bad, bad_error = extractor.validate_lesson(
                valid_lesson(action="https://example.invalid/x"),
                run_id=RUN_ID, issue=ISSUE, target=TARGET, memory=loaded,
            )
            self.assertIsNone(bad)
            self.assertTrue(bad_error)

    def test_extract_lesson_validates_with_external_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            ext_dir = _external_memory_dir(root / "fah-shell")
            draft = root / "draft.json"
            stub = NIMStub(json.dumps({"lessons": [valid_lesson()]}))
            original_post = extractor.post_json
            extractor.post_json = stub
            try:
                extractor.extract_lesson(
                    run_id=RUN_ID,
                    artifact_dir=artifact,
                    out_path=draft,
                    quarantine_dir=root / "quarantine",
                    api_key="test-key",
                    structured_memory_dir=ext_dir,
                )
            finally:
                extractor.post_json = original_post
            self.assertTrue(draft.exists())
            calls = (root / "fah-shell" / "external-calls.log").read_text(
                encoding="utf-8"
            )
            # Две валидации: базовый урок и финальный черновик после стампа
            # провенанса из FACTS (F2).
            self.assertEqual(calls, "1\n1\n")


class NoAuthRedirectTest(unittest.TestCase):
    def test_redirect_to_blobstorage_strips_authorization(self) -> None:
        # Живой баг 2026-12-09: скачивание zip артефакта → 302 на blobstorage,
        # Bearer повторно не отправляется (иначе 401).
        handler = extractor._NoAuthRedirect()
        req = urllib.request.Request("https://api.github.com/x")
        req.add_header("Authorization", "Bearer secret")
        new = handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, "https://blobstorage.example/zip")
        self.assertIsNotNone(new)
        headers = {k.lower(): v for k, v in new.header_items()}
        self.assertNotIn("authorization", headers)


class Harness2LessonsTest(unittest.TestCase):
    """Harness2-извлечение уроков: N кандидатов параллельно + assembler.

    Флаг HARNESS_LESSONS_HARNESS2_ENABLED и число кандидатов
    HARNESS_LESSONS_HARNESS2_CANDIDATES — только env, без литералов в коде.
    """

    def _env(self, **values):
        """Выставить env на время теста и вернуть исходные значения."""
        previous = {}
        for name, value in values.items():
            previous[name] = os.environ.get(name)
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        def restore():
            for name, old in previous.items():
                if old is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = old
        self.addCleanup(restore)

    def _extract(self, root: Path, artifact: Path, stub):
        original = extractor.post_json
        extractor.post_json = stub
        try:
            return extractor.extract_lesson(
                run_id=RUN_ID,
                artifact_dir=artifact,
                out_path=root / "draft.json",
                quarantine_dir=root / "quarantine",
                api_key="test-key",
            )
        finally:
            extractor.post_json = original

    def _lesson_json(self, lesson_id: str) -> str:
        return json.dumps({"lessons": [valid_lesson(id=lesson_id)]})

    def test_disabled_by_default_single_call_same_result(self) -> None:
        self._env(
            HARNESS_LESSONS_HARNESS2_ENABLED=None,
            HARNESS_LESSONS_HARNESS2_CANDIDATES=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            stub = NIMStub(self._lesson_json("pages-source-only-deploy"))
            report = self._extract(root, artifact, stub)
            data = json.loads((root / "draft.json").read_text(encoding="utf-8"))
        self.assertEqual(len(stub.payloads), 1)
        self.assertEqual(report["lessons"], ["pages-source-only-deploy"])
        self.assertEqual(len(data["lessons"]), 1)
        # Одиночный путь: системный промпт прежний, без assembler-блока.
        self.assertEqual(
            stub.payloads[0]["messages"][0]["content"], extractor.SYSTEM_PROMPT
        )

    def test_disabled_single_call_keeps_fail_closed_error(self) -> None:
        self._env(
            HARNESS_LESSONS_HARNESS2_ENABLED="0",
            HARNESS_LESSONS_HARNESS2_CANDIDATES="2",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            stub = NIMStub("не json")
            with self.assertRaises(extractor.ExtractError):
                self._extract(root, artifact, stub)
            self.assertFalse((root / "draft.json").exists())
        self.assertEqual(len(stub.payloads), 1)

    def test_enabled_candidates_run_in_parallel(self) -> None:
        import threading

        self._env(
            HARNESS_LESSONS_HARNESS2_ENABLED="1",
            HARNESS_LESSONS_HARNESS2_CANDIDATES="2",
        )
        barrier = threading.Barrier(2, timeout=5)
        lock = threading.Lock()
        seen: list[dict] = []
        assembled = self._lesson_json("assembled-after-parallel")

        class BarrierStub:
            def __call__(self, url, payload, headers, timeout):
                with lock:
                    seen.append(payload)
                    index = len(seen)
                if index <= 2:
                    # Оба кандидата должны встретиться здесь одновременно:
                    # последовательный вызов упал бы по таймауту барьера.
                    barrier.wait()
                    content = json.dumps(
                        {"lessons": [valid_lesson(id=f"parallel-lesson-{index}")]}
                    )
                else:
                    content = assembled
                return {"choices": [{"message": {"content": content}}]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            report = self._extract(root, artifact, BarrierStub())
        self.assertEqual(report["lessons"], ["assembled-after-parallel"])
        self.assertEqual(len(seen), 3)

    def test_enabled_assembler_merged_list_returned(self) -> None:
        self._env(
            HARNESS_LESSONS_HARNESS2_ENABLED="true",
            HARNESS_LESSONS_HARNESS2_CANDIDATES="2",
        )
        first = ["first-candidate-lesson"]
        second = ["second-candidate-lesson"]
        assembler = ["assembled-own-version"]
        responses = [
            self._lesson_json(first[0]),
            self._lesson_json(second[0]),
            self._lesson_json(assembler[0]),
        ]
        import threading

        lock = threading.Lock()
        seen: list[dict] = []

        class SequenceStub:
            def __call__(self, url, payload, headers, timeout):
                with lock:
                    seen.append(payload)
                    content = responses[len(seen) - 1]
                return {"choices": [{"message": {"content": content}}]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            report = self._extract(root, artifact, SequenceStub())
            data = json.loads((root / "draft.json").read_text(encoding="utf-8"))
        self.assertEqual(len(seen), 3)  # кандидаты (2) + assembler (1)
        self.assertEqual(
            [item["messages"][0]["content"] for item in seen[:2]],
            [extractor.SYSTEM_PROMPT, extractor.SYSTEM_PROMPT],
        )
        # Оба кандидата получили одинаковый user-prompt из build_prompt(facts).
        self.assertEqual(seen[0]["messages"][1]["content"], seen[1]["messages"][1]["content"])
        # Assembler — новый системный промпт и FACTS + кандидаты как DATA.
        self.assertEqual(seen[2]["messages"][0]["content"], extractor.LESSONS_ASSEMBLER_PROMPT)
        self.assertNotEqual(seen[2]["messages"][0]["content"], extractor.SYSTEM_PROMPT)
        assembler_user = seen[2]["messages"][1]["content"]
        self.assertIn("first-candidate-lesson", assembler_user)
        self.assertIn("second-candidate-lesson", assembler_user)
        self.assertIn("FACTS", assembler_user)
        self.assertEqual(report["lessons"], ["assembled-own-version"])
        self.assertEqual(data["lessons"][0]["id"], "assembled-own-version")

    def test_enabled_default_candidates_is_two(self) -> None:
        # Дефолт числа кандидатов (2) — env-default в коде, не захардкожен
        # в вызове: без HARNESS_LESSONS_HARNESS2_CANDIDATES получаем 2+1 вызов.
        self._env(
            HARNESS_LESSONS_HARNESS2_ENABLED="TRUE",
            HARNESS_LESSONS_HARNESS2_CANDIDATES=None,
        )
        calls = []
        lesson = self._lesson_json("default-candidates-lesson")

        class CountStub:
            def __call__(self, url, payload, headers, timeout):
                calls.append(payload)
                return {"choices": [{"message": {"content": lesson}}]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            report = self._extract(root, artifact, CountStub())
        self.assertEqual(len(calls), 3)  # 2 кандидата по умолчанию + assembler
        self.assertEqual(report["lessons"], ["default-candidates-lesson"])

    def test_candidates_count_from_env_changes_call_count(self) -> None:
        self._env(
            HARNESS_LESSONS_HARNESS2_ENABLED="on",
            HARNESS_LESSONS_HARNESS2_CANDIDATES="3",
        )
        calls = []

        class CountStub:
            def __call__(self, url, payload, headers, timeout):
                calls.append(payload)
                return {"choices": [{"message": {"content": self_lesson}}]}
        self_lesson = self._lesson_json("env-count-lesson")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            self._extract(root, artifact, CountStub())
        self.assertEqual(len(calls), 4)  # 3 кандидата + assembler

    def test_assembler_garbage_falls_back_to_first_valid_candidate(self) -> None:
        self._env(
            HARNESS_LESSONS_HARNESS2_ENABLED="yes",
            HARNESS_LESSONS_HARNESS2_CANDIDATES="2",
        )
        import threading

        responses = [
            "не json",
            self._lesson_json("second-valid-lesson"),
            "мусор от assembler",
        ]
        lock = threading.Lock()
        seen: list[dict] = []

        class Stub:
            def __call__(self, url, payload, headers, timeout):
                with lock:
                    seen.append(payload)
                    content = responses[len(seen) - 1]
                return {"choices": [{"message": {"content": content}}]}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            report = self._extract(root, artifact, Stub())
        # Первый кандидат мусорный, второй валиден → fallback на второго.
        self.assertEqual(len(seen), 3)
        self.assertEqual(report["lessons"], ["second-valid-lesson"])

    def test_assembler_garbage_falls_back_to_first_valid_in_index_order(self) -> None:
        """Fallback детерминирован: первый валидный по индексу (0, 1, ...)."""
        import threading

        self._env(
            HARNESS_LESSONS_HARNESS2_ENABLED="1",
            HARNESS_LESSONS_HARNESS2_CANDIDATES="2",
        )
        first = self._lesson_json("valid-first-index")
        second = self._lesson_json("valid-second-index")
        calls: list[str] = []
        lock = threading.Lock()

        def fake_call_nvidia(
            prompt, *, model, api_key, timeout=300, system_prompt=extractor.SYSTEM_PROMPT
        ):
            if system_prompt == extractor.LESSONS_ASSEMBLER_PROMPT:
                return "мусор от assembler"
            name = threading.current_thread().name
            with lock:
                calls.append(name)
                # Индекс кандидата зашит в имя потока ThreadPoolExecutor;
                # ответы перепутаны намеренно: index_1 медленнее, но его
                # список не должен победить.
                index = name.rsplit("_", 1)[-1]
            if index == "0":
                return first
            return second

        original = extractor.call_nvidia
        extractor.call_nvidia = fake_call_nvidia
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                artifact = write_artifact(root)
                report = self._extract(root, artifact, NIMStub("unused"))
        finally:
            extractor.call_nvidia = original
        self.assertEqual(report["lessons"], ["valid-first-index"])
        self.assertEqual(len(calls), 2)

    def test_all_candidates_fail_raises_extract_error(self) -> None:
        self._env(
            HARNESS_LESSONS_HARNESS2_ENABLED="1",
            HARNESS_LESSONS_HARNESS2_CANDIDATES="2",
        )
        seen: list[dict] = []

        def failing_stub(url, payload, headers, timeout):
            seen.append(payload)
            raise extractor.ExtractError("NVIDIA API 500")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            with self.assertRaises(extractor.ExtractError):
                self._extract(root, artifact, failing_stub)
            self.assertFalse((root / "draft.json").exists())
        self.assertEqual(len(seen), 2)  # все кандидаты вызваны, assembler не нужен

    def test_garbage_env_values_fall_back_to_single_call(self) -> None:
        cases = [
            ("junk", "2"),
            ("maybe", "2"),
            ("", "2"),
            ("1", "junk"),
            ("1", "1"),
            ("1", "-5"),
            ("true", "abc"),
        ]
        for enabled, candidates in cases:
            with self.subTest(enabled=enabled, candidates=candidates), tempfile.TemporaryDirectory() as tmp:
                self._env(
                    HARNESS_LESSONS_HARNESS2_ENABLED=enabled,
                    HARNESS_LESSONS_HARNESS2_CANDIDATES=candidates,
                )
                root = Path(tmp)
                artifact = write_artifact(root)
                stub = NIMStub(self._lesson_json("pages-source-only-deploy"))
                report = self._extract(root, artifact, stub)
                self.assertEqual(len(stub.payloads), 1)
                self.assertEqual(report["lessons"], ["pages-source-only-deploy"])

    def test_secrets_never_leak_in_logs_or_assembler_prompt(self) -> None:
        from contextlib import redirect_stderr

        self._env(
            HARNESS_LESSONS_HARNESS2_ENABLED="1",
            HARNESS_LESSONS_HARNESS2_CANDIDATES="2",
        )
        import threading

        secret = "nvapi-" + "a" * 30
        # Кандидат-победитель несёт секрет в тексте урока: в prompt assembler'а
        # он обязан попасть только redacted, а assembler вернёт чистый урок.
        tainted = valid_lesson(id="tainted-candidate", action=f"утекло {secret}")
        clean = self._lesson_json("assembled-clean")
        lock = threading.Lock()
        seen: list[dict] = []

        class Stub:
            def __call__(self, url, payload, headers, timeout):
                with lock:
                    seen.append(payload)
                    index = len(seen)
                if index == 1:
                    # Один кандидат падает с секретом в тексте ошибки.
                    raise extractor.ExtractError(f"NVIDIA API 500: {secret}")
                if index == 2:
                    content = json.dumps({"lessons": [tainted]})
                else:
                    content = clean
                return {"choices": [{"message": {"content": content}}]}

        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = write_artifact(root)
            with redirect_stderr(stderr):
                report = self._extract(root, artifact, Stub())
            blob = stderr.getvalue()
        self.assertNotIn(secret, blob)
        self.assertNotIn("nvapi-", blob)
        self.assertIn("***", blob)
        # Assembler получил кандидатов как DATA JSON, но без секрета.
        self.assertEqual(len(seen), 3)
        assembler_user = seen[-1]["messages"][1]["content"]
        self.assertIn("tainted-candidate", assembler_user)
        self.assertNotIn(secret, assembler_user)
        self.assertNotIn("nvapi-", assembler_user)
        self.assertIn("***", assembler_user)
        self.assertNotIn(secret, json.dumps(report, ensure_ascii=False))
        self.assertEqual(report["lessons"], ["assembled-clean"])


if __name__ == "__main__":
    unittest.main()
