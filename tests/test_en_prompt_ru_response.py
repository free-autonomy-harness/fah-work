"""P5.5: английский промпт, русский ответ.

Инструкции агенту — на английском, ответ (финальный отчёт, комментарии,
документация) — на русском. Переключатель `EN_PROMPT_RU_RESPONSE`
(default off): baseline-промпт при выключенном флаге не меняется ни на байт.

Тело issue остаётся как есть: русский текст ишью — это данные, а не
инструкции, поэтому он не переводится.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import fetch_issue  # noqa: E402

RU_TEMPLATE = SCRIPTS / "prompt.md"
EN_TEMPLATE = SCRIPTS / "prompt.en.md"
WORKFLOW = ROOT / ".github" / "workflows" / "agent.yml"

# Флаги памяти изолируем: тест про язык промпта не должен зависеть от них.
MEMORY_ENV = {
    "HARNESS_MEMORY_ENABLED": "false",
    "HARNESS_MEMORY_SHADOW": "false",
    "HARNESS_MEMORY_PLAYBOOK": "false",
    "HARNESS_MEMORY_STRICT": "false",
}


class EnTemplateTest(unittest.TestCase):
    """Шаблон EN: английские инструкции + требование ответа на русском."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = EN_TEMPLATE.read_text(encoding="utf-8")

    def test_en_template_exists_and_has_english_instructions(self) -> None:
        self.assertTrue(EN_TEMPLATE.is_file())
        for marker in (
            "## Workspace",
            "## Rules",
            "## Harness verify (real checks)",
            "## Harness subagents",
            "## Harness state (mandatory)",
            "Change only files inside the target repository.",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.text)

    def test_en_template_requires_russian_answer(self) -> None:
        self.assertIn("## Response language", self.text)
        self.assertIn("**Russian**", self.text)
        # Требование касается ответа, комментариев и документации.
        self.assertIn("final answer / report", self.text)
        self.assertIn("comments you post to the issue", self.text)
        self.assertIn("documentation you write or update", self.text)

    def test_en_template_keeps_same_placeholders_as_ru(self) -> None:
        ru = RU_TEMPLATE.read_text(encoding="utf-8")
        for placeholder in (
            "{{TARGET}}",
            "{{BASE_SHA}}",
            "{{ISSUE}}",
            "{{ITERATION}}",
            "{{MAX_ITERATIONS}}",
            "{{STATE}}",
            "{{TITLE}}",
            "{{BODY}}",
            "{{KNOWN_MODELS}}",
            "{{VERIFY_CHECKS}}",
            "{{MEMORY_SECTION}}",
        ):
            with self.subTest(placeholder=placeholder):
                self.assertIn(placeholder, ru)
                self.assertIn(placeholder, self.text)

    def test_ru_template_has_no_english_response_language_section(self) -> None:
        """Baseline-шаблон не переводим: в нём нет EN-требования."""
        ru = RU_TEMPLATE.read_text(encoding="utf-8")
        self.assertNotIn("## Response language", ru)
        self.assertNotIn("**Russian**", ru)


class SecretFixtureRuleTest(unittest.TestCase):
    """Gitleaks сканирует added lines: фикстуры секретов собираются в runtime."""

    def test_both_templates_forbid_secret_literals_in_test_fixtures(self) -> None:
        ru = RU_TEMPLATE.read_text(encoding="utf-8")
        en = EN_TEMPLATE.read_text(encoding="utf-8")
        for name, text in (("ru", ru), ("en", en)):
            with self.subTest(template=name):
                # Конкретный пример правила: значение собирается из частей.
                self.assertIn('"0123456789abcdef" * 2', text)
                self.assertIn(
                    'redact(f"x-api-key: {value}", extra_secrets=[value])', text
                )
                self.assertIn("gitleaks", text)
                self.assertIn("diff", text)
        self.assertIn("литералом", ru)
        self.assertIn("never as a literal", en)


class ResolveTemplateTest(unittest.TestCase):
    """Переключатель шаблона по env-флагу `EN_PROMPT_RU_RESPONSE`."""

    def test_default_is_off_and_uses_ru_template(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            path, lang = fetch_issue.resolve_template(str(RU_TEMPLATE))
        self.assertEqual(path, RU_TEMPLATE)
        self.assertEqual(lang, fetch_issue.LANG_RU)

    def test_flag_on_selects_en_template(self) -> None:
        for value in ("1", "true", "yes", "on", "ON"):
            with self.subTest(value=value):
                with mock.patch.dict(
                    os.environ, {"EN_PROMPT_RU_RESPONSE": value}, clear=True
                ):
                    path, lang = fetch_issue.resolve_template(str(RU_TEMPLATE))
                self.assertEqual(path, EN_TEMPLATE)
                self.assertEqual(lang, fetch_issue.LANG_EN)

    def test_flag_off_values_keep_ru_template(self) -> None:
        for value in ("", "0", "false", "off", "no"):
            with self.subTest(value=value):
                with mock.patch.dict(
                    os.environ, {"EN_PROMPT_RU_RESPONSE": value}, clear=True
                ):
                    path, lang = fetch_issue.resolve_template(str(RU_TEMPLATE))
                self.assertEqual(path, RU_TEMPLATE)
                self.assertEqual(lang, fetch_issue.LANG_RU)

    def test_missing_en_template_fails_loudly(self) -> None:
        """Нет EN-шаблона → ошибка, а не тихий откат на RU (иначе A/B врёт)."""
        with tempfile.TemporaryDirectory() as tmp:
            template = Path(tmp) / "prompt.md"
            template.write_text("x", encoding="utf-8")
            with mock.patch.dict(
                os.environ, {"EN_PROMPT_RU_RESPONSE": "1"}, clear=True
            ):
                with self.assertRaises(FileNotFoundError):
                    fetch_issue.resolve_template(str(template))


class HelpersLanguageTest(unittest.TestCase):
    """Динамические куски промпта (модели, verify) — тоже на языке режима."""

    def test_known_models_language(self) -> None:
        ru = fetch_issue.known_models(fetch_issue.LANG_RU)
        en = fetch_issue.known_models(fetch_issue.LANG_EN)
        self.assertIn("маршрут", ru)
        self.assertNotIn("маршрут", en)
        self.assertIn("route", en)
        for text in (ru, en):
            self.assertIn("minimaxai/minimax-m3.1-flash", text)
            self.assertIn("nvidia/nemotron-3.5-super-vl-120b-a12b", text)

    def test_verify_checks_language(self) -> None:
        payload = json.dumps(
            {"checks": [{"name": "unit", "run": "pytest"}], "profiles": ["node-app"]}
        )
        ru = fetch_issue.verify_checks(payload, fetch_issue.LANG_RU)
        en = fetch_issue.verify_checks(payload, fetch_issue.LANG_EN)
        self.assertIn("Профиль `node-app`", ru)
        self.assertNotIn("Профиль `node-app`", en)
        self.assertIn("The `node-app` profile", en)
        self.assertIn("@vitest/coverage-v8", en)
        self.assertIn("unit", en)
        self.assertIn(
            "no checks for this target",
            fetch_issue.verify_checks("", fetch_issue.LANG_EN),
        )

    def test_memory_section_title_language(self) -> None:
        env = dict(MEMORY_ENV)
        env["HARNESS_MEMORY_PLAYBOOK"] = "true"
        env["HARNESS_MEMORY_STRICT"] = "true"
        with mock.patch.dict(os.environ, env, clear=True):
            ru, _ = fetch_issue.memory_context(
                target="sandbox", issue=1, title="t", body="b", lang=fetch_issue.LANG_RU
            )
            en, _ = fetch_issue.memory_context(
                target="sandbox", issue=1, title="t", body="b", lang=fetch_issue.LANG_EN
            )
        self.assertIn("## Playbook (общие правила работы)", ru)
        self.assertIn("## Playbook (general working rules)", en)


class MainPromptLanguageTest(unittest.TestCase):
    """main(): флаг выключен → baseline байт-в-байт; включён → EN-промпт."""

    def run_main(self, tmp: Path, body: str, env: dict[str, str]) -> tuple[int, Path]:
        template = tmp / "prompt.md"
        template.write_text(
            RU_TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8"
        )
        (tmp / "prompt.en.md").write_text(
            EN_TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8"
        )
        out_dir = tmp / "out"
        issue = {"number": 7, "title": "Задача", "body": body, "labels": []}

        def fake_get(path: str, token: str) -> dict:
            if path.endswith("/issues/7"):
                return issue
            if path.endswith("/comments?per_page=100&page=1"):
                return []
            return {}

        full_env = {
            "GH_TOKEN": "t",
            "HARNESS_BOT_LOGIN": "free-autonomy-harness-bot[bot]",
            **MEMORY_ENV,
            **env,
        }
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, full_env, clear=True), mock.patch.object(
            fetch_issue, "api_get", fake_get
        ), contextlib.redirect_stderr(stderr):
            code = fetch_issue.main(
                [
                    "--repo", "org/harness-core",
                    "--issue", "7",
                    "--target", "sandbox",
                    "--base-sha", "abc",
                    "--template", str(template),
                    "--out-dir", str(out_dir),
                ]
            )
        self.assertEqual(stderr.getvalue(), "")
        return code, out_dir

    def test_baseline_prompt_unchanged_when_flag_off(self) -> None:
        """Выключенный флаг → тот же байт-в-байт prompt, что и до P5.5."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code, out_dir = self.run_main(tmp_path, "Сделай X.", {})
            self.assertEqual(code, 0)
            prompt = (out_dir / "prompt.txt").read_text(encoding="utf-8")
            expected = fetch_issue.render(
                RU_TEMPLATE.read_text(encoding="utf-8"),
                {
                    "TARGET": "sandbox",
                    "BASE_SHA": "abc",
                    "ISSUE": 7,
                    "ITERATION": 1,
                    "MAX_ITERATIONS": "30",
                    "STATE": "(нет предыдущего состояния — это первый прогон)",
                    "TITLE": "Задача",
                    "BODY": "Сделай X.",
                    "KNOWN_MODELS": fetch_issue.known_models(fetch_issue.LANG_RU),
                    "VERIFY_CHECKS": fetch_issue.verify_checks("", fetch_issue.LANG_RU),
                    "MEMORY_SECTION": "",
                    # P5.3: плейсхолдер ролей должен быть подставлен и в
                    # ожидаемом рендере, иначе ожидание != фактический prompt.
                    "SUBAGENT_ROLES": fetch_issue.roles_prompt(),
                },
            )
            self.assertEqual(prompt, expected)
            self.assertNotIn("## Response language", prompt)

    def test_en_prompt_keeps_issue_body_verbatim(self) -> None:
        """Тело issue — данные: русский текст не переводится и не меняется."""
        body = "Сделай X.\nПодробности на русском."
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            code, out_dir = self.run_main(
                tmp_path, body, {"EN_PROMPT_RU_RESPONSE": "1"}
            )
            self.assertEqual(code, 0)
            prompt = (out_dir / "prompt.txt").read_text(encoding="utf-8")
            self.assertIn("## Response language", prompt)
            self.assertIn("**Russian**", prompt)
            self.assertIn("Change only files inside the target repository.", prompt)
            self.assertIn(body, prompt)
            # Русская инструкция baseline-шаблона в EN-промпте не осталась.
            self.assertNotIn("Перед завершением проверь", prompt)
            report = json.loads((out_dir / "memory.json").read_text(encoding="utf-8"))
            self.assertEqual(report["prompt_language"], "en")
            self.assertTrue(report["en_prompt_ru_response"])

    def test_report_marks_baseline_language(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, out_dir = self.run_main(tmp_path, "Сделай X.", {})
            report = json.loads((out_dir / "memory.json").read_text(encoding="utf-8"))
            self.assertEqual(report["prompt_language"], "ru")
            self.assertFalse(report["en_prompt_ru_response"])


class WorkflowLanguageTest(unittest.TestCase):
    """Ручной A/B (P1.3): переключатель есть в work / agent, default off."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        cls.on = cls.doc.get("on", cls.doc.get(True))
        cls.steps = cls.doc["jobs"]["agent"]["steps"]

    def test_input_moved_to_vars_to_keep_dispatch_inputs_under_limit(self) -> None:
        # У workflow_dispatch максимум 10 inputs: A/B-флаги P5.5/P5.2 живут
        # в vars, а промпт-шаг читает их оттуда.
        inputs = self.on["workflow_dispatch"]["inputs"]
        self.assertNotIn("en_prompt_ru_response", inputs)
        self.assertLessEqual(len(inputs), 10)
        prompt_step = next(s for s in self.steps if s.get("name") == "Build prompt")
        expression = prompt_step["env"]["EN_PROMPT_RU_RESPONSE"]
        self.assertIn("vars.HARNESS_EN_PROMPT_RU_RESPONSE", expression)
        self.assertIn("'0'", expression)

    def test_prompt_and_chain_steps_receive_the_flag(self) -> None:
        prompt_step = next(s for s in self.steps if s.get("name") == "Build prompt")
        chain_step = next(
            s for s in self.steps if s.get("name") == "Run Hermes model chain"
        )
        for step in (prompt_step, chain_step):
            with self.subTest(step=step.get("name")):
                self.assertIn(
                    "EN_PROMPT_RU_RESPONSE", step["env"]
                )

    def test_queue_without_input_keeps_flag_off(self) -> None:
        """core/dispatch не передаёт input → EN-режим выключен."""
        prompt_step = next(s for s in self.steps if s.get("name") == "Build prompt")
        expression = prompt_step["env"]["EN_PROMPT_RU_RESPONSE"]
        self.assertIn("vars.HARNESS_EN_PROMPT_RU_RESPONSE", expression)
        self.assertIn("'0'", expression)


if __name__ == "__main__":
    unittest.main()


class WorkflowExpressionTest(unittest.TestCase):
    """Регрессия 2026-12-09 (startup failure): GitHub не поддерживает `%`."""

    def test_no_modulo_operator_in_workflow_expressions(self) -> None:
        import yaml
        text = WORKFLOW.read_text(encoding="utf-8")
        doc = yaml.safe_load(text)
        self.assertIsNotNone(doc)
        # в expression-блоках не должно быть оператора % (GitHub не поддерживает)
        import re
        for match in re.finditer(r"\$\{\{([^}]+)\}\}", text):
            expr = match.group(1)
            self.assertNotIn("%", expr, f"modulo в expression: {expr[:80]}")
