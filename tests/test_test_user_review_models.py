"""Config-driven review-цепочка test-user (канон: одна Nemotron).

Ежедневный `work / test-user` падал step-11: NVIDIA hosted API отдаёт
HTTP 503 «content safety screening is temporarily unavailable» на КАЖДЫЙ
запрос с image_url (скриншотом) с 2026-12-19; text-only запросы к той же
модели работают. Канон владельца 2026-12-22/23: одна Nemotron везде.

Покрывает:
- test_user.review_models в fah.config.yml — источник списка моделей
  (порядок = порядок попыток), дефолт = ровно одна Nemotron; чужие id
  только явным env HARNESS_TEST_USER_MODELS;
- env HARNESS_TEST_USER_MODELS перебивает конфиг;
  HARNESS_TEST_USER_REVIEW_CONFIG — путь к конфигу;
- отсутствие/мусор/битый конфиг -> существующий DEFAULT_MODEL_CHAIN;
- C0 anti-hardcode: в scripts/test_user.py нет литералов моделей цепочки,
  кроме legacy DEFAULT_MODEL_CHAIN/DEFAULT_MODEL;
- main(): список моделей доезжает до review_with_fallback; fail-fast
  preflight пишет причину в review-errors.txt (без 503×N).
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

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import test_user as tu  # noqa: E402


def _write_config(tmp: str, document) -> Path:
    path = Path(tmp) / "fah.config.yml"
    if isinstance(document, str):
        path.write_text(document, encoding="utf-8")
    else:
        path.write_text(
            yaml.safe_dump(document, allow_unicode=True), encoding="utf-8"
        )
    return path


class ReviewModelsConfigTest(unittest.TestCase):
    def test_real_repo_config_declares_only_nemotron(self) -> None:
        # fah.config.yml — декларативный источник цепочки (не константа кода).
        # Канон 2026-12-22/23: в дефолте ровно одна Nemotron, без чужих id.
        with mock.patch.dict(os.environ, {}, clear=True):
            models = tu.load_review_models()
        configured = tu._review_models_from_config(ROOT / "fah.config.yml")
        nemotron = "nvidia/nemotron-3.5-super-vl-120b-a12b"
        self.assertEqual(configured, [nemotron])
        self.assertEqual(models, [nemotron])
        self.assertEqual(tu._split_models(tu.DEFAULT_MODEL_CHAIN), [nemotron])
        for foreign in (
            "moonshotai/", "minimaxai/", "z-ai/glm", "mistralai/", "inkling",
        ):
            self.assertNotIn(foreign, " ".join(models), foreign)

    def test_real_repo_config_declares_image_fallback(self) -> None:
        # Декларативный knob text-only повтора после image-503.
        document = yaml.safe_load((ROOT / "fah.config.yml").read_text(encoding="utf-8"))
        review = document["test_user"].get("review")
        self.assertIsInstance(review, dict)
        self.assertIs(review.get("image_fallback"), True)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIs(tu.load_image_fallback(), True)

    def test_image_fallback_env_overrides_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(tmp, {
                "test_user": {"review": {"image_fallback": False}},
            })
            self.assertFalse(
                tu.load_image_fallback(environ={}, config_path=path)
            )
            for raw, expected in (
                ("1", True), ("true", True), ("yes", True), ("on", True),
                ("0", False), ("false", False), ("no", False), ("off", False),
            ):
                with self.subTest(env=raw):
                    self.assertIs(
                        tu.load_image_fallback(
                            environ={"HARNESS_TEST_USER_IMAGE_FALLBACK": raw},
                            config_path=path,
                        ),
                        expected,
                    )

    def test_image_fallback_empty_env_keeps_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(tmp, {
                "test_user": {"review": {"image_fallback": False}},
            })
            for empty in ("", "  "):
                with self.subTest(env=empty):
                    self.assertFalse(
                        tu.load_image_fallback(
                            environ={"HARNESS_TEST_USER_IMAGE_FALLBACK": empty},
                            config_path=path,
                        )
                    )

    def test_image_fallback_garbage_env_or_config_uses_default(self) -> None:
        default = tu.DEFAULT_IMAGE_FALLBACK
        self.assertIs(default, True)
        cases = {
            "not_bool": {"test_user": {"review": {"image_fallback": "maybe"}}},
            "int": {"test_user": {"review": {"image_fallback": 7}}},
            "list": {"test_user": {"review": {"image_fallback": [True]}}},
            "null": {"test_user": {"review": {"image_fallback": None}}},
            "no_review": {"test_user": {"review_models": ["m"]}},
            "no_section": {"providers": {}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, doc in cases.items():
                with self.subTest(case=name):
                    path = _write_config(tmp, doc)
                    self.assertIs(
                        tu.load_image_fallback(environ={}, config_path=path), default
                    )
            for garbage in ("maybe", "2", "yep"):
                with self.subTest(env=garbage):
                    self.assertIs(
                        tu.load_image_fallback(
                            environ={"HARNESS_TEST_USER_IMAGE_FALLBACK": garbage},
                            config_path=Path(tmp) / "absent.yml",
                        ),
                        default,
                    )

    def test_image_fallback_short_section_form_and_env_config_path(self) -> None:
        # Краткая форма test_user.image_fallback и путь из HARNESS_TEST_USER_REVIEW_CONFIG.
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(tmp, {
                "test_user": {"image_fallback": "off"},
            })
            self.assertFalse(
                tu.load_image_fallback(environ={
                    "HARNESS_TEST_USER_REVIEW_CONFIG": str(path),
                })
            )

    def test_config_list_read_in_order_with_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(tmp, {
                "test_user": {
                    "review_models": ["  m1  ", "m2", "m1", "", "m3"],
                },
            })
            models = tu.load_review_models(environ={}, config_path=path)
        self.assertEqual(models, ["m1", "m2", "m3"])

    def test_env_csv_overrides_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(tmp, {
                "test_user": {"review_models": ["cfg-1", "cfg-2"]},
            })
            models = tu.load_review_models(
                environ={"HARNESS_TEST_USER_MODELS": " env-1, env-2 ,env-1"},
                config_path=path,
            )
        self.assertEqual(models, ["env-1", "env-2"])

    def test_env_config_path_selects_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(tmp, {
                "test_user": {"review_models": ["cfg-a", "cfg-b"]},
            })
            models = tu.load_review_models(environ={
                "HARNESS_TEST_USER_REVIEW_CONFIG": str(path),
            })
        self.assertEqual(models, ["cfg-a", "cfg-b"])

    def test_missing_section_or_file_falls_back_to_default(self) -> None:
        default = tu._split_models(tu.DEFAULT_MODEL_CHAIN)
        with tempfile.TemporaryDirectory() as tmp:
            no_section = _write_config(tmp, {"providers": {}})
            missing = Path(tmp) / "absent.yml"
            for path in (no_section, missing):
                with self.subTest(path=path.name):
                    self.assertEqual(
                        tu.load_review_models(environ={}, config_path=path), default
                    )

    def test_garbage_config_falls_back_to_default(self) -> None:
        default = tu._split_models(tu.DEFAULT_MODEL_CHAIN)
        cases = {
            "empty_list": {"test_user": {"review_models": []}},
            "not_list": {"test_user": {"review_models": "m1,m2"}},
            "mixed_types": {"test_user": {"review_models": ["m1", 42]}},
            "non_string_items": {"test_user": {"review_models": [None]}},
            "test_user_not_map": {"test_user": ["review_models"]},
            "top_level_list": ["test_user"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, doc in cases.items():
                with self.subTest(case=name):
                    path = _write_config(tmp, doc)
                    self.assertEqual(
                        tu.load_review_models(environ={}, config_path=path), default
                    )
            broken = _write_config(tmp, "test_user: [unclosed\n")
            self.assertEqual(
                tu.load_review_models(environ={}, config_path=broken), default
            )

    def test_empty_env_does_not_override_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_config(tmp, {
                "test_user": {"review_models": ["cfg-a"]},
            })
            for empty in ("", "   ", ",,,"):
                with self.subTest(empty=empty):
                    models = tu.load_review_models(
                        environ={"HARNESS_TEST_USER_MODELS": empty},
                        config_path=path,
                    )
                    self.assertEqual(models, ["cfg-a"])

    def test_no_model_literals_in_code_beyond_default(self) -> None:
        # C0 anti-hardcode: в scripts/test_user.py нет имён моделей цепочки,
        # кроме legacy DEFAULT_MODEL_CHAIN/DEFAULT_MODEL.
        source = (SCRIPTS / "test_user.py").read_text(encoding="utf-8")
        for literal in (
            "moonshotai",
            "minimaxai",
            "z-ai/glm",
            "inkling",
            "mistralai",
        ):
            self.assertNotIn(literal, source, literal)


class FakeGHForModels:
    def get_issue(self, repo: str, number: int) -> dict:
        return {"title": "t", "body": "b"}

    def get_comments(self, repo: str, number: int) -> list:
        return []

    def get_issues(self, repo: str, *, state: str = "all") -> list:
        return []

    def get_file(self, repo: str, path: str, ref: str = "main"):
        return None

    def comment(self, repo: str, number: int, body: str) -> dict:
        return {}


class MainReviewModelsWiringTest(unittest.TestCase):
    VERDICT = json.dumps({"verdict": "done", "good": [], "broken": [], "tasks": []})

    def _run_main(
        self,
        env: dict[str, str],
    ) -> tuple[int, dict, Path, str]:
        captured: dict = {}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out_dir = Path(tmp.name) / "out"

        def fake_review(api_key, **kwargs):
            captured.update(kwargs)
            return self.VERDICT, "model", []

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(tu, "GitHub", lambda token: FakeGHForModels())
            )
            stack.enter_context(
                mock.patch.object(tu, "collect_screenshots", return_value=[])
            )
            stack.enter_context(
                mock.patch.object(tu, "fetch_url", return_value=(200, b"<html></html>"))
            )
            stack.enter_context(
                mock.patch.object(tu, "review_with_fallback", side_effect=fake_review)
            )
            base_env = {
                "NVIDIA_API_KEY": "k",
                "GH_TOKEN": "t",
                "HARNESS_TEST_USER_MODELS": "",
                "HARNESS_TEST_USER_REVIEW_CONFIG": "",
                "HARNESS_TEST_USER_IMAGE_FALLBACK": "",
            }
            base_env.update(env)
            stack.enter_context(mock.patch.dict(os.environ, base_env, clear=False))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stderr = io.StringIO()
            stack.enter_context(contextlib.redirect_stderr(stderr))
            rc = tu.main([
                "--live-url", "https://x.test/",
                "--issue-repo", "o/core",
                "--issue", "13",
                "--out-dir", str(out_dir),
                "--dry-run",
            ])
        return rc, captured, out_dir, stderr.getvalue()

    def test_main_uses_env_models_when_set(self) -> None:
        rc, captured, _, _ = self._run_main({
            "HARNESS_TEST_USER_MODELS": "env-a, env-b",
        })
        self.assertEqual(rc, 0)
        self.assertEqual(captured["models"], ["env-a", "env-b"])
        self.assertIs(captured["preflight"], tu.PREFLIGHT_ENABLED)
        self.assertIs(captured["image_fallback"], True)

    def test_main_passes_image_fallback_from_env(self) -> None:
        rc, captured, _, _ = self._run_main({
            "HARNESS_TEST_USER_IMAGE_FALLBACK": "0",
        })
        self.assertEqual(rc, 0)
        self.assertIs(captured["image_fallback"], False)

    def test_main_uses_config_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _write_config(tmp, {
                "test_user": {"review_models": ["cfg-a", "cfg-b"]},
            })
            rc, captured, _, _ = self._run_main({
                "HARNESS_TEST_USER_REVIEW_CONFIG": str(cfg),
            })
        self.assertEqual(rc, 0)
        self.assertEqual(captured["models"], ["cfg-a", "cfg-b"])

    def test_main_garbage_config_uses_default_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _write_config(tmp, "test_user: [unclosed\n")
            rc, captured, _, _ = self._run_main({
                "HARNESS_TEST_USER_REVIEW_CONFIG": str(cfg),
            })
        self.assertEqual(rc, 0)
        self.assertEqual(
            captured["models"], tu._split_models(tu.DEFAULT_MODEL_CHAIN)
        )


class PreflightFailFastMainTest(unittest.TestCase):
    """main(): preflight-отказ после prune -> RuntimeError + review-errors.txt."""

    def test_preflight_prune_fail_fast_writes_review_errors(self) -> None:
        # advertised не пересекается с цепочкой -> fail fast, причина в
        # review-errors.txt, провайдер не вызывается (никаких 503×N).
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            out_dir = Path(tmp) / "out"
            stack.enter_context(
                mock.patch.object(tu, "GitHub", lambda token: FakeGHForModels())
            )
            stack.enter_context(
                mock.patch.object(tu, "collect_screenshots", return_value=[])
            )
            stack.enter_context(
                mock.patch.object(tu, "fetch_url", return_value=(200, b"<html></html>"))
            )
            stack.enter_context(
                mock.patch.object(tu, "preflight_models",
                                  return_value={"other-advertised-1"})
            )
            vision = stack.enter_context(mock.patch.object(tu, "nvidia_vision_call"))
            stack.enter_context(mock.patch.dict(
                os.environ,
                {
                    "NVIDIA_API_KEY": "k",
                    "GH_TOKEN": "t",
                    "HARNESS_TEST_USER_MODELS": "gone-1,gone-2",
                },
                clear=False,
            ))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stderr = io.StringIO()
            stack.enter_context(contextlib.redirect_stderr(stderr))
            with self.assertRaises(RuntimeError):
                tu.main([
                    "--live-url", "https://x.test/",
                    "--issue-repo", "o/core",
                    "--issue", "13",
                    "--out-dir", str(out_dir),
                    "--dry-run",
                ])
            vision.assert_not_called()
            errors = (out_dir / "review-errors.txt").read_text(encoding="utf-8")
        self.assertIn("no configured review model is advertised", errors)
        self.assertIn("advertised=1", errors)
        self.assertIn("configured=2", errors)
        self.assertIn("gone-1", errors)
        self.assertNotIn("503", errors)
        self.assertIn("review failed", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
