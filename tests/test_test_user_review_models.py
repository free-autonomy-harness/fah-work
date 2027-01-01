"""Text-only image fallback review-цепочки test-user.

Ежедневный `work / test-user` падал step-11: NVIDIA hosted API отдаёт
HTTP 503 «content safety screening is temporarily unavailable» на КАЖДЫЙ
запрос с image_url (скриншотом); text-only запросы к той же модели работают.
Текущий дефолтный маршрут (Nemotron Ultra, без «.vl») скриншоты не шлёт, но
если в цепочку снова сконфигурирована VL-модель — image-503 не должен
ронять ревью: один text-only повтор той же модели с HTML-дайджестом.

Покрывает:
- test_user.review.image_fallback в fah.config.yml — декларативный knob
  (дефолт true); env HARNESS_TEST_USER_IMAGE_FALLBACK перебивает;
  HARNESS_TEST_USER_REVIEW_CONFIG — путь к конфигу; пустой/мусор/битый
  конфиг или env -> дефолт;
- main(): env HARNESS_TEST_USER_MODELS доезжает до review_with_fallback,
  image_fallback из env/конфига прокидывается; дефолт — DEFAULT_MODEL_CHAIN.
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

    def test_no_foreign_model_literals_in_code(self) -> None:
        # C0 anti-hardcode: в scripts/test_user.py нет чужих id моделей.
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
            "HARNESS_TEST_USER_MODELS": "env-a,env-b",
        })
        self.assertEqual(rc, 0)
        self.assertEqual(captured["models"], ["env-a", "env-b"])
        self.assertIs(captured["preflight"], tu.PREFLIGHT_ENABLED)
        self.assertIs(captured["image_fallback"], True)

    def test_main_default_models_is_default_chain(self) -> None:
        rc, captured, _, _ = self._run_main({})
        self.assertEqual(rc, 0)
        self.assertEqual(
            captured["models"], tu.DEFAULT_MODEL_CHAIN.split(",")
        )

    def test_main_passes_image_fallback_from_env(self) -> None:
        rc, captured, _, _ = self._run_main({
            "HARNESS_TEST_USER_IMAGE_FALLBACK": "0",
        })
        self.assertEqual(rc, 0)
        self.assertIs(captured["image_fallback"], False)

    def test_main_image_fallback_from_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _write_config(tmp, {
                "test_user": {"review": {"image_fallback": False}},
            })
            rc, captured, _, _ = self._run_main({
                "HARNESS_TEST_USER_REVIEW_CONFIG": str(cfg),
            })
        self.assertEqual(rc, 0)
        self.assertIs(captured["image_fallback"], False)

if __name__ == "__main__":
    unittest.main()
