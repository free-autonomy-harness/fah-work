"""review-fix-спека на стороне work: валидация, task-контекст, запрет того же SHA."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.review_fix_spec import (  # noqa: E402
    MAX_SPEC_BYTES,
    SAME_HEAD_RULE,
    ReviewFixSpecError,
    assert_new_head,
    build_task_context,
    extract_spec,
    find_forbidden_forms,
    load_spec,
    render_prompt,
    validate_spec,
)

SCRIPT = ROOT / "scripts" / "review_fix_spec.py"
HEAD = "a" * 40
OTHER = "b" * 40
REPO = "free-autonomy-harness/fah-work"
DETAILS_URL = "https://github.com/free-autonomy-harness/fah-verify/actions/runs/777"
OTHER_DETAILS_URL = "https://github.com/free-autonomy-harness/fah-verify/actions/runs/778"
SECRET_NVIDIA = "nvapi-0123456789abcdefghij"
SECRET_GITHUB = "ghp_0123456789abcdefghijABCD"
SECRET_OPENAI = "sk-0123456789abcdefghij"
SECRET_ASSIGN = "API_KEY=supersecretvalue123"


def spec(**overrides: object) -> dict:
    """Валидная merger-спека (формат fah-manage-settings#138)."""
    base: dict = {
        "version": 1,
        "kind": "review-fix-spec",
        "emitted": True,
        "repo": REPO,
        "pr": 56,
        "head_sha": HEAD,
        "head_ref": "feat/review-fix-run",
        "base_sha": OTHER,
        "review_run_id": 300,
        "details_url": DETAILS_URL,
        "title": "meta-review: reject",
        "summary": (
            "Verdict: `reject`\n\n"
            "- fix the unsafe path check\n"
            "- add regression test"
        ),
        "points": ["- fix the unsafe path check", "- add regression test"],
        "signal_ordinal": 1,
        "cap": 2,
        "capped": False,
        "instruction": (
            "Тот же SHA не повторять: следующий прогон должен учесть "
            "пункты meta-review и дать новый head."
        ),
        "action": "spec-only",
    }
    base.update(overrides)
    return base


def run_cli(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    merged = dict(os.environ)
    if env:
        merged.update(env)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=merged,
    )


class ValidSpecTest(unittest.TestCase):
    def test_valid_spec_is_normalized(self) -> None:
        normalized = validate_spec(spec())
        self.assertEqual(normalized["version"], 1)
        self.assertEqual(normalized["kind"], "review-fix-spec")
        self.assertEqual(normalized["repo"], REPO)
        self.assertEqual(normalized["pr"], 56)
        self.assertEqual(normalized["head_sha"], HEAD)
        self.assertEqual(normalized["head_ref"], "feat/review-fix-run")
        self.assertEqual(normalized["review_run_id"], 300)
        self.assertEqual(normalized["signal_ordinal"], 1)
        self.assertEqual(normalized["cap"], 2)
        self.assertEqual(len(normalized["points"]), 2)

    def test_minimal_spec_gets_defaults(self) -> None:
        normalized = validate_spec(
            {
                "version": 1,
                "kind": "review-fix-spec",
                "emitted": True,
                "repo": REPO,
                "pr": 1,
                "head_sha": HEAD,
                "head_ref": "fix/x",
                "summary": "one point",
            }
        )
        self.assertEqual(normalized["points"], [])
        self.assertEqual(normalized["instruction"], SAME_HEAD_RULE)
        self.assertNotIn("review_run_id", normalized)
        self.assertNotIn("cap", normalized)

    def test_expected_repo_and_owner_match_case_insensitively(self) -> None:
        normalized = validate_spec(
            spec(repo="Free-Autonomy-Harness/FAH-Work"),
            expected_repo="free-autonomy-harness/fah-work",
            expected_owner="FREE-AUTONOMY-HARNESS",
        )
        self.assertEqual(normalized["repo"], "Free-Autonomy-Harness/FAH-Work")


class InvalidSpecTest(unittest.TestCase):
    def assert_invalid(self, payload: object, needle: str, **kwargs: object) -> None:
        with self.assertRaises(ReviewFixSpecError) as ctx:
            validate_spec(payload, **kwargs)
        self.assertIn(needle, str(ctx.exception))

    def test_non_object_spec(self) -> None:
        self.assert_invalid([], "must be a JSON object")
        self.assert_invalid("spec", "must be a JSON object")

    def test_wrong_kind(self) -> None:
        self.assert_invalid(spec(kind="other"), "kind")

    def test_missing_or_wrong_version(self) -> None:
        bad = spec()
        del bad["version"]
        self.assert_invalid(bad, "version")
        self.assert_invalid(spec(version=2), "version")
        self.assert_invalid(spec(version=True), "version")

    def test_not_emitted(self) -> None:
        self.assert_invalid(spec(emitted=False), "emitted")

    def test_capped_spec_is_refused(self) -> None:
        self.assert_invalid(spec(capped=True), "cap")
        self.assert_invalid(spec(action="cap-reached"), "cap")

    def test_non_40_hex_head(self) -> None:
        for bad in ("abc1234", HEAD.upper(), "g" * 40, HEAD + "a", HEAD + "\n", 123, None):
            with self.subTest(bad=bad):
                self.assert_invalid(spec(head_sha=bad), "head_sha")

    def test_null_sha_is_refused(self) -> None:
        self.assert_invalid(spec(head_sha="0" * 40), "null SHA")

    def test_foreign_repo(self) -> None:
        with self.assertRaises(ReviewFixSpecError) as ctx:
            validate_spec(
                spec(repo="evil-owner/fah-work"),
                expected_owner="free-autonomy-harness",
            )
        self.assertIn("different owner", str(ctx.exception))
        self.assertNotIn("evil-owner", str(ctx.exception))
        with self.assertRaises(ReviewFixSpecError) as ctx:
            validate_spec(
                spec(repo="free-autonomy-harness/fah-core"),
                expected_repo="free-autonomy-harness/fah-work",
            )
        self.assertIn("does not match expected repository", str(ctx.exception))
        self.assertNotIn("fah-core", str(ctx.exception))

    def test_malformed_repo(self) -> None:
        for bad in ("no-slash", "a/b/c", "owner/", "/name", "-bad/name", "a/ b"):
            with self.subTest(bad=bad):
                self.assert_invalid(spec(repo=bad), "repo")

    def test_non_positive_pr(self) -> None:
        for bad in (-1, 0, True, "7", 1.5, None):
            with self.subTest(bad=bad):
                self.assert_invalid(spec(pr=bad), "pr")

    def test_invalid_head_ref(self) -> None:
        for bad in ("", "bad ref", "-x", "a..b", "x/", "x@{y}", ".hidden", "a//b"):
            with self.subTest(bad=bad):
                self.assert_invalid(spec(head_ref=bad), "head_ref")

    def test_empty_review_text(self) -> None:
        self.assert_invalid(
            spec(title="", summary="", points=[]), "neither title nor summary"
        )

    def test_control_characters(self) -> None:
        for bad in ("bad \x1b[31m color", "carriage\rreturn", "bell\x07"):
            with self.subTest(bad=bad):
                self.assert_invalid(spec(summary=bad), "control")

    def test_text_too_long(self) -> None:
        self.assert_invalid(spec(summary="x" * 8001), "too long")


class ForbiddenFormsTest(unittest.TestCase):
    def assert_leak_rejected(self, field: str, value: str, label: str) -> None:
        payload = spec(**{field: value})
        with self.assertRaises(ReviewFixSpecError) as ctx:
            validate_spec(payload)
        message = str(ctx.exception)
        self.assertIn(label, message)
        # Сам секрет не должен попасть в текст ошибки.
        values = value if isinstance(value, list) else [value]
        for item in values:
            self.assertNotIn(item, message)

    def test_token_forms_are_rejected(self) -> None:
        self.assert_leak_rejected("title", f"leak {SECRET_NVIDIA}", "nvidia-key")
        self.assert_leak_rejected("summary", f"leak {SECRET_GITHUB}", "github-token")
        self.assert_leak_rejected("points", [f"leak {SECRET_OPENAI}"], "openai-style-key")
        self.assert_leak_rejected(
            "instruction", f"use {SECRET_NVIDIA}", "nvidia-key"
        )

    def test_secret_assignment_is_rejected(self) -> None:
        self.assert_leak_rejected("summary", SECRET_ASSIGN, "secret-assignment")

    def test_url_credentials_are_rejected(self) -> None:
        self.assert_leak_rejected(
            "summary", "see https://user:pass@example.com/x", "url-credentials"
        )

    def test_mask_forms_are_allowed(self) -> None:
        normalized = validate_spec(
            spec(
                summary="token: ***\nAPI_KEY=[REDACTED]\n```***```",
                points=["- key is ***"],
            )
        )
        self.assertIn("***", normalized["summary"])

    def test_find_forbidden_forms_returns_labels_only(self) -> None:
        labels = find_forbidden_forms(f"x {SECRET_NVIDIA} y")
        self.assertEqual(labels, ["nvidia-key"])
        self.assertEqual(find_forbidden_forms("clean text ***"), [])


class DeterminismTest(unittest.TestCase):
    def test_reordered_input_normalizes_identically(self) -> None:
        first = spec()
        reordered = dict(reversed(list(first.items())))
        self.assertEqual(validate_spec(first), validate_spec(reordered))
        self.assertEqual(
            json.dumps(validate_spec(first), sort_keys=True),
            json.dumps(validate_spec(reordered), sort_keys=True),
        )

    def test_task_and_prompt_are_deterministic(self) -> None:
        first = build_task_context(spec())
        second = build_task_context(json.loads(json.dumps(spec())))
        self.assertEqual(first, second)
        self.assertEqual(render_prompt(first), render_prompt(second))


class TaskContextTest(unittest.TestCase):
    def test_phases_plan_implement_new_head(self) -> None:
        task = build_task_context(spec())
        self.assertEqual(task["kind"], "review-fix-task")
        self.assertEqual(task["repo"], REPO)
        self.assertEqual(task["pr"], 56)
        self.assertEqual(task["head_sha"], HEAD)
        self.assertTrue(task["same_sha_forbidden"])
        names = [phase["name"] for phase in task["phases"]]
        self.assertEqual(names, ["plan", "implement", "new-head"])
        final = task["phases"][-1]
        self.assertTrue(final["requires_new_head"])
        self.assertEqual(final["forbid_head_sha"], HEAD)
        self.assertIn(SAME_HEAD_RULE, task["instruction"])

    def test_base_sha_is_carried_and_consistent(self) -> None:
        task = build_task_context(spec())
        self.assertEqual(task["base_sha"], OTHER)
        self.assertEqual(build_task_context(spec(), base_sha=OTHER)["base_sha"], OTHER)
        with self.assertRaises(ReviewFixSpecError) as ctx:
            build_task_context(spec(), base_sha=HEAD)
        self.assertIn("does not match spec base_sha", str(ctx.exception))
        with self.assertRaises(ReviewFixSpecError):
            build_task_context(spec(), base_sha="not-a-sha")

    def test_base_sha_absent_is_omitted(self) -> None:
        payload = spec()
        del payload["base_sha"]
        task = build_task_context(payload, base_sha=OTHER)
        self.assertEqual(task["base_sha"], OTHER)
        self.assertNotIn("base_sha", build_task_context(payload))

    def test_prompt_contains_points_and_rules(self) -> None:
        prompt = render_prompt(build_task_context(spec()))
        self.assertIn(f"{REPO}#56", prompt)
        self.assertIn(HEAD, prompt)
        self.assertIn("- fix the unsafe path check", prompt)
        self.assertIn("Тот же SHA не повторять", prompt)


class NewHeadTest(unittest.TestCase):
    def test_new_head_must_differ(self) -> None:
        self.assertEqual(assert_new_head(HEAD, OTHER), OTHER)
        with self.assertRaises(ReviewFixSpecError) as ctx:
            assert_new_head(HEAD, HEAD)
        self.assertIn("same SHA is forbidden", str(ctx.exception))

    def test_new_head_must_be_exact_sha(self) -> None:
        with self.assertRaises(ReviewFixSpecError):
            assert_new_head(HEAD, "abc1234")
        with self.assertRaises(ReviewFixSpecError):
            assert_new_head("short", OTHER)


class PayloadTest(unittest.TestCase):
    def test_extract_wrapped_spec(self) -> None:
        self.assertEqual(extract_spec(spec()), spec())
        self.assertEqual(extract_spec({"review_fix_spec": spec()}), spec())

    def test_extract_rejects_other_payload(self) -> None:
        with self.assertRaises(ReviewFixSpecError):
            extract_spec({"foo": 1})
        with self.assertRaises(ReviewFixSpecError):
            extract_spec("nope")

    def test_load_spec_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_text(json.dumps(spec()) + " " * 70000, encoding="utf-8")
            with self.assertRaises(ReviewFixSpecError) as ctx:
                load_spec(path)
            self.assertIn("too large", str(ctx.exception))

    def test_load_spec_exactly_64k_passes(self) -> None:
        # Ровно MAX_SPEC_BYTES байт валидного JSON — граница принята.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            body = json.dumps(spec())
            self.assertLess(len(body), MAX_SPEC_BYTES)
            path.write_text(body + " " * (MAX_SPEC_BYTES - len(body)), encoding="utf-8")
            self.assertEqual(path.stat().st_size, MAX_SPEC_BYTES)
            normalized = load_spec(path)
            self.assertEqual(normalized["pr"], 56)

    def test_load_spec_over_64k_bounded_read(self) -> None:
        # 64К+1 байт: отказ «too large», но чтение ограничено
        # MAX_SPEC_BYTES+1 — весь файл не попадает в память.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_bytes(b" " * (MAX_SPEC_BYTES + 1))
            opened: list[Path] = []
            real_open = Path.open

            def spy_open(self: Path, *args: object, **kwargs: object) -> object:
                opened.append(self)
                return real_open(self, *args, **kwargs)  # type: ignore[arg-type]

            with unittest.mock.patch.object(Path, "open", spy_open):
                with self.assertRaises(ReviewFixSpecError) as ctx:
                    load_spec(path)
            self.assertIn("too large", str(ctx.exception))
            # Stat-гейт отсекает 64К+1 ДО чтения: open не должен вызываться.
            self.assertEqual(opened, [])

    def test_load_spec_read_size_is_capped(self) -> None:
        # Spy на Path.open: чтение обязано идти с лимитом MAX_SPEC_BYTES+1,
        # безлимитный read_bytes() (size=-1) запрещён. Файл ровно 64К —
        # проходит stat-гейт, поэтому сам факт чтения происходит.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            body = json.dumps(spec())
            self.assertLess(len(body), MAX_SPEC_BYTES)
            path.write_text(body + " " * (MAX_SPEC_BYTES - len(body)), encoding="utf-8")
            sizes: list[int] = []
            real_open = Path.open

            def spy_open(self: Path, *args: object, **kwargs: object) -> object:
                handle = real_open(self, *args, **kwargs)  # type: ignore[arg-type]

                class Tracked:
                    def __enter__(inner: object) -> "Tracked":
                        handle.__enter__()  # type: ignore[attr-defined]
                        return inner

                    def __exit__(inner: object, *exc: object) -> bool:
                        return handle.__exit__(*exc)  # type: ignore[attr-defined]

                    def read(inner: object, size: int = -1, /) -> bytes:
                        sizes.append(size)
                        return handle.read(size)  # type: ignore[attr-defined]

                return Tracked()

            with unittest.mock.patch.object(Path, "open", spy_open):
                normalized = load_spec(path)
            self.assertEqual(normalized["pr"], 56)
            self.assertEqual(sizes, [MAX_SPEC_BYTES + 1])

    def test_load_spec_invalid_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            path.write_bytes(b'{"repo": "\xff\xfe"}')
            with self.assertRaises(ReviewFixSpecError) as ctx:
                load_spec(path)
            self.assertIn("UTF-8", str(ctx.exception))


class DispatchPayloadTest(unittest.TestCase):
    """Строгий контракт core: repository_dispatch review-fix."""

    def dispatch(self, **overrides: object) -> dict:
        payload: dict = {
            "repo": REPO,
            "pr": 56,
            "head_sha": HEAD,
            "head_ref": "feat/review-fix-run",
            "base_sha": OTHER,
            "spec": {
                "title": "meta-review: reject",
                "summary": "Verdict: `reject`\n\n- fix the unsafe path check",
                "points": ["- fix the unsafe path check"],
                "instruction": "Учти пункты и дай новый head.",
                "capped": False,
                "review_run_id": 300,
                "details_url": (
                    "https://github.com/free-autonomy-harness/fah-verify/actions/runs/777"
                ),
            },
        }
        payload.update(overrides)
        return payload

    def test_dispatch_payload_maps_to_canonical_spec(self) -> None:
        extracted = extract_spec(self.dispatch())
        self.assertEqual(extracted["kind"], "review-fix-spec")
        self.assertEqual(extracted["repo"], REPO)
        self.assertEqual(extracted["pr"], 56)
        self.assertEqual(extracted["head_sha"], HEAD)
        self.assertEqual(extracted["head_ref"], "feat/review-fix-run")
        self.assertEqual(extracted["base_sha"], OTHER)
        self.assertEqual(extracted["review_details_url"], (
            "https://github.com/free-autonomy-harness/fah-verify/actions/runs/777"
        ))
        normalized = validate_spec(
            extracted, expected_owner="free-autonomy-harness"
        )
        self.assertEqual(normalized["details_url"], (
            "https://github.com/free-autonomy-harness/fah-verify/actions/runs/777"
        ))
        task = build_task_context(normalized)
        self.assertEqual(task["base_sha"], OTHER)
        self.assertEqual(task["phases"][-1]["forbid_head_sha"], HEAD)

    def test_dispatch_capped_is_refused(self) -> None:
        payload = self.dispatch()
        payload["spec"]["capped"] = True
        with self.assertRaises(ReviewFixSpecError) as ctx:
            validate_spec(extract_spec(payload))
        self.assertIn("cap", str(ctx.exception))

    def test_dispatch_null_optionals_are_omitted(self) -> None:
        payload = self.dispatch()
        payload["spec"]["review_run_id"] = None
        payload["spec"]["details_url"] = None
        normalized = validate_spec(extract_spec(payload))
        self.assertNotIn("review_run_id", normalized)
        self.assertNotIn("review_details_url", normalized)

    def test_dispatch_bad_head_and_base(self) -> None:
        with self.assertRaises(ReviewFixSpecError) as ctx:
            validate_spec(extract_spec(self.dispatch(head_sha="abc1234")))
        self.assertIn("head_sha", str(ctx.exception))
        with self.assertRaises(ReviewFixSpecError) as ctx:
            validate_spec(extract_spec(self.dispatch(base_sha="z" * 40)))
        self.assertIn("base_sha", str(ctx.exception))

    def test_dispatch_without_spec_object_is_rejected(self) -> None:
        payload = self.dispatch()
        del payload["spec"]
        with self.assertRaises(ReviewFixSpecError):
            extract_spec(payload)


class DetailsUrlTest(unittest.TestCase):
    """Flat merger-спека: канон ``details_url`` + legacy ``review_details_url``.

    Merger (fah-manage-settings#138) пишет ``details_url`` на верхнем уровне;
    validator обязан принять его, а не молча отбросить.
    """

    def legacy_spec(self, url: str = DETAILS_URL) -> dict:
        payload = spec()
        del payload["details_url"]
        payload["review_details_url"] = url
        return payload

    def test_details_url_is_accepted_and_carried_to_task(self) -> None:
        normalized = validate_spec(spec())
        self.assertEqual(normalized["details_url"], DETAILS_URL)
        self.assertNotIn("review_details_url", normalized)
        task = build_task_context(spec())
        self.assertEqual(task["details_url"], DETAILS_URL)

    def test_legacy_review_details_url_is_accepted(self) -> None:
        normalized = validate_spec(self.legacy_spec())
        self.assertEqual(normalized["details_url"], DETAILS_URL)
        self.assertNotIn("review_details_url", normalized)
        task = build_task_context(self.legacy_spec())
        self.assertEqual(task["details_url"], DETAILS_URL)

    def test_both_forms_are_a_conflict(self) -> None:
        with self.assertRaises(ReviewFixSpecError) as ctx:
            validate_spec(spec(review_details_url=OTHER_DETAILS_URL))
        message = str(ctx.exception)
        self.assertIn("both", message)
        self.assertIn("details_url", message)
        # Значения URL не эхуются.
        self.assertNotIn(DETAILS_URL, message)
        self.assertNotIn(OTHER_DETAILS_URL, message)

    def test_empty_canonical_key_does_not_block_legacy(self) -> None:
        # Merger всегда пишет ключ details_url, но пустое значение = отсутствие.
        payload = self.legacy_spec()
        payload["details_url"] = ""
        self.assertEqual(validate_spec(payload)["details_url"], DETAILS_URL)

    def test_details_url_is_optional(self) -> None:
        payload = spec()
        del payload["details_url"]
        self.assertNotIn("details_url", validate_spec(payload))
        self.assertNotIn("details_url", build_task_context(payload))

    def test_invalid_details_url_is_rejected(self) -> None:
        for bad in (
            "not-a-url",
            "ftp://example.com/run",
            "file:///etc/passwd",
            "https://example.com/a b",
            "https://example.com/\x1b[31m",
            "https://example.com/" + "x" * 2048,
            123,
            ["https://example.com"],
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ReviewFixSpecError) as ctx:
                    validate_spec(spec(details_url=bad))
                self.assertNotIn("https://example.com", str(ctx.exception))

    def test_details_url_secret_is_not_echoed(self) -> None:
        for field in ("details_url", "review_details_url"):
            payload = spec(**{field: f"https://example.com/{SECRET_GITHUB}"})
            if field == "review_details_url":
                del payload["details_url"]
            with self.subTest(field=field):
                with self.assertRaises(ReviewFixSpecError) as ctx:
                    validate_spec(payload)
                message = str(ctx.exception)
                self.assertIn(field, message)
                self.assertIn("github-token", message)
                self.assertNotIn(SECRET_GITHUB, message)

    def test_normalized_spec_is_idempotent(self) -> None:
        normalized = validate_spec(spec())
        self.assertEqual(validate_spec(normalized), normalized)


WORKFLOW = ROOT / ".github" / "workflows" / "review-fix.yml"


def workflow_step(name: str) -> str:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    for step in doc["jobs"]["review-fix"]["steps"]:
        if step.get("name") == name:
            return step["run"]
    raise AssertionError(f"workflow step not found: {name}")


class WorkflowStepsTest(unittest.TestCase):
    """Шаги workflow гоняются как есть в фейковом workspace.

    Регрессия: шаги исполняются из GITHUB_WORKSPACE, а fah-work чекаутится в
    work/; импорт scripts.* из heredoc без sys.path.insert падал с
    ModuleNotFoundError в artifact-режиме.
    """

    def fake_workspace(self, root: Path) -> None:
        (root / "work").symlink_to(ROOT, target_is_directory=True)
        (root / "artifact").mkdir()

    def run_step(
        self, name: str, root: Path, env: dict | None = None
    ) -> subprocess.CompletedProcess:
        merged = dict(os.environ)
        merged.pop("PYTHONPATH", None)
        merged.update(env or {})
        return subprocess.run(
            ["bash", "-c", workflow_step(name)],
            cwd=root,
            capture_output=True,
            text=True,
            env=merged,
            check=False,
        )

    def resolve_mode(
        self, root: Path, event: str, mode: str = ""
    ) -> tuple[subprocess.CompletedProcess, str]:
        output = root / "mode_output"
        output.write_text("", encoding="utf-8")
        result = self.run_step(
            "Resolve mode",
            root,
            {
                "EVENT_NAME": event,
                "INPUT_MODE": mode,
                "GITHUB_OUTPUT": str(output),
            },
        )
        return result, output.read_text(encoding="utf-8")

    def test_extract_spec_from_artifact_resolves_work_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            (root / "artifact" / "manual-dev-merge-result.json").write_text(
                json.dumps({"review_fix_spec": spec()}), encoding="utf-8"
            )
            result = self.run_step("Extract spec from artifact", root)
            self.assertEqual(result.returncode, 0, result.stderr)
            written = json.loads(
                (root / "out" / "spec.input.json").read_text(encoding="utf-8")
            )
            self.assertEqual(written["head_sha"], HEAD)

    def test_extract_artifact_error_does_not_echo_raw_untrusted_path(self) -> None:
        # P4: путь из artifact'а -- недоверенный ввод. В ошибке ambiguous
        # допустимы только [A-Za-z0-9._/-] (без control/ANSI/workflow-команд).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            for name in ("one.json", "two.json"):
                (root / "artifact" / name).write_text(
                    json.dumps({"review_fix_spec": spec()}), encoding="utf-8"
                )
            nasty = root / "artifact" / "bad\n::error::evil name.json"
            nasty.write_text(
                json.dumps({"review_fix_spec": spec()}), encoding="utf-8"
            )
            result = self.run_step("Extract spec from artifact", root)
            self.assertNotEqual(result.returncode, 0)
            output = result.stdout + result.stderr
            self.assertIn("ambiguous artifact", output)
            self.assertNotIn("bad\n", output)
            self.assertNotIn("::error::", output)
            self.assertIn("bad___error__evil_name.json", output)

    def test_extract_artifact_success_prints_sanitized_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            (root / "artifact" / "ok name.json").write_text(
                json.dumps({"review_fix_spec": spec()}), encoding="utf-8"
            )
            result = self.run_step("Extract spec from artifact", root)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("ok_name.json", result.stdout)
            self.assertNotIn("ok name.json", result.stdout)

    def test_extract_artifact_ignores_symlink_and_oversized_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            target = root / "outside.json"
            target.write_text(
                json.dumps({"review_fix_spec": spec()}), encoding="utf-8"
            )
            (root / "artifact" / "link.json").symlink_to(target)
            (root / "artifact" / "huge.json").write_text(
                "{\"review_fix_spec\": " + " " * (1048576 + 10) + "}",
                encoding="utf-8",
            )
            result = self.run_step("Extract spec from artifact", root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("no review-fix-spec found", result.stderr)

    def test_extract_artifact_caps_json_file_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            for index in range(201):
                (root / "artifact" / f"f{index:03d}.json").write_text(
                    "{}", encoding="utf-8"
                )
            result = self.run_step("Extract spec from artifact", root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("more than 200 JSON files", result.stderr)

    def test_resolve_artifact_repository_resolves_work_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            output = root / "github_output"
            output.write_text("", encoding="utf-8")
            result = self.run_step(
                "Resolve artifact repository",
                root,
                {
                    "ARTIFACT_REPO": "free-autonomy-harness/fah-manage-settings",
                    "OWNER": "free-autonomy-harness",
                    "GITHUB_OUTPUT": str(output),
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            written = output.read_text(encoding="utf-8")
            self.assertIn(
                "repo=free-autonomy-harness/fah-manage-settings", written
            )
            self.assertIn("name=fah-manage-settings", written)

    def test_repository_dispatch_maps_to_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, written = self.resolve_mode(root, "repository_dispatch")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("mode=run", written)
            # Защитный дефолт: dispatch без mode не должен молча уходить в run
            # от имени workflow_dispatch.
            result, written = self.resolve_mode(root, "workflow_dispatch")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("mode=validate", written)
            result, written = self.resolve_mode(root, "workflow_dispatch", "run")
            self.assertIn("mode=run", written)
            result, _ = self.resolve_mode(root, "workflow_dispatch", "bogus")
            self.assertNotEqual(result.returncode, 0)

    def test_validate_mode_reaches_success_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            result = self.run_step(
                "Materialize inline spec",
                root,
                {"SPEC_JSON": json.dumps(spec()), "SPEC_OBJECT": "null"},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            result = self.run_step(
                "Validate review-fix spec",
                root,
                {"EXPECTED_OWNER": "free-autonomy-harness", "BASE_SHA": OTHER},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "out" / "review-fix-task.json").exists())
            summary = root / "summary.md"
            result = self.run_step(
                "Validate mode summary",
                root,
                {
                    "REPO": REPO,
                    "PR": "56",
                    "HEAD_SHA": HEAD,
                    "HEAD_REF": "feat/review-fix-run",
                    "GITHUB_STEP_SUMMARY": str(summary),
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(
                "spec validated; agent run not started (mode=validate)",
                result.stdout,
            )
            self.assertIn("mode=validate", summary.read_text(encoding="utf-8"))

    def test_run_mode_is_delegated_to_task_runner(self) -> None:
        doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        names = [step.get("name") for step in doc["jobs"]["review-fix"]["steps"]]
        self.assertNotIn("Issue-less agent run is blocked", names)
        agent_run = doc["jobs"]["agent-run"]
        self.assertEqual(agent_run["uses"], "./.github/workflows/task-runner.yml")
        self.assertIn("mode == 'run'", agent_run["if"])

    def test_garbage_spec_fails_in_both_modes(self) -> None:
        # Валидация общая для режимов: у шага нет mode-условия, поэтому
        # мусорная спека падает и в validate, и в run.
        doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        validate_step = next(
            step
            for step in doc["jobs"]["review-fix"]["steps"]
            if step.get("name") == "Validate review-fix spec"
        )
        self.assertNotIn("if", validate_step)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            result = self.run_step(
                "Materialize inline spec",
                root,
                {"SPEC_JSON": "{not json", "SPEC_OBJECT": "null"},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            result = self.run_step(
                "Validate review-fix spec",
                root,
                {"EXPECTED_OWNER": "free-autonomy-harness", "BASE_SHA": ""},
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not valid JSON", result.stderr)

    def test_exact_head_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            subprocess.run(["git", "init", "-q", str(target)], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(target),
                    "-c",
                    "user.name=test",
                    "-c",
                    "user.email=test@example.com",
                    "commit",
                    "-q",
                    "--allow-empty",
                    "-m",
                    "x",
                ],
                check=True,
            )
            head = subprocess.run(
                ["git", "-C", str(target), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            bad = self.run_step("Verify checked-out head", root, {"EXPECTED": OTHER})
            self.assertNotEqual(bad.returncode, 0)
            good = self.run_step("Verify checked-out head", root, {"EXPECTED": head})
            self.assertEqual(good.returncode, 0, good.stderr)

    def test_leaking_spec_fails_without_echo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            result = self.run_step(
                "Materialize inline spec",
                root,
                {
                    "SPEC_JSON": json.dumps(spec(title=f"leak {SECRET_NVIDIA}")),
                    "SPEC_OBJECT": "null",
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            result = self.run_step(
                "Validate review-fix spec",
                root,
                {"EXPECTED_OWNER": "free-autonomy-harness", "BASE_SHA": ""},
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("nvidia-key", result.stderr)
            self.assertNotIn(SECRET_NVIDIA, result.stderr)


class CliTest(unittest.TestCase):
    def test_validate_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            spec_path = tmp_path / "spec.json"
            spec_path.write_text(json.dumps(spec()), encoding="utf-8")
            out_dir = tmp_path / "out"
            github_output = tmp_path / "github_output"
            github_output.write_text("", encoding="utf-8")
            result = run_cli(
                "validate",
                "--spec",
                str(spec_path),
                "--out-dir",
                str(out_dir),
                "--expected-owner",
                "free-autonomy-harness",
                "--base-sha",
                OTHER,
                env={"GITHUB_OUTPUT": str(github_output)},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            normalized = json.loads(
                (out_dir / "review-fix-spec.json").read_text(encoding="utf-8")
            )
            task = json.loads(
                (out_dir / "review-fix-task.json").read_text(encoding="utf-8")
            )
            prompt = (out_dir / "review-fix-prompt.md").read_text(encoding="utf-8")
            self.assertEqual(normalized["head_sha"], HEAD)
            self.assertEqual(task["kind"], "review-fix-task")
            self.assertIn("implement", prompt)
            outputs = github_output.read_text(encoding="utf-8")
            self.assertIn(f"head_sha={HEAD}", outputs)
            self.assertIn("repo_name=fah-work", outputs)

    def test_garbage_json_fails_without_echoing_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.json"
            spec_path.write_text("{not json", encoding="utf-8")
            result = run_cli(
                "validate",
                "--spec",
                str(spec_path),
                "--out-dir",
                str(Path(tmp) / "out"),
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("not valid JSON", result.stderr)
            self.assertNotIn("{not json", result.stderr)

    def test_forbidden_form_failure_does_not_echo_secret(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = Path(tmp) / "spec.json"
            spec_path.write_text(
                json.dumps(spec(summary=f"leak {SECRET_NVIDIA}")), encoding="utf-8"
            )
            result = run_cli(
                "validate",
                "--spec",
                str(spec_path),
                "--out-dir",
                str(Path(tmp) / "out"),
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("nvidia-key", result.stderr)
            self.assertNotIn(SECRET_NVIDIA, result.stderr)

    def test_check_new_head(self) -> None:
        same = run_cli("check-new-head", "--old", HEAD, "--new", HEAD)
        self.assertEqual(same.returncode, 1)
        fresh = run_cli("check-new-head", "--old", HEAD, "--new", OTHER)
        self.assertEqual(fresh.returncode, 0, fresh.stderr)


if __name__ == "__main__":
    unittest.main()
