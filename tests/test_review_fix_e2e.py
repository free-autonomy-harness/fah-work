"""E2E work-side review-fix without an issue: merger spec -> task -> new head.

Покрывает ровно work-сторону контура review-fix (fah-core#376):

  * merger artifact ``review_fix_spec`` (формат fah-manage-settings#138)
    извлекается ``extract_spec`` и нормализуется ``validate_spec``;
  * ``build_task_context`` даёт plan -> implement -> new-head, а prompt несёт
    exact head, reject-пункты и запрет повторять тот же SHA;
  * ``assert_new_head`` отказывает на том же SHA и пропускает новый;
  * capped=true / action=cap-reached не запускаются;
  * отсутствие base_sha -- фактическое поведение (см. BaseShaContractTest);
  * шаги review-fix.yml гоняются на фейковом GitHub: только
    GET /repos/<repo>/pulls/<pr>, ноль запросов к /issues и ноль POST;
  * значения env-секретов не попадают ни в prompt, ни в тексты ошибок.

Сеть и настоящий GitHub не используются: urllib.request.urlopen подменяется
sitecustomize-двойником в подпроцессе, все запросы пишутся в лог.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.review_fix_spec import (  # noqa: E402
    SAME_HEAD_RULE,
    ReviewFixSpecError,
    assert_new_head,
    build_task_context,
    extract_spec,
    render_prompt,
    validate_spec,
)

WORKFLOW = ROOT / ".github" / "workflows" / "review-fix.yml"

HEAD = "a" * 40
NEW_HEAD = "b" * 40
BASE = "c" * 40
REPO = "free-autonomy-harness/fah-work"
PR = 56
HEAD_REF = "feat/review-fix-run"
MERGER_RUN = 4242
DETAILS_URL = (
    "https://github.com/free-autonomy-harness/fah-verify/actions/runs/4242"
)


def _fake(prefix: str, body: str) -> str:
    """Синтетический секрет, собранный в рантайме: литерал не попадает в diff."""
    return prefix + body


# Значения выглядят как секреты (формы ловятся review_fix_spec), но фейковые.
ENV_SECRETS = {
    "GH_TOKEN": _fake("ghs_", "sentinelEnvTokenValue00000000001"),
    "NVIDIA_API_KEY": _fake("nvapi-", "sentinelEnvNvidiaValue0000000001"),
    "SUBQ_API_KEY": _fake("sk-", "sentinelEnvSubqValue0000000000001"),
    "AWS_SECRET_ACCESS_KEY": _fake("sentinel", "AwsSecretAccessKeyValue0001"),
}
FAKE_GH_TOKEN = "fake-workflow-token-for-e2e"


def merger_spec(**overrides: object) -> dict:
    """review_fix_spec в том виде, в каком его пишет merger (manage-settings#138).

    Поля повторяют ``build_review_fix_spec``: exact head, masked title/summary/
    points, ordinal/cap и action. ``base_sha`` merger НЕ кладёт -- это отдельно
    проверяется в BaseShaContractTest.
    """
    spec: dict = {
        "version": 1,
        "kind": "review-fix-spec",
        "emitted": True,
        "repo": REPO,
        "pr": PR,
        "head_sha": HEAD,
        "head_ref": HEAD_REF,
        "review_run_id": MERGER_RUN,
        "details_url": DETAILS_URL,
        "title": "meta-review: reject",
        "summary": (
            "Verdict: `reject`\n\n"
            "- fix the unsafe path check\n"
            "- add a regression test"
        ),
        "points": ["- fix the unsafe path check", "- add a regression test"],
        "signal_ordinal": 1,
        "cap": 2,
        "capped": False,
        "instruction": "Учти пункты meta-review и дай новый head.",
        "action": "spec-only",
    }
    spec.update(overrides)
    return spec


class MergerSpecNormalizationE2E(unittest.TestCase):
    def test_merger_artifact_extracts_and_normalizes(self) -> None:
        artifact = {
            "review_fix_spec": merger_spec(
                title="  meta-review: reject  ",
                summary=" Verdict: `reject` ",
                points=[
                    "- fix the unsafe path check",
                    "",
                    "   ",
                    "- add a regression test",
                ],
                unknown_future_field={"x": 1},
            )
        }
        extracted = extract_spec(artifact)
        self.assertEqual(extracted["kind"], "review-fix-spec")

        normalized = validate_spec(
            extracted,
            expected_owner="free-autonomy-harness",
            expected_repo=REPO,
        )
        self.assertEqual(normalized["version"], 1)
        self.assertEqual(normalized["kind"], "review-fix-spec")
        self.assertTrue(normalized["emitted"])
        self.assertEqual(normalized["repo"], REPO)
        self.assertEqual(normalized["pr"], PR)
        self.assertEqual(normalized["head_sha"], HEAD)
        self.assertEqual(normalized["head_ref"], HEAD_REF)
        self.assertEqual(normalized["title"], "meta-review: reject")
        self.assertEqual(normalized["summary"], "Verdict: `reject`")
        self.assertEqual(
            normalized["points"],
            ["- fix the unsafe path check", "- add a regression test"],
        )
        self.assertEqual(normalized["review_run_id"], MERGER_RUN)
        self.assertEqual(normalized["signal_ordinal"], 1)
        self.assertEqual(normalized["cap"], 2)
        self.assertNotIn("unknown_future_field", normalized)

        # Нормализация детерминирована и не зависит от порядка ключей входа.
        reordered = dict(reversed(list(extracted.items())))
        self.assertEqual(
            json.dumps(normalized, sort_keys=True),
            json.dumps(validate_spec(reordered), sort_keys=True),
        )


class TaskContextPromptE2E(unittest.TestCase):
    def test_prompt_has_exact_head_points_and_plan_implement_order(self) -> None:
        task = build_task_context(merger_spec())
        self.assertEqual(
            [phase["name"] for phase in task["phases"]],
            ["plan", "implement", "new-head"],
        )
        final = task["phases"][-1]
        self.assertTrue(final["requires_new_head"])
        self.assertEqual(final["forbid_head_sha"], HEAD)
        self.assertTrue(task["same_sha_forbidden"])

        prompt = render_prompt(task)
        self.assertIn(HEAD, prompt)
        self.assertIn("- fix the unsafe path check", prompt)
        self.assertIn("- add a regression test", prompt)
        self.assertIn(SAME_HEAD_RULE, prompt)
        self.assertIn("Тот же SHA не повторять", prompt)
        # plan -> implement: план идёт до реализации.
        self.assertLess(prompt.index("plan:"), prompt.index("implement:"))


class NewHeadGateE2E(unittest.TestCase):
    def test_same_head_is_refused(self) -> None:
        with self.assertRaises(ReviewFixSpecError) as ctx:
            assert_new_head(HEAD, HEAD)
        self.assertIn("same SHA is forbidden", str(ctx.exception))

    def test_different_head_is_accepted(self) -> None:
        self.assertEqual(assert_new_head(HEAD, NEW_HEAD), NEW_HEAD)

    def test_non_exact_new_head_is_refused(self) -> None:
        for bad in (HEAD[:12], HEAD.upper(), "0" * 40, None, 123):
            with self.subTest(bad=bad):
                with self.assertRaises(ReviewFixSpecError):
                    assert_new_head(HEAD, bad)  # type: ignore[arg-type]


class CapRefusalE2E(unittest.TestCase):
    def test_capped_true_is_refused(self) -> None:
        with self.assertRaises(ReviewFixSpecError) as ctx:
            build_task_context(merger_spec(capped=True, action="cap-reached"))
        self.assertIn("cap is reached", str(ctx.exception))

    def test_cap_reached_action_is_refused(self) -> None:
        with self.assertRaises(ReviewFixSpecError) as ctx:
            build_task_context(merger_spec(capped=False, action="cap-reached"))
        self.assertIn("cap is reached", str(ctx.exception))

    def test_capped_true_wins_over_spec_only_action(self) -> None:
        with self.assertRaises(ReviewFixSpecError):
            build_task_context(merger_spec(capped=True, action="spec-only"))

    def test_capped_artifact_without_spec_is_not_runnable(self) -> None:
        # maybe_emit_review_fix_spec на cap кладёт только отметку, без спеки.
        with self.assertRaises(ReviewFixSpecError):
            extract_spec(
                {"emitted": False, "capped": True, "cap": 2, "signal_ordinal": 3}
            )


class BaseShaContractTest(unittest.TestCase):
    """Фактическое поведение base_sha (зафиксировано, не догадка).

    merger-спека fah-manage-settings#138 поля base_sha НЕ несёт. work при этом
    не падает: base_sha просто отсутствует в task-контексте, head на его место
    не подставляется. Явный base_sha (аргумент workflow/CLI) переносится в
    task, а конфликт с base_sha спеки -- fail-closed.
    """

    def test_missing_base_sha_is_omitted_not_substituted(self) -> None:
        spec = merger_spec()
        self.assertNotIn("base_sha", spec)
        task = build_task_context(spec)
        self.assertNotIn("base_sha", task)
        self.assertEqual(task["head_sha"], HEAD)
        self.assertNotIn("base_sha", render_prompt(task))

    def test_explicit_base_sha_is_carried(self) -> None:
        task = build_task_context(merger_spec(), base_sha=BASE)
        self.assertEqual(task["base_sha"], BASE)
        self.assertEqual(
            build_task_context(merger_spec(base_sha=BASE))["base_sha"], BASE
        )

    def test_conflicting_base_sha_fails_closed(self) -> None:
        with self.assertRaises(ReviewFixSpecError) as ctx:
            build_task_context(merger_spec(base_sha=BASE), base_sha=HEAD)
        self.assertIn("does not match spec base_sha", str(ctx.exception))


class SecretHygieneE2E(unittest.TestCase):
    def test_prompt_and_errors_never_carry_env_secrets(self) -> None:
        with mock.patch.dict(os.environ, ENV_SECRETS):
            prompt = render_prompt(build_task_context(merger_spec()))
            for name, value in ENV_SECRETS.items():
                self.assertNotIn(value, prompt, f"{name} leaked into prompt")

            leaked = ENV_SECRETS["GH_TOKEN"]
            with self.assertRaises(ReviewFixSpecError) as ctx:
                build_task_context(merger_spec(summary=f"token {leaked}"))
            message = str(ctx.exception)
            self.assertIn("github-token", message)
            for name, value in ENV_SECRETS.items():
                self.assertNotIn(value, message, f"{name} leaked into error")


def workflow_step(name: str) -> str:
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    for step in doc["jobs"]["review-fix"]["steps"]:
        if step.get("name") == name:
            return step["run"]
    raise AssertionError(f"workflow step not found: {name}")


def run_step(
    name: str, root: Path, env: dict | None = None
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


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def make_target_repo(root: Path) -> tuple[Path, str, str]:
    """Ветка PR: base-коммит и head-коммит поверх него."""
    target = root / "target"
    target.mkdir()
    git("init", "-q", cwd=target)
    committer = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    git(*committer, "commit", "-q", "--allow-empty", "-m", "base", cwd=target)
    base = git("rev-parse", "HEAD", cwd=target)
    git(*committer, "commit", "-q", "--allow-empty", "-m", "head", cwd=target)
    head = git("rev-parse", "HEAD", cwd=target)
    return target, base, head


FAKE_GH_SITECUSTOMIZE = '''\
"""Test double for the workflow's read-only GitHub call.

Paints over urllib.request.urlopen in the subprocess: every request is
appended to FAKE_GH_LOG and answered with the canned PR payload from
FAKE_GH_RESPONSE. No socket is ever opened.
"""
import json
import os
import urllib.request

_LOG = os.environ["FAKE_GH_LOG"]
_RESPONSE = os.environ["FAKE_GH_RESPONSE"].encode("utf-8")


class _CannedResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self, *args, **kwargs):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _urlopen(request, *args, **kwargs):
    entry = {"method": request.get_method(), "url": request.full_url}
    with open(_LOG, "a", encoding="utf-8") as handle:
        print(json.dumps(entry), file=handle)
    return _CannedResponse(_RESPONSE)


urllib.request.urlopen = _urlopen
'''


def pr_payload(
    *, head_sha: str, head_ref: str = HEAD_REF, base_sha: str = BASE
) -> dict:
    return {
        "state": "open",
        "merged": False,
        "head": {
            "sha": head_sha,
            "ref": head_ref,
            "repo": {"full_name": REPO},
        },
        "base": {
            "sha": base_sha,
            "repo": {"full_name": REPO},
        },
    }


class WorkflowFakeGithubE2E(unittest.TestCase):
    """Шаги review-fix.yml как есть, GitHub -- фейковый, сеть не трогается."""

    def fake_workspace(self, root: Path) -> None:
        (root / "work").symlink_to(ROOT, target_is_directory=True)

    def install_fake_github(self, root: Path, payload: dict) -> tuple[dict, Path]:
        shim = root / "fake-gh"
        shim.mkdir()
        (shim / "sitecustomize.py").write_text(
            FAKE_GH_SITECUSTOMIZE, encoding="utf-8"
        )
        log = root / "fake-gh.log"
        log.write_text("", encoding="utf-8")
        env = {
            "PYTHONPATH": str(shim),
            "FAKE_GH_LOG": str(log),
            "FAKE_GH_RESPONSE": json.dumps(payload),
            "GH_TOKEN": FAKE_GH_TOKEN,
        }
        return env, log

    def read_log(self, log: Path) -> list[dict]:
        return [
            json.loads(line)
            for line in log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def assert_read_only_pr_requests(self, log: Path) -> list[dict]:
        entries = self.read_log(log)
        self.assertEqual(len(entries), 1, entries)
        self.assertEqual(entries[0]["method"], "GET")
        self.assertEqual(
            entries[0]["url"],
            f"https://api.github.com/repos/{REPO}/pulls/{PR}",
        )
        for entry in entries:
            self.assertNotIn("/issues", entry["url"])
            self.assertNotEqual(entry["method"], "POST")
        return entries

    def test_validate_mode_reads_only_the_pr_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            _, base_sha, head_sha = make_target_repo(root)

            result = run_step(
                "Materialize inline spec",
                root,
                {
                    "SPEC_JSON": json.dumps(merger_spec(head_sha=head_sha)),
                    "SPEC_OBJECT": "null",
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            result = run_step(
                "Validate review-fix spec",
                root,
                {
                    "EXPECTED_OWNER": "free-autonomy-harness",
                    "BASE_SHA": base_sha,
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            task = json.loads(
                (root / "out" / "review-fix-task.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(task["head_sha"], head_sha)
            # merger base_sha не шлёт: он пришёл аргументом workflow.
            self.assertEqual(task["base_sha"], base_sha)

            gh_env, log = self.install_fake_github(
                root, pr_payload(head_sha=head_sha, base_sha=base_sha)
            )
            pr_output = root / "pr.out"
            pr_output.write_text("", encoding="utf-8")
            result = run_step(
                "Resolve live PR head (read-only)",
                root,
                {
                    **gh_env,
                    "REPO": REPO,
                    "PR": str(PR),
                    "HEAD_SHA": head_sha,
                    "HEAD_REF": HEAD_REF,
                    "BASE_SHA": base_sha,
                    "GITHUB_OUTPUT": str(pr_output),
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("is open at", result.stdout)
            # Фактический base живого PR отдан как output (не напечатан).
            self.assertIn(f"base_sha={base_sha}", pr_output.read_text(encoding="utf-8"))
            self.assertNotIn(f"base_sha={base_sha}", result.stdout)
            self.assert_read_only_pr_requests(log)
            self.assertNotIn(FAKE_GH_TOKEN, result.stdout + result.stderr)

            result = run_step(
                "Verify checked-out head", root, {"EXPECTED": head_sha}
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_stale_spec_head_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)

            result = run_step(
                "Materialize inline spec",
                root,
                {"SPEC_JSON": json.dumps(merger_spec()), "SPEC_OBJECT": "null"},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            result = run_step(
                "Validate review-fix spec",
                root,
                {"EXPECTED_OWNER": "free-autonomy-harness", "BASE_SHA": ""},
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            gh_env, log = self.install_fake_github(
                root, pr_payload(head_sha=NEW_HEAD)
            )
            result = run_step(
                "Resolve live PR head (read-only)",
                root,
                {
                    **gh_env,
                    "REPO": REPO,
                    "PR": str(PR),
                    "HEAD_SHA": HEAD,
                    "HEAD_REF": HEAD_REF,
                    "BASE_SHA": "",
                },
            )
            self.assertNotEqual(result.returncode, 0)
            output = result.stdout + result.stderr
            self.assertIn("PR head SHA differs from spec head_sha", output)
            self.assertIn("stale spec", output)
            self.assert_read_only_pr_requests(log)
            # До task-runner дело не дошло: канонический task-spec не собран.
            self.assertFalse((root / "out" / "task-spec.json").exists())

    def run_validate_sequence(
        self,
        root: Path,
        spec: dict,
        *,
        base_sha: str = "",
        live_pr: dict | None = None,
    ) -> tuple[subprocess.CompletedProcess, Path]:
        """Materialize -> Validate -> live PR -> exact head -> task-spec.

        ``live_pr`` -- ответ фейкового GitHub для шага Resolve live PR head;
        без него шаг пропускается (BASE_SHA обязателен).
        """
        result = run_step(
            "Materialize inline spec",
            root,
            {"SPEC_JSON": json.dumps(spec), "SPEC_OBJECT": "null"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        result = run_step(
            "Validate review-fix spec",
            root,
            {
                "EXPECTED_OWNER": "free-autonomy-harness",
                "BASE_SHA": base_sha,
            },
        )
        task_output = root / "task.out"
        task_output.write_text("", encoding="utf-8")
        if result.returncode != 0:
            return result, task_output
        live_base = ""
        if live_pr is not None:
            gh_env, _ = self.install_fake_github(root, live_pr)
            pr_output = root / "pr.out"
            pr_output.write_text("", encoding="utf-8")
            result = run_step(
                "Resolve live PR head (read-only)",
                root,
                {
                    **gh_env,
                    "REPO": REPO,
                    "PR": str(PR),
                    "HEAD_SHA": spec["head_sha"],
                    "HEAD_REF": HEAD_REF,
                    "BASE_SHA": base_sha,
                    "GITHUB_OUTPUT": str(pr_output),
                },
            )
            if result.returncode != 0:
                return result, task_output
            for line in pr_output.read_text(encoding="utf-8").splitlines():
                if line.startswith("base_sha="):
                    live_base = line.split("=", 1)[1]
            result = run_step(
                "Verify checked-out head",
                root,
                {"EXPECTED": spec["head_sha"]},
            )
            if result.returncode != 0:
                return result, task_output
        result = run_step(
            "Build canonical task spec",
            root,
            {
                "BASE_SHA": base_sha,
                "LIVE_BASE_SHA": live_base,
                "HEAD_SHA": spec["head_sha"],
                "OWNER": "free-autonomy-harness",
                "GITHUB_OUTPUT": str(task_output),
                **ENV_SECRETS,
            },
        )
        return result, task_output

    def test_run_mode_builds_canonical_task_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            _, base_sha, head_sha = make_target_repo(root)
            spec = merger_spec(head_sha=head_sha)
            result, task_output = self.run_validate_sequence(
                root,
                spec,
                live_pr=pr_payload(head_sha=head_sha, base_sha=base_sha),
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            spec = json.loads(
                (root / "out" / "task-spec.json").read_text(encoding="utf-8")
            )
            self.assertEqual(spec["kind"], "pr-fix")
            self.assertEqual(spec["repo"], REPO)
            self.assertEqual(spec["pr"], PR)
            self.assertEqual(spec["head_sha"], head_sha)
            self.assertEqual(spec["head_ref"], HEAD_REF)
            self.assertEqual(spec["base_sha"], base_sha)
            self.assertEqual(
                spec["token_scope"],
                {"contents": "write", "pull_requests": "read", "actions": "read"},
            )
            self.assertEqual(
                spec["constraints"], {"no_repeat_sha": True, "max_attempts": 1}
            )

            # GITHUB_OUTPUT: heredoc json<<DELIM с тем же JSON.
            lines = task_output.read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines[0].startswith("json<<TASK_SPEC_"))
            delimiter = lines[0][len("json<<"):]
            self.assertEqual(lines[-1], delimiter)
            self.assertEqual(json.loads("\n".join(lines[1:-1])), spec)
            # Секреты окружения в task-spec не попадают.
            for name, value in ENV_SECRETS.items():
                self.assertNotIn(value, json.dumps(spec), f"{name} leaked")
                self.assertNotIn(value, task_output.read_text(encoding="utf-8"))

    def test_capped_reject_never_builds_task_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            result, _ = self.run_validate_sequence(
                root, merger_spec(capped=True, action="cap-reached")
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("cap is reached", result.stderr)
            self.assertFalse((root / "out" / "task-spec.json").exists())

    def test_secret_in_summary_fails_without_echo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fake_workspace(root)
            sentinel = ENV_SECRETS["GH_TOKEN"]
            result, _ = self.run_validate_sequence(
                root, merger_spec(summary=f"Verdict: reject {sentinel}")
            )
            self.assertNotEqual(result.returncode, 0)
            output = result.stdout + result.stderr
            self.assertIn("github-token", output)
            self.assertNotIn(sentinel, output)
            self.assertFalse((root / "out" / "task-spec.json").exists())


class ReviewFixWiringTest(unittest.TestCase):
    """W2: run-режим делегирует в task-runner, push остаётся один."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.doc = yaml.safe_load(cls.text)

    def test_agent_run_calls_task_runner(self) -> None:
        job = self.doc["jobs"]["agent-run"]
        self.assertEqual(job["uses"], "./.github/workflows/task-runner.yml")
        self.assertIn("review-fix", job["needs"])
        self.assertIn("mode == 'run'", job["if"])
        self.assertNotIn("always()", job["if"])
        self.assertEqual(
            job["with"]["task_spec_json"],
            "${{ needs['review-fix'].outputs.task_spec_json }}",
        )
        self.assertEqual(
            set(job["secrets"]),
            {
                "APP_ID",
                "APP_PRIVATE_KEY",
                "NVIDIA_API_KEY",
                "SUBQ_API_KEY",
                *(f"SUBQ_API_KEY_{i}" for i in range(2, 17)),
            },
        )
        self.assertEqual(
            job["permissions"], {"contents": "read", "actions": "read"}
        )

    def test_agent_run_passes_slot_key_without_secret_dump(self) -> None:
        """Ключ слота резолвит вызывающий (как в agent.yml task): выражение
        приоритетно, legacy-одиночка только при одном слоте; значений нет."""
        secrets = self.doc["jobs"]["agent-run"]["secrets"]
        self.assertEqual(
            secrets["NVIDIA_API_KEY"],
            "${{ secrets[format('NVIDIA_API_KEY_{0}', needs['review-fix'].outputs.slot)]"
            " || (needs['review-fix'].outputs.slots == '1' && secrets.NVIDIA_API_KEY) || '' }}",
        )
        for name, value in secrets.items():
            if name.startswith("SUBQ_API_KEY"):
                self.assertEqual(value, f"${{{{ secrets.{name} }}}}", name)
        for forbidden in ("toJSON(secrets)", "toJson(secrets)"):
            self.assertNotIn(forbidden, self.text)

    def test_agent_run_never_passes_token_or_raw_secrets(self) -> None:
        job = self.doc["jobs"]["agent-run"]
        self.assertNotIn("TASK_TOKEN", job.get("secrets") or {})
        for name, value in (job.get("with") or {}).items():
            with self.subTest(input=name):
                self.assertNotIn("${{ secrets.", str(value))

    def test_review_fix_job_has_no_push(self) -> None:
        self.assertNotIn("git push", self.text)
        job = self.doc["jobs"]["review-fix"]
        for step in job["steps"]:
            self.assertNotIn("git push", step.get("run") or "")

    def test_blocker_step_removed_and_run_mode_is_wired(self) -> None:
        names = [s.get("name") for s in self.doc["jobs"]["review-fix"]["steps"]]
        self.assertNotIn("Issue-less agent run is blocked", names)
        task_spec = next(
            s for s in self.doc["jobs"]["review-fix"]["steps"]
            if s.get("name") == "Build canonical task spec"
        )
        self.assertEqual(task_spec["if"], "steps.mode.outputs.mode == 'run'")
        # Шаг идёт после exact-head проверки: сначала checkout сверен.
        self.assertLess(names.index("Verify checked-out head"), names.index("Build canonical task spec"))

    def test_job_outputs_feed_agent_run(self) -> None:
        outputs = self.doc["jobs"]["review-fix"]["outputs"]
        self.assertEqual(
            outputs["task_spec_json"], "${{ steps.task-spec.outputs.json }}"
        )
        self.assertEqual(outputs["base_sha"], "${{ steps.pr.outputs.base_sha }}")
        self.assertEqual(
            outputs["slot"], "${{ steps.key-slot.outputs.slot }}"
        )
        self.assertEqual(
            outputs["slots"], "${{ steps.key-slot.outputs.slots }}"
        )

    def test_agent_run_passes_slot_key_like_agent_task_mode(self) -> None:
        """Run-режим берёт ключ своего слота, как job task в agent.yml.

        Секрет NVIDIA_API_KEY в репо не заведён: ключи живут слотами
        NVIDIA_API_KEY_<N>. Зеркало agent.yml (needs.plan.outputs.slot):
        секрет слота из outputs job review-fix, legacy-одиночка допустима
        только при одном слоте.
        """
        key = self.doc["jobs"]["agent-run"]["secrets"]["NVIDIA_API_KEY"]
        slot = (
            "secrets[format('NVIDIA_API_KEY_{0}', "
            "needs['review-fix'].outputs.slot)]"
        )
        self.assertIn(slot, key)
        # Legacy-одиночка допустима только при одном слоте -- как в agent.yml.
        self.assertIn("needs['review-fix'].outputs.slots == '1'", key)
        self.assertIn("secrets.NVIDIA_API_KEY", key)
        self.assertLess(key.index(slot), key.index("secrets.NVIDIA_API_KEY"))

    def test_review_fix_job_resolves_key_slot_like_agent_plan(self) -> None:
        step = next(
            s for s in self.doc["jobs"]["review-fix"]["steps"]
            if s.get("name") == "Resolve key slot"
        )
        # Ёмкость -- vars.HARNESS_KEY_SLOTS (как в plan agent.yml), через env.
        self.assertEqual(step["env"]["KEY_SLOTS"],
                         "${{ vars.HARNESS_KEY_SLOTS || '1' }}")
        self.assertEqual(step["id"], "key-slot")


class ResolveKeySlotStepE2E(unittest.TestCase):
    """Шаг "Resolve key slot" как есть: issue-less слот = 1, ёмкость из vars.

    review-fix не имеет дискриминатора (issue нет), поэтому слот всегда 1;
    валидация ёмкости -- то же правило, что в plan agent.yml. Значения
    секретов шаг не получает вовсе и ничего, кроме slot/slots, не печатает.
    """

    def run_key_slot(
        self, root: Path, key_slots: str | None
    ) -> tuple[subprocess.CompletedProcess, str]:
        output = root / "key-slot.out"
        output.write_text("", encoding="utf-8")
        env = {"GITHUB_OUTPUT": str(output), "KEY_SLOTS": key_slots or ""}
        result = run_step("Resolve key slot", root, env)
        return result, output.read_text(encoding="utf-8")

    def test_issue_less_slot_is_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, output = self.run_key_slot(Path(tmp), None)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("slot=1", output)
            self.assertIn("slots=1", output)

    def test_capacity_from_vars_garbage_normalized_to_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, output = self.run_key_slot(root, "15")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("slot=1", output)
            self.assertIn("slots=15", output)
            result, output = self.run_key_slot(root, "not-a-number")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("slot=1", output)
            self.assertIn("slots=1", output)

    def test_step_prints_only_slot_counters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, output = self.run_key_slot(Path(tmp), "3")
            self.assertEqual(result.returncode, 0, result.stderr)
            for line in output.splitlines():
                self.assertRegex(line, r"^(slot|slots)=\d+$")
            # Значений ключей в шаге нет и в выводе быть не может.
            self.assertNotIn("nvapi-", result.stdout + result.stderr + output)


if __name__ == "__main__":
    unittest.main()
