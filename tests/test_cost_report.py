from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import cost_report  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    """Хелпер: записать JSON в файл."""
    path.write_text(json.dumps(payload), encoding="utf-8")


class SummarizeTest(unittest.TestCase):
    """summarize(): суммирование по usage-файлам, алиасы, битые файлы, meta."""

    def test_two_usage_files_aliases_and_broken_json(self) -> None:
        """Сумма по двум здоровым файлам; битый json не роняет и даёт нули."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "usage-alpha.json", {
                "route": "alpha",
                "model": "moonshotai/kimi-k3.1-pro",
                "api_calls": 3,
                "input_tokens": 100,
                "output_tokens": 50,
                "estimated_cost": 0.01,
            })
            write_json(artifact / "usage-beta.json", {
                "api_calls": "2",
                "prompt_tokens": 200,
                "completion_tokens": 80,
                "estimated_cost_usd": 0.02,
            })
            (artifact / "usage-gamma.json").write_text("{ битый json", encoding="utf-8")
            (artifact / "notes.txt").write_text("не usage", encoding="utf-8")

            summary = cost_report.summarize(artifact)

            self.assertEqual(
                [row["file"] for row in summary["rows"]],
                ["usage-alpha.json", "usage-beta.json", "usage-gamma.json"],
            )
            alpha, beta, gamma = summary["rows"]
            self.assertEqual(alpha["route"], "alpha")
            self.assertEqual(alpha["model"], "moonshotai/kimi-k3.1-pro")
            # маршрут из имени файла, когда его нет в данных
            self.assertEqual(beta["route"], "beta")
            # алиасы prompt_tokens / completion_tokens
            self.assertEqual(beta["input_tokens"], 200)
            self.assertEqual(beta["output_tokens"], 80)
            # алиас estimated_cost_usd и строковый api_calls
            self.assertEqual(beta["api_calls"], 2)
            self.assertEqual(beta["estimated_cost_usd"], 0.02)
            # битый файл — строка с нулями, но стоимость неизвестна (None)
            self.assertEqual(gamma["api_calls"], 0)
            self.assertEqual(gamma["input_tokens"], 0)
            self.assertIsNone(gamma["estimated_cost_usd"])
            self.assertFalse(gamma["cost_reported"])

            totals = summary["totals"]
            self.assertEqual(totals["api_calls"], 5)
            self.assertEqual(totals["input_tokens"], 300)
            self.assertEqual(totals["output_tokens"], 130)
            self.assertAlmostEqual(totals["estimated_cost_usd"], 0.03, places=9)
            self.assertEqual(totals["cost_unknown_count"], 1)
            self.assertTrue(totals["cost_missing"])
            # meta.json в этом каталоге нет
            self.assertEqual(summary["meta"], {})

    def test_usage_json_copy_not_counted_twice(self) -> None:
        """usage.json — байтовая копия последнего usage-<route>.json: суммы не удваиваются."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            payload = {
                "route": "kimi",
                "api_calls": 4,
                "input_tokens": 10,
                "output_tokens": 5,
                "estimated_cost": 0.02,
            }
            write_json(artifact / "usage-kimi.json", payload)
            write_json(artifact / "usage.json", payload)  # копия, которую делает run_chain

            summary = cost_report.summarize(artifact)
            self.assertEqual([row["file"] for row in summary["rows"]], ["usage-kimi.json"])
            self.assertEqual(summary["totals"]["api_calls"], 4)

    def test_usage_json_unique_content_is_kept(self) -> None:
        """Уникальный usage.json (старый harness без usage-<route>.json) не теряется."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "usage.json", {
                "route": "main",
                "api_calls": 1,
                "prompt_tokens": 7,
                "completion_tokens": 3,
                "estimated_cost_usd": 0.001,
            })

            summary = cost_report.summarize(artifact)
            self.assertEqual([row["file"] for row in summary["rows"]], ["usage.json"])
            self.assertEqual(summary["totals"]["api_calls"], 1)

    def test_meta_from_meta_json(self) -> None:
        """status/route/model/attempts_count подтягиваются из meta.json."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "meta.json", {
                "status": "success",
                "route": "alpha",
                "model": "z-ai/glm-5.3-flash",
                "attempts": [{"route": "alpha"}, {"route": "beta"}, {"route": "alpha"}],
                "issue": 10,
            })

            meta = cost_report.summarize(artifact)["meta"]
            self.assertEqual(meta, {
                "status": "success",
                "route": "alpha",
                "model": "z-ai/glm-5.3-flash",
                "attempts_count": 3,
            })

    def test_meta_broken_or_without_attempts(self) -> None:
        """Битый meta.json → {}; attempts не-список → attempts_count = 0."""
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "broken"
            broken.mkdir()
            (broken / "meta.json").write_text("{ не json", encoding="utf-8")
            self.assertEqual(cost_report.summarize(broken)["meta"], {})

            weird = Path(tmp) / "weird"
            weird.mkdir()
            write_json(weird / "meta.json", {"status": "failed", "attempts": "oops"})
            self.assertEqual(cost_report.summarize(weird)["meta"], {
                "status": "failed",
                "route": "",
                "model": "",
                "attempts_count": 0,
            })

    def test_empty_directory_zeros_and_valid_markdown(self) -> None:
        """Пустой каталог → totals нули и валидный markdown; то же для отсутствующего."""
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty"
            empty.mkdir()
            summary = cost_report.summarize(empty)
            self.assertEqual(summary["rows"], [])
            self.assertEqual(summary["totals"], {
                "api_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_cost_usd": 0.0,
                "tokens_missing": False,
                "cost_missing": False,
                "cost_unknown_count": 0,
            })
            self.assertEqual(summary["meta"], {})

            md = cost_report.render_markdown(summary)
            self.assertTrue(md.startswith("## Стоимость прогона\n"))
            self.assertIn("| **Итого** | **0** | **0** | **0** | **0** |", md)
            for line in md.splitlines():
                self.assertTrue(line == "" or line.startswith("## ") or line.startswith("|"))

            # несуществующий каталог ведёт себя так же
            missing = cost_report.summarize(Path(tmp) / "missing")
            self.assertEqual(missing["rows"], [])
            self.assertEqual(missing["totals"]["api_calls"], 0)

    def test_load_usage_garbage_and_coercion(self) -> None:
        """Мусор/отсутствующий файл → {}; числа приводятся с дефолтом 0."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(cost_report.load_usage(base / "missing.json"), {})

            for name, content in (
                ("usage-x.json", "вообще не json"),
                ("usage-null.json", "null"),
                ("usage-list.json", "[1, 2]"),
            ):
                (base / name).write_text(content, encoding="utf-8")
                self.assertEqual(cost_report.load_usage(base / name), {})

            weird = base / "usage-coerce.json"
            write_json(weird, {
                "route": "explicit",
                "api_calls": None,
                "input_tokens": "12",
                "output_tokens": [],
                "estimated_cost": "0.5",
                "failure": 42,
            })
            row = cost_report.load_usage(weird)
            # поле в данных важнее имени файла
            self.assertEqual(row["route"], "explicit")
            self.assertEqual(row["api_calls"], 0)
            self.assertEqual(row["input_tokens"], 12)
            self.assertEqual(row["output_tokens"], 0)
            self.assertEqual(row["estimated_cost_usd"], 0.5)
            self.assertEqual(row["failure"], "42")

    def test_load_usage_hostile_numbers_do_not_crash(self) -> None:
        """inf/NaN/гигантские JSON-числа → unknown, не OverflowError."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage-hostile.json"
            path.write_text(
                '{"api_calls": 1e400, "input_tokens": Infinity, '
                '"output_tokens": NaN, "estimated_cost": 1' + "0" * 400 + "}",
                encoding="utf-8",
            )
            row = cost_report.load_usage(path)
        self.assertEqual(row["api_calls"], 0)
        self.assertEqual(row["input_tokens"], 0)
        self.assertEqual(row["output_tokens"], 0)
        self.assertFalse(row["tokens_known"])
        self.assertIsNone(row["estimated_cost_usd"])
        self.assertFalse(row["cost_reported"])

    def test_deep_json_in_usage_and_meta_is_skipped(self) -> None:
        """Патологическая вложенность → пропуск, не RecursionError."""
        deep = "[" * 200_000 + "]" * 200_000
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "usage-deep.json").write_text(deep, encoding="utf-8")
            (directory / "meta.json").write_text(deep, encoding="utf-8")
            summary = cost_report.summarize(directory)
        # Битый usage даёт пустую строку с нулями (документированное поведение),
        # а не исключение; meta.json тоже молча пропускается.
        self.assertEqual(len(summary["rows"]), 1)
        self.assertEqual(summary["rows"][0]["route"], "deep")
        self.assertEqual(summary["rows"][0]["api_calls"], 0)
        self.assertEqual(summary["meta"], {})

    def test_negative_counts_are_not_summed(self) -> None:
        """Отрицательные calls/tokens невозможны: 0/unknown, не минус."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage-negative.json"
            write_json(path, {"api_calls": -5, "input_tokens": -7,
                              "output_tokens": -9})
            row = cost_report.load_usage(path)
        self.assertEqual(row["api_calls"], 0)
        self.assertEqual(row["input_tokens"], 0)
        self.assertEqual(row["output_tokens"], 0)
        self.assertFalse(row["tokens_known"])

    def test_oversized_usage_and_meta_go_existing_error_path(self) -> None:
        """usage*.json/meta.json больше MAX_JSON_BYTES → {} / нулевая строка."""
        limit = cost_report.MAX_JSON_BYTES
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            payload = json.dumps({"route": "big", "api_calls": 5})
            # Ровно на лимите — валидный файл читается как обычно.
            at_limit = payload + " " * (limit - len(payload))
            self.assertEqual(len(at_limit.encode("utf-8")), limit)
            (directory / "usage-atlimit.json").write_text(at_limit, encoding="utf-8")
            (directory / "meta.json").write_text(at_limit, encoding="utf-8")
            summary = cost_report.summarize(directory)
            self.assertEqual(summary["rows"][0]["api_calls"], 5)
            self.assertEqual(summary["meta"]["status"], "")
            self.assertEqual(summary["meta"]["attempts_count"], 0)

            # На байт больше — прежний путь: usage → нулевая строка, meta → {}.
            (directory / "usage-big.json").write_text(at_limit + " ", encoding="utf-8")
            (directory / "meta.json").write_text(at_limit + " ", encoding="utf-8")
            summary = cost_report.summarize(directory)
            rows = {row["file"]: row for row in summary["rows"]}
            self.assertEqual(rows["usage-big.json"]["api_calls"], 0)
            self.assertFalse(rows["usage-big.json"]["cost_reported"])
            self.assertEqual(rows["usage-atlimit.json"]["api_calls"], 5)
            self.assertEqual(summary["meta"], {})

    def test_copy_comparison_bounds_both_sides(self) -> None:
        """usage.json-копия сравнивается bounded-чтениями обеих сторон.

        Огромный usage.json → копия отбрасывается прежним OSError-путём;
        огромный usage-*.json не считается копией; at-limit копия совпадает.
        """
        limit = cost_report.MAX_JSON_BYTES
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            payload = json.dumps({"route": "k", "api_calls": 4})
            at_limit = payload + " " * (limit - len(payload))
            (directory / "usage-k.json").write_text(at_limit, encoding="utf-8")
            (directory / "usage.json").write_text(at_limit, encoding="utf-8")
            paths = [directory / "usage-k.json", directory / "usage.json"]
            self.assertEqual(
                [p.name for p in cost_report._drop_copy(paths)], ["usage-k.json"]
            )
            # usage.json на байт больше лимита: чтение копии → OSError(EFBIG),
            # прежний путь — копия отбрасывается, именованный файл остаётся.
            (directory / "usage.json").write_text(at_limit + " ", encoding="utf-8")
            self.assertEqual(
                [p.name for p in cost_report._drop_copy(paths)], ["usage-k.json"]
            )
            # usage-*.json на байт больше лимита: сравнение не читает его
            # (OSError → continue), copy остаётся отдельной строкой.
            (directory / "usage.json").write_text(at_limit, encoding="utf-8")
            (directory / "usage-k.json").write_text(at_limit + " ", encoding="utf-8")
            self.assertEqual(
                sorted(p.name for p in cost_report._drop_copy(paths)),
                ["usage-k.json", "usage.json"],
            )

    def test_symlinked_usage_and_meta_not_followed(self) -> None:
        """Симлинк usage-*.json/meta.json наружу → прежний путь ({} / нули)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "artifact"
            directory.mkdir()
            victim = root / "host.json"
            victim.write_text(
                json.dumps({"route": "victim", "api_calls": 99}), encoding="utf-8"
            )
            (directory / "usage-link.json").symlink_to(victim)
            (directory / "meta.json").symlink_to(victim)
            summary = cost_report.summarize(directory)
            row = summary["rows"][0]
            self.assertEqual(row["route"], "link")
            self.assertEqual(row["api_calls"], 0)
            self.assertNotIn("victim", json.dumps(summary))
            self.assertEqual(summary["meta"], {})


class RenderTest(unittest.TestCase):
    """render_markdown(): totals, отсутствие секретов, ссылка на прогон."""

    def test_totals_and_no_secrets(self) -> None:
        """В markdown есть totals и нет слова «secret»/ключей/текста failure."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "usage-alpha.json", {
                "route": "alpha",
                "model": "moonshotai/kimi-k3.1-pro",
                "api_calls": 3,
                "input_tokens": 100,
                "output_tokens": 50,
                "estimated_cost": 0.01,
                "failure": "HTTP 401, key=secret-key-12345, password=hunter2",
            })
            write_json(artifact / "usage-beta.json", {
                "api_calls": 2,
                "prompt_tokens": 200,
                "completion_tokens": 80,
                "estimated_cost_usd": 0.02,
            })

            md = cost_report.render_markdown(cost_report.summarize(artifact))

            self.assertIn("## Стоимость прогона", md)
            self.assertIn("| маршрут | calls | in tokens | out tokens | cost $ |", md)
            self.assertIn("| alpha | 3 | 100 | 50 | 0.01 |", md)
            self.assertIn("| beta | 2 | 200 | 80 | 0.02 |", md)
            self.assertIn("| **Итого** | **5** | **300** | **130** | **0.03** |", md)
            lower = md.lower()
            self.assertNotIn("secret", lower)
            self.assertNotIn("hunter2", lower)
            self.assertNotIn("key=", lower)
            self.assertNotIn("http 401", lower)
            # текст failure вообще не публикуется
            self.assertNotIn("failure", lower)

    def test_unknown_cost_status_is_not_reported_as_zero(self) -> None:
        """Живой факт: у провайдера нет прайса -> cost_status=unknown.

        Правдоподобный ноль стоимости хуже честного «неизвестно»: иначе
        отчёт выглядит как «прогон стоил 0 $».
        """
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "usage-alpha.json", {
                "route": "alpha",
                "model": "moonshotai/kimi-k3.1-pro",
                "api_calls": 21,
                "input_tokens": 488430,
                "output_tokens": 8706,
                "estimated_cost_usd": 0.0,
                "cost_status": "unknown",
            })

            md = cost_report.render_markdown(cost_report.summarize(artifact))

            self.assertIn("| alpha | 21 | 488430 | 8706 | неизвестно |", md)
            self.assertIn("**неизвестно**", md)
            self.assertNotIn("| 0 |", md)

    def test_known_cost_is_rendered_normally(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "usage-alpha.json", {
                "route": "alpha",
                "api_calls": 3,
                "input_tokens": 100,
                "output_tokens": 50,
                "estimated_cost_usd": 0.25,
                "cost_status": "known",
            })
            md = cost_report.render_markdown(cost_report.summarize(artifact))
            self.assertIn("| alpha | 3 | 100 | 50 | 0.25 |", md)
            self.assertNotIn("неизвестно", md)

    def test_route_and_model_are_redacted_in_markdown(self) -> None:
        """route/model из usage-*.json — недоверенный артефакт: секреты -> ***."""
        token = "ghp_" + "A1b2C3d4E5f6G7h8I9j0" + "KLMNOP"
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "usage-evil.json", {
                "route": f"route-{token}",
                "model": f"model-{token}",
                "api_calls": 1,
                "input_tokens": 10,
                "output_tokens": 5,
                "estimated_cost_usd": 0.01,
            })
            summary = cost_report.summarize(artifact)
            self.assertNotIn(token, summary["rows"][0]["route"])
            self.assertNotIn(token, summary["rows"][0]["model"])
            self.assertIn("***", summary["rows"][0]["route"])
            md = cost_report.render_markdown(summary)
            self.assertNotIn(token, md)
            self.assertIn("***", md)

    def test_meta_route_and_model_are_redacted(self) -> None:
        token = "ghp_" + "Z9y8X7w6V5u4T3s2R1q0" + "ONMLKJ"
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "meta.json", {
                "status": "success", "route": f"r-{token}", "model": f"m-{token}",
            })
            meta = cost_report.summarize(artifact)["meta"]
            self.assertNotIn(token, meta["route"])
            self.assertNotIn(token, meta["model"])

    def test_work_run_url(self) -> None:
        """При work_run_url появляется ссылка «Прогон: {url}», без него — нет."""
        summary = {
            "rows": [],
            "totals": {"api_calls": 0, "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0},
            "meta": {},
        }
        url = "https://github.com/o/harness-work/actions/runs/42"
        md = cost_report.render_markdown(summary, work_run_url=url)
        self.assertIn(f"Прогон: {url}", md)
        self.assertNotIn("Прогон:", cost_report.render_markdown(summary))


class CliTest(unittest.TestCase):
    """CLI: markdown в stdout и в файл по --out."""

    def test_stdout_and_out_file(self) -> None:
        """Скрипт печатает markdown в stdout, пишет файл и поддерживает --work-run-url."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            write_json(artifact / "usage-alpha.json", {
                "route": "alpha",
                "api_calls": 3,
                "input_tokens": 100,
                "output_tokens": 50,
                "estimated_cost": 0.01,
            })
            out_file = Path(tmp) / "report" / "cost.md"  # родителя нет — CLI создаст
            proc = subprocess.run(
                [
                    sys.executable, str(SCRIPTS / "cost_report.py"),
                    "--artifact-dir", str(artifact),
                    "--work-run-url", "https://example.test/runs/1",
                    "--out", str(out_file),
                ],
                capture_output=True,
                text=True,
                check=True,
            )

            self.assertIn("## Стоимость прогона", proc.stdout)
            self.assertIn("| alpha | 3 | 100 | 50 | 0.01 |", proc.stdout)
            self.assertIn("| **Итого** | **3** | **100** | **50** | **0.01** |", proc.stdout)
            self.assertIn("Прогон: https://example.test/runs/1", proc.stdout)
            # файл — тот же markdown, что и в stdout
            self.assertEqual(out_file.read_text(encoding="utf-8"), proc.stdout)

    def test_lone_surrogate_is_printed_and_written_safely(self) -> None:
        """Lone surrogate (U+D800) в данных: stdout и --out файл получают escape, не падение."""
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "artifact"
            artifact.mkdir()
            out_file = Path(tmp) / "cost.md"
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cost_report.main([
                    "--artifact-dir", str(artifact),
                    "--work-run-url", "https://example.test/" + chr(0xD800),
                    "--out", str(out_file),
                ])
            self.assertEqual(rc, 0)
            self.assertIn("\\ud800", out.getvalue())
            self.assertIn("\\ud800", out_file.read_text(encoding="utf-8"))


    def test_missing_usage_is_not_rendered_as_zero(self) -> None:
        """Провайдер не вернул usage → «н/д» и сноска, а не 0 (живой случай #25).

        В прогоне fain#25 Kimi сделал 9 calls, GLM — 1, но оба usage-файла
        пришли с null-токенами (transcript failed / обрыв). Отчёт печатал 0,
        и выглядело, будто токены посчитались только у Nemotron.
        """
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_json(d / "usage-kimi.json", {"api_calls": 9, "model": "kimi"})
            write_json(d / "usage-nemotron.json", {
                "api_calls": 29, "input_tokens": 100, "output_tokens": 5,
                "estimated_cost_usd": 0.0, "cost_status": "unknown",
            })
            md = cost_report.render_markdown(cost_report.summarize(d))
            self.assertIn("| kimi | 9 | н/д | н/д |", md)
            self.assertIn("| nemotron | 29 | 100 | 5 |", md)
            self.assertIn("| **Итого** | **38** | **100*** | **5*** |", md)
            self.assertIn("не вернула usage", md)
            # стоимость без поля — «н/д», а не 0
            self.assertIn("| kimi | 9 | н/д | н/д | н/д |", md)

    def test_complete_usage_has_no_missing_footnote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_json(d / "usage-a.json", {
                "api_calls": 2, "input_tokens": 10, "output_tokens": 3,
                "estimated_cost_usd": 0.5,
            })
            md = cost_report.render_markdown(cost_report.summarize(d))
            self.assertNotIn("н/д", md)
            self.assertNotIn("не вернула usage", md)
            self.assertIn("| **Итого** | **2** | **10** | **3** |", md)


class UnknownCostRegressionTest(unittest.TestCase):
    """Регрессии T97: разделение explicit 0.0 и unknown/невалидной стоимости."""

    def test_safe_optional_float_rejects_invalid_values(self) -> None:
        """None/мусор/bool/отрицательное/NaN/inf -> None; explicit 0/валидные -> float."""
        for bad in (None, "", "  ", "abc", [], {}, True, False, -0.01, -5, float("nan"), float("inf"), float("-inf")):
            self.assertIsNone(cost_report._safe_optional_float(bad), f"expected None for {bad!r}")
        for zero in (0, 0.0, "0", "0.0", " 0 "):
            self.assertEqual(cost_report._safe_optional_float(zero), 0.0)
        self.assertEqual(cost_report._safe_optional_float("0.125"), 0.125)

    def test_explicit_zero_vs_missing_and_garbage_cost(self) -> None:
        """explicit 0.0 остаётся 0.0 (reported=True); None/мусор/unknown -> None (reported=False)."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_json(d / "usage-zero.json", {
                "route": "zero", "api_calls": 1, "input_tokens": 10, "output_tokens": 5,
                "estimated_cost_usd": 0.0,
            })
            write_json(d / "usage-missing.json", {
                "route": "missing", "api_calls": 2, "input_tokens": 20, "output_tokens": 10,
            })
            write_json(d / "usage-garbage.json", {
                "route": "garbage", "api_calls": 3, "input_tokens": 30, "output_tokens": 15,
                "estimated_cost_usd": "n/a",
            })
            write_json(d / "usage-negative.json", {
                "route": "negative", "api_calls": 4, "input_tokens": 40, "output_tokens": 20,
                "estimated_cost_usd": -1.5,
            })
            write_json(d / "usage-bool.json", {
                "route": "bool", "api_calls": 5, "input_tokens": 50, "output_tokens": 25,
                "estimated_cost_usd": True,
            })

            zero_row = cost_report.load_usage(d / "usage-zero.json")
            self.assertEqual(zero_row["estimated_cost_usd"], 0.0)
            self.assertTrue(zero_row["cost_reported"])

            for name in ("usage-missing.json", "usage-garbage.json", "usage-negative.json", "usage-bool.json"):
                row = cost_report.load_usage(d / name)
                self.assertIsNone(row["estimated_cost_usd"], f"expected None cost for {name}")
                self.assertFalse(row["cost_reported"], f"expected cost_reported=False for {name}")

    def test_mixed_known_and_unknown_routes_summarize_and_render(self) -> None:
        """Смешанный набор (known + unknown): сумма только по известным, счётчик пропусков, итог неизвестен."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_json(d / "usage-known1.json", {
                "route": "known1", "api_calls": 2, "input_tokens": 100, "output_tokens": 20,
                "estimated_cost_usd": 0.04,
            })
            write_json(d / "usage-known2.json", {
                "route": "known2", "api_calls": 1, "input_tokens": 50, "output_tokens": 10,
                "estimated_cost_usd": 0.0,
            })
            write_json(d / "usage-missing.json", {
                "route": "missing", "api_calls": 3, "input_tokens": 60, "output_tokens": 30,
            })
            write_json(d / "usage-unknown.json", {
                "route": "unknown", "api_calls": 4, "input_tokens": 80, "output_tokens": 40,
                "estimated_cost_usd": 0.0, "cost_status": "unknown",
            })

            summary = cost_report.summarize(d)
            totals = summary["totals"]
            self.assertAlmostEqual(totals["estimated_cost_usd"], 0.04, places=9)
            self.assertEqual(totals["cost_unknown_count"], 2)
            self.assertTrue(totals["cost_missing"])

            md = cost_report.render_markdown(summary)
            self.assertIn("| known1 | 2 | 100 | 20 | 0.04 |", md)
            self.assertIn("| known2 | 1 | 50 | 10 | 0 |", md)
            self.assertIn("| missing | 3 | 60 | 30 | н/д |", md)
            self.assertIn("| unknown | 4 | 80 | 40 | неизвестно |", md)
            self.assertIn("| **Итого** | **10** | **290** | **100** | **неизвестно** |", md)

    def test_all_unknown_routes_totals_none_and_explicit_zero_renders_zero(self) -> None:
        """Все маршруты без стоимости -> totals['estimated_cost_usd'] is None; explicit 0 -> '0'."""
        with tempfile.TemporaryDirectory() as tmp:
            all_unknown = Path(tmp) / "unknown"
            all_unknown.mkdir()
            write_json(all_unknown / "usage-a.json", {"route": "a", "api_calls": 2, "input_tokens": 10, "output_tokens": 5})
            summary_u = cost_report.summarize(all_unknown)
            self.assertIsNone(summary_u["totals"]["estimated_cost_usd"])
            self.assertEqual(summary_u["totals"]["cost_unknown_count"], 1)
            self.assertTrue(summary_u["totals"]["cost_missing"])
            md_u = cost_report.render_markdown(summary_u)
            self.assertIn("| a | 2 | 10 | 5 | н/д |", md_u)
            self.assertIn("| **Итого** | **2** | **10** | **5** | **неизвестно** |", md_u)

            explicit_zero = Path(tmp) / "zero"
            explicit_zero.mkdir()
            write_json(explicit_zero / "usage-z.json", {
                "route": "z", "api_calls": 2, "input_tokens": 10, "output_tokens": 5,
                "estimated_cost_usd": 0.0,
            })
            summary_z = cost_report.summarize(explicit_zero)
            self.assertEqual(summary_z["totals"]["estimated_cost_usd"], 0.0)
            self.assertEqual(summary_z["totals"]["cost_unknown_count"], 0)
            self.assertFalse(summary_z["totals"]["cost_missing"])
            md_z = cost_report.render_markdown(summary_z)
            self.assertIn("| z | 2 | 10 | 5 | 0 |", md_z)
            self.assertIn("| **Итого** | **2** | **10** | **5** | **0** |", md_z)

    def test_notify_attach_cost_report_consumer_contract(self) -> None:
        """Consumer-контракт scripts/notify.py: attach_cost_report работает на mixed known+unknown."""
        import notify  # noqa: E402

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_json(d / "usage-a.json", {
                "route": "a", "api_calls": 1, "input_tokens": 10, "output_tokens": 5,
                "estimated_cost_usd": 0.02,
            })
            write_json(d / "usage-b.json", {
                "route": "b", "api_calls": 2, "input_tokens": 20, "output_tokens": 10,
                "estimated_cost_usd": "bad",
            })
            out = notify.attach_cost_report("body", d)
            self.assertIn("## Стоимость прогона", out)
            self.assertIn("| a | 1 | 10 | 5 | 0.02 |", out)
            self.assertIn("| b | 2 | 20 | 10 | н/д |", out)
            self.assertIn("| **Итого** | **3** | **30** | **15** | **неизвестно** |", out)


if __name__ == "__main__":
    unittest.main()
