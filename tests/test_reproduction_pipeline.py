"""Regression checks for fresh-input routing, without downloads, training or model inference."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Replace the Python command used by the shell pipeline. This executes only its
# path-validation snippets; research commands are recorded and produce fixtures.
FAKE_PYTHON = r'''
import json, os
from pathlib import Path
import subprocess, sys
args = sys.argv[1:]
if args[0] == "-c":
    sys.exit(subprocess.call([sys.executable, *args]))
with open(os.environ["REPRO_TEST_LOG"], "a") as f:
    f.write(json.dumps(args) + "\n")
input_flags = ("--predictions", "--retention-summary", "--lesion-predictions",
               "--control-predictions", "--training-budget-results", "--mixed-budget-results")
for flag in input_flags:
    if flag in args:
        assert Path(args[args.index(flag) + 1]).is_file(), (flag, args)
if "--runs-dir" in args:
    runs = Path(args[args.index("--runs-dir") + 1])
    for condition in ("field_only", "mixed"):
        for seed in (42, 43, 44):
            assert (runs / f"{condition}_s{seed}" / "selected_results.csv").is_file()
if "--output" in args:
    out = Path(args[args.index("--output") + 1])
    out.mkdir(parents=True)
    for name in ("predictions.csv", "selected_results.csv", "lab_retention_summary.csv",
                 "occlusion_predictions.csv", "control_predictions.csv"):
        (out / name).write_text("fixture\n1\n")
'''


class PipelineTests(unittest.TestCase):
    def run_pipeline(self, extra):
        with tempfile.TemporaryDirectory(prefix="research reproduction ") as tmp:
            folder = Path(tmp).resolve()
            shim = folder / "python"
            driver = folder / "fake_python.py"
            driver.write_text(FAKE_PYTHON)
            shim.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(driver))} \"$@\"\n")
            shim.chmod(0o755)
            log, out = folder / "calls.jsonl", folder / "new outputs"
            env = dict(os.environ, PATH=str(folder) + os.pathsep + os.environ["PATH"], REPRO_TEST_LOG=str(log))
            result = subprocess.run(["bash", str(ROOT / "scripts/reproduce_results.sh"),
                                     "--output-root", str(out), *extra], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            return calls, out, result.stdout

    def assert_fresh_inputs(self, calls, out):
        expected = {
            "analyze_external_v3_errors.py": {"--predictions": "external_v3_plantseg/predictions.csv"},
            "analyze_external_v3_secondary.py": {"--predictions": "external_v3_plantseg/predictions.csv"},
            "analyze_external_v3_label_merge.py": {"--predictions": "external_v3_plantseg/predictions.csv"},
            "evaluate_weight_interpolation.py": {"--retention-summary": "notebook15_lab_retention/lab_retention_summary.csv"},
            "analyze_occlusion_subset.py": {"--lesion-predictions": "lesion_reliance/occlusion_predictions.csv",
                                            "--control-predictions": "occlusion_control/control_predictions.csv"},
            "analyze_adabn.py": {"--predictions": "adabn/predictions.csv"},
        }
        for name, inputs in expected.items():
            call = next(c for c in calls if c[0] == f"scripts/{name}")
            for flag, path in inputs.items():
                self.assertEqual(Path(call[call.index(flag) + 1]), out / path)

    def test_default_routes_fresh_inference_and_declares_saved_training_inputs(self):
        calls, out, stdout = self.run_pipeline([])
        self.assert_fresh_inputs(calls, out)
        self.assertFalse(any(Path(c[0]).name.startswith("explore_") for c in calls))
        summary = next(c for c in calls if c[0] == "scripts/analyze_mixed_budget.py")
        self.assertEqual(summary[summary.index("--runs-dir") + 1], "data/results/controlled_finetuning_24epochs")
        self.assertIn("analyzing committed training exports", stdout)

    def test_all_summarizes_new_training_runs_after_their_producers(self):
        calls, out, _ = self.run_pipeline(["--all"])
        self.assert_fresh_inputs(calls, out)
        summary_index = next(i for i, c in enumerate(calls) if c[0] == "scripts/analyze_mixed_budget.py")
        summary = calls[summary_index]
        for flag, relative in {"--runs-dir": "controlled_finetuning_24epochs",
                               "--training-budget-results": "training_budget/selected_results.csv",
                               "--mixed-budget-results": "mixed_budget/selected_results.csv"}.items():
            self.assertEqual(Path(summary[summary.index(flag) + 1]), out / relative)
        training = [c for c in calls[:summary_index] if c[0] == "scripts/explore_mixed_budget.py"]
        self.assertEqual(len(training), 7)  # one reference + all six paired runs
        self.assertTrue(any(c[0] == "scripts/explore_training_budget.py" for c in calls[:summary_index]))

    def test_protected_output_root_is_rejected_before_research_commands(self):
        result = subprocess.run(["bash", str(ROOT / "scripts/reproduce_results.sh"),
                                 "--output-root", str(ROOT / "data/results")],
                                env=dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]),
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Output root must be separate", result.stderr)


class AnalysisInputTests(unittest.TestCase):
    def test_analysis_commands_use_supplied_predictions_instead_of_committed_values(self):
        cases = [
            ("analyze_external_v3_errors", [("--predictions", "external_v3_plantseg/predictions.csv")], "calibration.csv", "accuracy"),
            ("analyze_external_v3_secondary", [("--predictions", "external_v3_plantseg/predictions.csv")], "per_model_intervals.csv", "value"),
            ("analyze_external_v3_label_merge", [("--predictions", "external_v3_plantseg/predictions.csv")], "merged_accuracy.csv", "accuracy_original"),
            ("analyze_occlusion_subset", [("--lesion-predictions", "lesion_reliance/occlusion_predictions.csv"),
                                           ("--control-predictions", "occlusion_control/control_predictions.csv")], "same_subset_summary.csv", "original_378"),
            ("analyze_adabn", [("--predictions", "adabn/predictions.csv")], "adabn_paired.csv", "accuracy_adabn"),
        ]
        read_csv = pd.read_csv
        for name, inputs, output_name, metric in cases:
            with self.subTest(script=name), tempfile.TemporaryDirectory() as tmp:
                folder, module = Path(tmp), load_script(name)
                module.REPS = 2  # test input routing, not statistical precision
                args = [name, "--output", str(folder / "analysis")]
                for index, (flag, source) in enumerate(inputs):
                    f = read_csv(ROOT / "data/results" / source)
                    f["predicted_label_id"] = f.label_id  # sentinel: every prediction is now correct
                    target = folder / f"fresh_predictions_{index}.csv"
                    f.to_csv(target, index=False)
                    args += [flag, str(target)]

                def reject_old_predictions(path, *a, **kw):
                    if Path(path).is_relative_to(ROOT / "data/results"):
                        raise AssertionError(f"Analysis read committed values instead of supplied predictions: {path}")
                    return read_csv(path, *a, **kw)

                with patch.object(sys, "argv", args), patch.object(module.pd, "read_csv", side_effect=reject_old_predictions), redirect_stdout(io.StringIO()):
                    module.main()
                values = read_csv(folder / "analysis" / output_name)
                self.assertTrue(values[metric].eq(1).all(), values.to_string())

    def test_budget_summary_uses_supplied_training_runs_and_reference_tables(self):
        module = load_script("analyze_mixed_budget")
        read_csv = pd.read_csv
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copytree(ROOT / "data/results/controlled_finetuning_24epochs", folder / "runs")
            args = ["analyze_mixed_budget", "--output", str(folder / "summary"),
                    "--runs-dir", str(folder / "runs"), "--reps", "2"]
            for flag, source in [("--training-budget-results", "training_budget"), ("--mixed-budget-results", "mixed_budget")]:
                f = read_csv(ROOT / "data/results" / source / "selected_results.csv")
                f["correct"] = 123  # marker proves the selected reference was used
                target = folder / f"{source}.csv"
                f.to_csv(target, index=False)
                args += [flag, str(target)]

            def reject_old_results(path, *a, **kw):
                if Path(path).is_relative_to(ROOT / "data/results"):
                    raise AssertionError(f"Summary read a stale training input: {path}")
                return read_csv(path, *a, **kw)

            with patch.object(sys, "argv", args), patch.object(module.pd, "read_csv", side_effect=reject_old_results), redirect_stdout(io.StringIO()):
                module.main()
            checks = read_csv(folder / "summary/consistency_checks.csv")
            self.assertTrue(checks.correct_ref.eq(123).all())


if __name__ == "__main__":
    unittest.main()
