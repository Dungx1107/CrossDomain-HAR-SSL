"""Regression tests for mixed result layouts and matched all-shot comparisons."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from utils.analysis.analyze_function import plot_average_by_shot, plot_by_targets, plot_domain_heatmap
from utils.analysis.confusion_metrics import compare_class_metrics, load_all_data
from utils.analysis.result_tables import comparison_tables, select_results

ROOT = Path(__file__).resolve().parents[1]
AGGREGATE = ROOT / "scripts/04_results/aggregate_k_shot.py"


class ResultTableTests(unittest.TestCase):
    def test_mixed_layouts_keep_zero_and_distinguish_variants(self):
        aggregate = runpy.run_path(str(AGGREGATE))["parse_k_shot_results"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for variant, value in [("base", 0), ("fft", 0.6)]:
                run = root / f"uci_har_to_motion_sense/tstcc/{variant}/standard/bench"
                shot = run / "k020/partial_ft_2"
                shot.mkdir(parents=True)
                (run / "manifest.json").write_text(json.dumps({
                    "source_domain": "uci_har", "target_domain": "motion_sense",
                    "method": "tstcc", "variant": variant, "backbone": "standard",
                    "eval_run": "bench", "k_shots": [20], "seeds": [42],
                }))
                (shot / "summary.json").write_text(json.dumps({
                    "protocol": "partial_2blocks", "k_value": 20, "num_seeds_tested": 1,
                    "seed_quick_lookup": {"42": {}}, "overall_metrics": {"macro_f1_mean": value},
                }))
            legacy = root / "tstcc/standard/uci_har_to_motion_sense/120_shot/full_finetuning"
            legacy.mkdir(parents=True)
            (legacy / "summary_old.json").write_text(json.dumps({
                "overall_metrics": {"macro_f1_mean": 0.75, "accuracy_mean": 0.8},
            }))
            results = aggregate(root)
            self.assertEqual(set(results["Shots"]), {"20_shot", "120_shot"})
            self.assertEqual(set(results["F1_Mean"]), {0, 0.6, 75})
            self.assertTrue(results["F1_Std"].isna().all())
            with self.assertRaisesRegex(ValueError, "nhiều cấu hình"):
                select_results(results, ["tstcc/standard"], "partial_2blocks", eval_run="bench")

    def test_all_shot_means_exclude_unmatched_cases_and_split_mismatches(self):
        rows = []
        for method, offset in [("tstcc", 0), ("swav", 4)]:
            for source, target, shot, score, split in [
                ("uci_har", "motion_sense", 10, 0, "same"),
                ("uci_har", "motion_sense", 20, 50, "same"),
                ("motion_sense", "uci_har", 10, 80, "same"),
                ("uci_har", "hhar_watch", 10, 10, "same"),
                ("uci_har", "hhar_watch", 20, 80, method),
            ]:
                if method == "swav" and source == "motion_sense":
                    continue
                rows.append(dict(Method=method, Backbone="standard", Source=source, Target=target,
                                 Shots=f"{shot}_shot", Protocol="full_finetuning", F1_Mean=score + offset,
                                 Target_Test_SHA256=split))
        data, configs = select_results(pd.DataFrame(rows), ["tstcc/standard", "swav/standard"],
                                       "full_finetuning")
        cases, summary, curves = comparison_tables(data, configs)
        self.assertEqual((int(cases["Matched"].sum()), len(cases)), (3, 5))
        pocket = summary[(summary["Level"] == "all_shots") & (summary["Domain_Group"] == "pocket_to_pocket")]
        self.assertEqual(pocket["F1_Mean"].tolist(), [25, 29])
        self.assertEqual(pocket["Shots_Used"].tolist(), [2, 2])
        wrist = curves[curves["Domain_Group"] == "to_hhar_watch"]
        self.assertTrue(wrist.loc[wrist["Shots_Int"] == 20, "F1_Mean"].isna().all())
        self.assertEqual(set(curves[curves["Domain_Group"] == "pocket_to_pocket"]["Pairs_Used"]), {1})
        for plot in (plot_by_targets, plot_average_by_shot, plot_domain_heatmap):
            figure = plot(pd.DataFrame(rows), configs, "full_finetuning", show_plots=False)
            self.assertIsNotNone(figure)

    def test_confusion_discovers_partial_and_compares_all_common_shots(self):
        configs = ["tstcc/base/standard/bench", "swav/base/standard/bench"]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for config in configs:
                for shot in (20, 100):
                    path = root / f"uci_har_to_motion_sense/{config}/k{shot:03d}/partial_ft_2"
                    path.mkdir(parents=True)
                    matrix = [[1, 0], [0, 1]] if shot == 20 else [[0, 1], [1, 0]]
                    (path / "detailed_all_seeds.json").write_text(json.dumps({
                        "seed_42": {"confusion_matrix": matrix, "per_class_f1": {"A": 0, "B": 0},
                                    "metrics": {"accuracy": 0}},
                    }))
            cache = load_all_data(root, eval_run="bench")
            self.assertEqual(len(cache), 4)
            result = compare_class_metrics(cache, configs, "motion_sense", "partial_2blocks")
            self.assertEqual(result["f1"].tolist(), [50, 50, 50, 50])
            curve = compare_class_metrics(cache, configs, "motion_sense", "partial_2blocks", by_shot=True)
            self.assertEqual(set(curve.loc[curve["k_shot"] == 20, "f1"]), {100})
            self.assertEqual(set(curve.loc[curve["k_shot"] == 100, "f1"]), {0})


if __name__ == "__main__":
    unittest.main()
