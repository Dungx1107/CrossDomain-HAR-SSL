"""Compare configurations from the detail CSV across all comparable shots."""

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.analysis.result_tables import comparison_tables, prepare_results, select_results
from utils.checkpoint_paths import get_output_root

CSV_PATH = get_output_root() / "outputs_evaluation" / "aggregated_k_shot_detailed_all_runs.csv"


def read_table(path):
    return pd.read_csv(path, dtype={"Eval_Run": str, "Seed_IDs": str})


def print_k_shot_table(config_list, protocol, csv_path=CSV_PATH, decimals=2, *, eval_run=None):
    data, labels = select_results(read_table(csv_path), config_list, protocol, eval_run=eval_run)
    cases, summary, curves = comparison_tables(data, labels)
    print_comparison(protocol, cases, summary, decimals)
    return cases, summary, curves


def print_comparison(protocol, cases, summary, decimals=2):
    print(f"\n{protocol}: {cases['Matched'].sum()}/{len(cases)} cặp nguồn→đích × shot quan sát được có thể so sánh.")
    if not summary.empty:
        overall = summary[summary["Level"] == "all_shots"]
        columns = ["Domain_Group", "Config", "F1_Mean", "F1_Delta_pp", "Acc_Mean",
                   "Acc_Cases_Used", "Cases_Used", "Cases_Available", "Shots_Used"]
        print(overall[columns].round(decimals).to_string(index=False, na_rep="N/A"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=CSV_PATH)
    parser.add_argument("--output-dir", type=Path, help="Xuất bảng case, trung bình và đường k-shot ra CSV")
    parser.add_argument("--configs", nargs="+", help="method/backbone hoặc method/variant/backbone/run")
    parser.add_argument("--protocol", help="Mặc định: chạy riêng từng protocol có sẵn")
    parser.add_argument("--eval-run", help="Lọc một lượt đánh giá")
    parser.add_argument("--axis", choices=["method", "backbone"], default="method",
                        help="Nhóm tự động: giữ backbone hoặc giữ method/variant")
    args = parser.parse_args()
    frame = read_table(args.input)
    data = prepare_results(frame)
    data = data[data["Eval_Run"] == args.eval_run] if args.eval_run is not None else data
    data = data[data["Protocol"] == args.protocol] if args.protocol is not None else data

    if args.configs:
        groups = [((protocol,), args.configs) for protocol in sorted(data["Protocol"].unique())]
    else:
        fixed = ["Backbone"] if args.axis == "method" else ["Method", "Variant"]
        groups = [(key, block["Config_ID"].unique().tolist())
                  for key, block in data.groupby(["Protocol", "Eval_Run", *fixed])
                  if block["Config_ID"].nunique() >= 2]
    if not groups:
        parser.error("Không có nhóm để so sánh; kiểm tra run, protocol hoặc chọn --configs.")

    outputs = {"cases": [], "means": [], "learning_curve": []}
    for key, configs in groups:
        protocol = key[0]
        result, labels = select_results(data, configs, protocol, eval_run=args.eval_run)
        cases, summary, curves = comparison_tables(result, labels)
        print_comparison(" / ".join(key), cases, summary)
        for name, table in zip(outputs, (cases, summary, curves)):
            outputs[name].append(table.assign(Comparison=" / ".join(key), Protocol=protocol))

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, tables in outputs.items():
            out = args.output_dir / f"k_shot_{name}.csv"
            pd.concat(tables, ignore_index=True).to_csv(out, index=False, na_rep="N/A")
            print(out)


if __name__ == "__main__":
    main()
