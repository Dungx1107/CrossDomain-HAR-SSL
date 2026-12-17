"""Build the compatible cross-domain detail CSV and descriptive k-shot pivot."""

import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.analysis.result_tables import CASE, IDENTITY, prepare_results
from utils.checkpoint_paths import cross_summary_paths, get_output_root, normalize_transfer_protocol

DETAIL_NAME = "aggregated_k_shot_detailed.csv"
PIVOT_NAME = "pivot_k_shot_f1_report.csv"
METRICS = {
    "F1_Mean": "macro_f1_mean", "F1_Std": "macro_f1_std",
    "Acc_Mean": "accuracy_mean", "Acc_Std": "accuracy_std",
    "Precision_Mean": "macro_precision_mean", "Recall_Mean": "macro_recall_mean",
}
COLUMNS = [
    "Method", "Variant", "Backbone", "Eval_Run", "Source", "Target", "Shots", "Protocol",
    "F1_Score", "Accuracy", "Precision_Mean", "Recall_Mean", "Train_Time_s", "Infer_Time_s",
    "F1_Mean", "F1_Std", "Acc_Mean", "Acc_Std", "Num_Seeds", "Seed_IDs",
    "Method_ID", "Pretrain_Run", "Checkpoint_Selection", "Checkpoint_SHA256",
    "Target_Train_SHA256", "Target_Test_SHA256", "Finetune_Epochs", "Finetune_Batch_Size",
    "Summary_Path",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def extract_metrics(summary, *, legacy):
    metrics = summary.get("overall_metrics", {})
    values = {output: number(metrics.get(field)) for output, field in METRICS.items()}
    unit = summary.get("metric_unit")
    means = [values[key] for key in ("F1_Mean", "Acc_Mean", "Precision_Mean", "Recall_Mean")]
    # Only infer fractional units on historical files without an explicit unit.
    if unit == "fraction" or (legacy and unit is None and 0 < max(v or 0 for v in means) <= 1):
        values = {key: value * 100 if value is not None else None for key, value in values.items()}
    if any(value is not None and not 0 <= value <= 100 for value in values.values()):
        raise ValueError("Chỉ số phân loại nằm ngoài [0, 100]")
    timing = summary.get("timing", {})
    return {
        **values,
        "Train_Time_s": number(timing.get("train_time_mean_sec")),
        "Infer_Time_s": number(timing.get("inference_time_mean_sec")),
    }


def format_score(mean, std):
    if mean is None:
        return "N/A"
    return f"{mean:.2f} ± {std:.2f}" if std is not None else f"{mean:.2f} ± N/A"


def write_csv(frame, path, *, index=False):
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                prefix=f".{path.stem}.", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            frame.to_csv(handle, index=index)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_k_shot_results(root, *, method=None, eval_run=None, include_legacy=True):
    rows = []
    read_manifest = lru_cache(maxsize=None)(read_json)
    for path, family, variant, backbone, run, pair, shot in cross_summary_paths(root):
        legacy = path.name != "summary.json"
        if (legacy and not include_legacy) or (eval_run is not None and run != eval_run):
            continue
        if not legacy and run == "smoke":
            continue

        source, target = pair.split("_to_", 1)
        k = int(shot.removesuffix("_shot"))
        coordinates = {
            "source_domain": source, "target_domain": target, "method": family,
            "variant": variant, "backbone": backbone, "eval_run": run,
        }
        try:
            manifest = {} if legacy else read_manifest(path.parents[2] / "manifest.json")
            method_id = manifest.get("method_id", family)
            if method is not None and method not in (family, method_id, f"{family}_{variant}"):
                continue
            if not legacy and any(manifest.get(key) != value for key, value in coordinates.items()):
                raise ValueError("Manifest không khớp đường dẫn kết quả")
            summary = read_json(path)
            protocol = normalize_transfer_protocol(summary.get("protocol") or path.parent.name)
            if not legacy and (summary.get("k_value") != k or k not in manifest["k_shots"]
                               or protocol != normalize_transfer_protocol(path.parent.name)):
                raise ValueError("Shot/protocol trong summary không khớp manifest hoặc thư mục")

            quick_lookup = summary.get("seed_quick_lookup", {})
            seeds = sorted(int(seed) for seed in quick_lookup)
            count = summary.get("num_seeds_tested")
            if not legacy and (count != len(manifest["seeds"]) or seeds != sorted(manifest["seeds"])):
                raise ValueError("Danh sách seed trong summary không khớp manifest")

            metrics = extract_metrics(summary, legacy=legacy)
            rows.append({
                "Method": family, "Variant": variant, "Backbone": backbone, "Eval_Run": run,
                "Source": source, "Target": target, "Shots": shot, "Protocol": protocol,
                "F1_Score": format_score(metrics["F1_Mean"], metrics["F1_Std"]),
                "Accuracy": format_score(metrics["Acc_Mean"], metrics["Acc_Std"]),
                **metrics, "Num_Seeds": count, "Seed_IDs": "|".join(map(str, seeds)) or None,
                "Method_ID": method_id, "Pretrain_Run": manifest.get("pretrain_run"),
                "Checkpoint_Selection": manifest.get("checkpoint_selection"),
                "Checkpoint_SHA256": manifest.get("checkpoint", {}).get("sha256"),
                "Target_Train_SHA256": manifest.get("target_train", {}).get("sha256"),
                "Target_Test_SHA256": manifest.get("target_test", {}).get("sha256"),
                "Finetune_Epochs": manifest.get("epochs"),
                "Finetune_Batch_Size": manifest.get("batch_size"),
                "Summary_Path": path.relative_to(root).as_posix(),
            })
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"Bỏ qua {path}: {exc}", file=sys.stderr)
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Thư mục cross_k_shot đã giải nén")
    parser.add_argument("--output", type=Path, help="Đường dẫn CSV đầu ra")
    parser.add_argument("--method", help="Lọc family, method ID hoặc family_variant")
    parser.add_argument("--eval-run", "--eval_run", help="Lọc một lượt đánh giá")
    parser.add_argument("--mode", choices=["overwrite", "append"], default="overwrite")
    parser.add_argument("--out_name", help="Tên CSV dưới outputs_evaluation (tùy chọn cũ)")
    legacy = parser.add_mutually_exclusive_group()
    legacy.add_argument("--include-legacy", "--include_legacy", dest="legacy", action="store_true")
    legacy.add_argument("--no-legacy", dest="legacy", action="store_false")
    parser.set_defaults(legacy=True)
    args = parser.parse_args()

    output_root = get_output_root() / "outputs_evaluation"
    root = args.input or output_root / "cross_k_shot"
    suffix = f"_{args.eval_run}" if args.eval_run else "_all_runs"
    if args.method:
        suffix += f"_{args.method}"
    out = args.output or output_root / (args.out_name or f"{Path(DETAIL_NAME).stem}{suffix}.csv")
    if not root.is_dir():
        parser.error(f"Không tìm thấy thư mục kết quả: {root}")
    rows = parse_k_shot_results(root, method=args.method, eval_run=args.eval_run, include_legacy=args.legacy)
    if rows.empty:
        parser.error("Không có bản ghi hợp lệ; không ghi đè CSV.")
    data = prepare_results(rows)
    keys = IDENTITY + CASE + ["Protocol"]
    if data.duplicated(keys).any():
        parser.error("Có summary trùng khóa Method/Variant/Backbone/Run/Source/Target/Shot/Protocol.")
    if args.mode == "append" and out.exists():
        previous = prepare_results(pd.read_csv(out, dtype={"Eval_Run": str, "Seed_IDs": str}))
        if previous.duplicated(keys).any():
            parser.error(f"CSV đích đã có khóa trùng: {out}")
        data = pd.concat([previous, data], ignore_index=True).drop_duplicates(keys, keep="last")

    data = data.sort_values(keys)
    out.parent.mkdir(parents=True, exist_ok=True)
    # A descriptive pivot, not a matched ranking. Count each configuration's observed pairs.
    stats = data.groupby(["Shots_Int", "Protocol", *IDENTITY])["F1_Mean"].agg(["mean", "count"])
    pivot = stats.unstack(IDENTITY)
    pivot_out = out.with_name(PIVOT_NAME if out.name == DETAIL_NAME else f"{out.stem}_pivot.csv")
    write_csv(data.reindex(columns=COLUMNS + ["Shots_Int", "Config_ID"]), out)
    write_csv(pivot, pivot_out, index=True)
    print(f"{len(data)} dòng → {out}\nPivot mô tả (mean, số cặp có F1) → {pivot_out}")


if __name__ == "__main__":
    main()
