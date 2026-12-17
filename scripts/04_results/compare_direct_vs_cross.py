#!/usr/bin/env python3
"""Print, plot, and compare direct-transfer and cross-domain k-shot results.

Only cross-domain evaluations are included.  In particular, direct-transfer
``source_test`` directories are deliberately ignored because they are
in-domain diagnostics rather than source-to-target transfer results.

Example
-------
python scripts/04_results/compare_direct_vs_cross.py \
    --direct-root outputs_evaluation/direct_transfer \
    --cross-root outputs_evaluation/cross_k_shot \
    --output outputs_evaluation/direct_vs_cross
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.checkpoint_paths import cross_summary_paths

DOMAIN_ALIASES = {
    "motionsense": "motion_sense",
    "motion_sense": "motion_sense",
    "uci_har": "uci_har",
    "hhar_phone": "hhar_phone",
    "hhar_watch": "hhar_watch",
}
DOMAIN_LABELS = {
    "motion_sense": "MotionSense",
    "uci_har": "UCI-HAR",
    "hhar_phone": "HHAR-Phone",
    "hhar_watch": "HHAR-Watch",
}
METHOD_LABELS = {
    "tstcc": "TS-TCC",
    "swav": "SwAV",
    "pcl": "PCL",
    "crosshar": "CrossHAR",
    "tstcc_swav": "TS-TCC × SwAV",
    "tstcc_pcl": "TS-TCC × PCL",
}


def canonical_domain(value: str) -> str:
    return DOMAIN_ALIASES.get(value.lower(), value.lower())


def shot_value(value: str) -> int | None:
    match = re.search(r"(\d+)", value)
    return int(match.group(1)) if match else None


def load_records(root: Path, experiment: str, eval_run: str = "default") -> list[dict[str, Any]]:
    """Load summary JSON files while retaining only source-to-target records."""
    records: list[dict[str, Any]] = []
    if experiment == "direct":
        inputs = []
        for path in sorted(root.rglob("summary_*.json")):
            parts = path.relative_to(root).parts
            if len(parts) == 7:
                method, variant, source, shot, protocol, pair, _ = parts
                inputs.append((path, method, variant, source, shot, protocol, pair))
    else:
        inputs = []
        for path, method, variant, backbone, run, pair, shot in cross_summary_paths(root):
            if run != eval_run:
                continue
            if run == "legacy":
                protocol = path.parent.name
            else:
                manifest = json.loads((path.parents[2] / "manifest.json").read_text(encoding="utf-8"))
                method = manifest["method_id"]
                family_variant = {"tstcc_swav": "swav", "tstcc_pcl": "pcl"}.get(method, "base")
                pretrain_run = manifest["pretrain_run"]
                if variant != family_variant:
                    backbone = f"{backbone}_{variant}"
                if pretrain_run != "default":
                    backbone = f"{backbone}_{pretrain_run}"
                protocol = {"full_ft": "full_finetuning", "linear_probe": "linear_probing"}.get(
                    path.parent.name, path.parent.name,
                )
            inputs.append((path, method, backbone, None, shot, protocol, pair))

    for summary_path, method, variant, source, shot, protocol, pair in inputs:
        # The direct runner also writes source_test summaries.  This explicit
        # check is the guard that keeps in-domain data out of every output.
        if pair == "source_test" or "_to_" not in pair:
            continue
        source_from_pair, target_from_pair = pair.split("_to_", maxsplit=1)
        source = canonical_domain(source if experiment == "direct" else source_from_pair)
        target = canonical_domain(target_from_pair)
        if source == target:
            continue

        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            metrics = payload["overall_metrics"]
            mean = float(metrics["macro_f1_mean"])
            std = float(metrics.get("macro_f1_std", 0.0))
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            print(f"WARNING: skip malformed summary {summary_path}: {exc}")
            continue

        record = {
            "experiment": experiment,
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "variant": variant,
            "source": source,
            "target": target,
            "source_label": DOMAIN_LABELS.get(source, source),
            "target_label": DOMAIN_LABELS.get(target, target),
            "pair": f"{source}_to_{target}",
            "shot": shot_value(shot),
            "shot_name": shot,
            "protocol": protocol,
            "macro_f1_mean": mean,
            "macro_f1_std": std,
            "num_seeds": payload.get("num_seeds_tested"),
            "summary_path": str(summary_path),
        }
        records.append(record)
    return records


def deduplicate(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Keep one row per logical result and fail loudly on ambiguous duplicates."""
    df = pd.DataFrame(records)
    if df.empty:
        return df
    keys = ["experiment", "method", "variant", "source", "target", "shot", "protocol"]
    duplicate_count = df.duplicated(keys, keep=False).sum()
    if duplicate_count:
        print(f"WARNING: {duplicate_count} duplicate logical rows found; keeping the first sorted summary.")
        df = df.sort_values("summary_path").drop_duplicates(keys, keep="first")
    return df.sort_values(["experiment", "method", "variant", "source", "target", "shot", "protocol"])


def fmt(row: pd.Series) -> str:
    return f"{row.macro_f1_mean:.2f} ± {row.macro_f1_std:.2f}"


def print_table(title: str, df: pd.DataFrame) -> None:
    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)
    if df.empty:
        print("N/A (no matching cross-domain records)")
        return
    if "experiment" in df.columns:
        columns = ["experiment", "method_label", "variant", "source_label", "target_label", "shot_name", "protocol", "macro_f1_mean", "macro_f1_std"]
        table = df[columns].copy()
        table["macro_f1"] = table.apply(fmt, axis=1)
        table = table.drop(columns=["macro_f1_mean", "macro_f1_std"])
        table = table.rename(columns={"method_label": "method", "source_label": "source", "target_label": "target", "shot_name": "shot", "macro_f1": "macro_f1 (%)"})
    else:
        table = df[["method_label_direct", "variant", "source_label_direct", "target_label_direct", "shot_name_direct", "protocol", "direct_report", "cross_report", "delta_direct_minus_cross"]].copy()
        table = table.rename(columns={"method_label_direct": "method", "source_label_direct": "source", "target_label_direct": "target", "shot_name_direct": "shot", "direct_report": "direct macro F1 (%)", "cross_report": "cross macro F1 (%)", "delta_direct_minus_cross": "direct-cross (pp)"})
    print(table.to_string(index=False))


def make_comparison(direct: pd.DataFrame, cross: pd.DataFrame, compare_shot: int, protocol: str) -> pd.DataFrame:
    d = direct[(direct.shot == compare_shot) & (direct.protocol == protocol)].copy()
    c = cross[(cross.shot == compare_shot) & (cross.protocol == protocol)].copy()
    keys = ["method", "variant", "source", "target", "shot", "protocol"]
    merged = d.merge(c, on=keys, suffixes=("_direct", "_cross"), how="inner")
    if merged.empty:
        return merged
    merged["delta_direct_minus_cross"] = merged.macro_f1_mean_direct - merged.macro_f1_mean_cross
    merged["direct_report"] = merged.apply(lambda r: f"{r.macro_f1_mean_direct:.2f} ± {r.macro_f1_std_direct:.2f}", axis=1)
    merged["cross_report"] = merged.apply(lambda r: f"{r.macro_f1_mean_cross:.2f} ± {r.macro_f1_std_cross:.2f}", axis=1)
    return merged.sort_values(keys)


def save_bar_chart(df: pd.DataFrame, output: Path, compare_shot: int, protocol: str) -> None:
    if df.empty:
        return
    labels = sorted(df.pair_direct.unique())
    configs = sorted(df.apply(lambda r: f"{r.method_label_direct} ({r.variant})", axis=1).unique())
    x = np.arange(len(labels))
    width = 0.8 / max(1, len(configs))
    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 1.4), 7))
    for i, config in enumerate(configs):
        subset = df[df.apply(lambda r: f"{r.method_label_direct} ({r.variant})" == config, axis=1)].set_index("pair_direct").reindex(labels)
        pos = x + (i - (len(configs) - 1) / 2) * width
        ax.bar(pos, subset.macro_f1_mean_direct, width, yerr=subset.macro_f1_std_direct, capsize=3, label=f"Direct · {config}", alpha=0.85)
        ax.bar(pos, subset.macro_f1_mean_cross, width, yerr=subset.macro_f1_std_cross, capsize=3, fill=False, edgecolor="black", linewidth=1.2, label=f"Cross k-shot · {config}")
    ax.set_xticks(x, [p.replace("_to_", " → ") for p in labels], rotation=35, ha="right")
    ax.set_ylabel("Macro F1 (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Direct transfer vs cross-domain k-shot · {compare_shot}-shot · {protocol.replace('_', ' ').title()}")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / f"direct_vs_cross_{compare_shot}shot.png", dpi=250)
    plt.close(fig)


def save_learning_curve(cross: pd.DataFrame, output: Path, protocol: str) -> None:
    df = cross[cross.protocol == protocol].copy()
    if df.empty:
        return
    grouped = df.groupby(["method_label", "variant", "shot"], as_index=False).agg(mean=("macro_f1_mean", "mean"), std=("macro_f1_std", "mean"), n=("macro_f1_mean", "size"))
    fig, ax = plt.subplots(figsize=(11, 7))
    for (method, variant), subset in grouped.groupby(["method_label", "variant"]):
        subset = subset.sort_values("shot")
        label = f"{method} ({variant})"
        ax.errorbar(subset["shot"], subset["mean"], yerr=subset["std"], marker="o", linewidth=1.8, capsize=3, label=label)
    ax.set_xlabel("Labeled samples per class (k-shot)")
    ax.set_ylabel("Macro F1 (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Cross-domain k-shot learning curve · {protocol.replace('_', ' ').title()}")
    ax.set_xticks(sorted(grouped.shot.dropna().unique()))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output / "cross_k_shot_learning_curve.png", dpi=250)
    plt.close(fig)


def save_heatmap(df: pd.DataFrame, output: Path, compare_shot: int, protocol: str) -> None:
    if df.empty:
        return
    df = df.copy()
    df["config"] = df.method_label_direct + " (" + df.variant + ")"
    pivot = df.pivot_table(index="config", columns="pair_direct", values="delta_direct_minus_cross", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(max(10, len(pivot.columns) * 1.3), max(4, len(pivot) * 0.6)))
    image = ax.imshow(pivot.fillna(np.nan).values, cmap="RdBu_r", vmin=-50, vmax=50, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), [x.replace("_to_", " → ") for x in pivot.columns], rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_title(f"Direct − cross k-shot macro-F1 gap · {compare_shot}-shot")
    ax.set_xlabel("Source → target")
    ax.set_ylabel("Method and variant")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Direct − cross macro F1 (percentage points)")
    fig.tight_layout()
    fig.savefig(output / f"direct_minus_cross_heatmap_{compare_shot}shot.png", dpi=250)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-root", type=Path, default=Path("outputs_evaluation/direct_transfer"))
    parser.add_argument("--cross-root", type=Path, default=Path("outputs_evaluation/cross_k_shot"))
    parser.add_argument("--output", type=Path, default=Path("outputs_evaluation/direct_vs_cross"))
    parser.add_argument("--cross-eval-run", default="default", help="Use legacy for historical cross results")
    parser.add_argument("--compare-shot", type=int, default=100, help="Shot level used for direct-vs-cross matching.")
    parser.add_argument("--protocol", default="full_finetuning", choices=["full_finetuning", "linear_probing"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name, root in (("direct", args.direct_root), ("cross", args.cross_root)):
        if not root.is_dir():
            raise FileNotFoundError(f"{name} result root does not exist: {root}")
    direct = deduplicate(load_records(args.direct_root, "direct"))
    cross = deduplicate(load_records(args.cross_root, "cross", args.cross_eval_run))
    args.output.mkdir(parents=True, exist_ok=True)

    direct_cross = direct[direct.protocol == args.protocol].copy()
    comparison = make_comparison(direct, cross, args.compare_shot, args.protocol)
    print_table("DIRECT TRANSFER — CROSS-DOMAIN ONLY (source_test excluded)", direct_cross)
    print_table(f"DIRECT VS CROSS K-SHOT — MATCHED {args.compare_shot}-SHOT PAIRS", comparison)
    print(f"\nMatched pairs: {len(comparison)}")
    if not comparison.empty:
        print(comparison[["method_label_direct", "variant", "pair_direct", "direct_report", "cross_report", "delta_direct_minus_cross"]].to_string(index=False))

    direct_cross.to_csv(args.output / "direct_cross_only.csv", index=False)
    cross.to_csv(args.output / "cross_k_shot_all_cross_domain.csv", index=False)
    comparison.to_csv(args.output / f"direct_vs_cross_{args.compare_shot}shot.csv", index=False)
    save_bar_chart(comparison, args.output, args.compare_shot, args.protocol)
    save_learning_curve(cross, args.output, args.protocol)
    save_heatmap(comparison, args.output, args.compare_shot, args.protocol)
    print(f"\nSaved tables and figures to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
