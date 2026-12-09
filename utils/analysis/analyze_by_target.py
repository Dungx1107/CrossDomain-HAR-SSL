import pandas as pd
from utils.analysis.confusion_metrics import (
    configs_to_pairs,
    mean_metrics_over_seeds
)


def run(
        loaded_data: dict,
        config_list: list[str],
        protocols: list[str],
        targets: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    target_pairs = set(configs_to_pairs(config_list))
    target_protocols = set(protocols)

    filtered_data = {}
    for key, item in loaded_data.items():
        m = item["meta"]
        if (m["method"], m["backbone"]) not in target_pairs:
            continue
        if m["protocol"] not in target_protocols:
            continue
        if targets is not None and m["target"] not in targets:
            continue
        filtered_data[key] = item

    print(f"[run] Tìm thấy {len(filtered_data)} cấu hình khớp.")

    if not filtered_data:
        return {}

    per_config_rows: list[dict] = []

    for key, item in filtered_data.items():
        f = item["meta"]
        detailed = item["detailed"]
        m = mean_metrics_over_seeds(detailed)
        class_names = detailed["class_names"]

        for idx, cls in enumerate(class_names):
            per_config_rows.append(
                dict(
                    target=f["target"],
                    source=f["source"],
                    method=f["method"],
                    backbone=f["backbone"],
                    k_shot=f["k_shot"],
                    protocol=f["protocol"],
                    class_name=cls,
                    precision=m["precision"][idx],
                    recall=m["recall"][idx],
                    f1=m["f1"][idx],
                    f1_std=m["f1_std"][idx],
                    support=m["support"][idx],
                    accuracy=m["accuracy"],
                )
            )

    per_config_df = pd.DataFrame(per_config_rows)

    group_cols = ["target", "protocol", "k_shot", "class_name"]
    agg = (
        per_config_df.groupby(group_cols, as_index=False)
        .agg(
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            f1_std=("f1_std", "mean"),
            support=("support", "mean"),
            accuracy=("accuracy", "mean"),
            n_configs=("method", "count"),
        )
    )

    result: dict[str, pd.DataFrame] = {}
    for target in sorted(agg["target"].unique()):
        k_df = agg[agg["target"] == target].sort_values(
            ["protocol", "k_shot", "class_name"]
        )
        result[target] = k_df

    return result