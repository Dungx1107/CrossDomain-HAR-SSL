"""Shared selection and matched comparisons for the cross-domain result CSV."""

import pandas as pd

IDENTITY = ["Method", "Variant", "Backbone", "Eval_Run"]
CASE = ["Source", "Target", "Shots_Int"]
MATCH_METADATA = ["Seed_IDs", "Target_Train_SHA256", "Target_Test_SHA256",
                  "Checkpoint_Selection", "Finetune_Epochs", "Finetune_Batch_Size"]


def prepare_results(frame):
    """Accept both the old CSV schema and the run-aware schema."""
    data = frame.copy()
    for column in ("Variant", "Eval_Run"):
        if column not in data:
            data[column] = "legacy"
        data[column] = data[column].fillna("legacy").astype(str)
    data["Shots_Int"] = data["Shots"].str.extract(r"^(\d+)_shot$", expand=False).astype(int)
    data["F1_Mean"] = pd.to_numeric(data["F1_Mean"], errors="coerce").where(
        lambda scores: scores.between(0, 100)
    )
    for column in ("Acc_Mean", "F1_Std", "Acc_Std"):
        values = data.get(column, pd.Series(index=data.index, dtype=float))
        data[column] = pd.to_numeric(values, errors="coerce").where(lambda scores: scores.between(0, 100))
    data["Pair"] = data["Source"] + " ➔ " + data["Target"]
    data["Config_ID"] = data["Method"].str.cat(data[IDENTITY[1:]], sep="/")
    return data


def select_results(frame, configs, protocol=None, *, eval_run=None, shots=None, domains=None):
    """Select old method/backbone aliases or explicit method/variant/backbone/run IDs.

    With protocol=None, each selector ends in /protocol for an explicit LP/FT comparison.
    A shorthand must resolve to one identity after filtering, never to a merge of runs.
    """
    data = prepare_results(frame)
    if eval_run is not None:
        data = data[data["Eval_Run"] == eval_run]
    if shots is not None:
        data = data[data["Shots_Int"].isin(shots)]
    if domains is not None:
        data = data[data["Source"].isin(domains) & data["Target"].isin(domains)]

    selected = []
    labels = []
    resolved = set()
    for selector in dict.fromkeys(configs):
        config, mode = selector.rsplit("/", 1) if protocol is None else (selector, protocol)
        if len(config.split("/")) not in (2, 4):
            raise ValueError(f"Cấu hình không hợp lệ: {selector} (dùng method/backbone hoặc method/variant/backbone/run).")
        subset = data[data["Protocol"] == mode]
        aliases = subset["Method"] + "/" + subset["Backbone"]
        rows = subset[(subset["Config_ID"] == config) | (aliases == config)]
        identities = rows["Config_ID"].unique()
        if len(identities) > 1:
            raise ValueError(f"{selector} khớp nhiều cấu hình: {', '.join(identities)}. Chọn ID đầy đủ hoặc lọc eval_run.")
        if len(identities) == 1:
            identity = (identities[0], mode)
            if identity in resolved:
                raise ValueError(f"Cấu hình được chọn hai lần qua các bí danh: {selector}")
            resolved.add(identity)
        labels.append(selector)
        selected.append(rows.assign(Config=selector))
    if not selected:
        raise ValueError("Chưa chọn cấu hình so sánh.")
    return pd.concat(selected, ignore_index=True), labels


def matched_cases(data, configs):
    """Return observed cases and their intersection across the requested configs."""
    keys = CASE + ["Config"]
    if data.duplicated(keys).any():
        example = data.loc[data.duplicated(keys, keep=False), keys].iloc[0].to_dict()
        raise ValueError(f"Trùng dòng kết quả: {example}")
    scores = data.pivot(index=CASE, columns="Config", values="F1_Mean").reindex(columns=configs)
    common = scores.dropna()
    metadata = [column for column in MATCH_METADATA if column in data]
    if metadata:
        inconsistent = data.groupby(CASE)[metadata].nunique().gt(1).any(axis=1)
        common = common.loc[~inconsistent.reindex(common.index)]
    return scores, common


def comparison_tables(data, configs):
    """Use the same matched case grid for all methods in every reported mean."""
    scores, common = matched_cases(data, configs)
    cases = scores.reset_index()
    cases["Matched"] = scores.index.isin(common.index)
    cases["Domain_Group"] = "pocket_to_pocket"
    cases.loc[cases["Source"] == "hhar_watch", "Domain_Group"] = "from_hhar_watch"
    cases.loc[cases["Target"] == "hhar_watch", "Domain_Group"] = "to_hhar_watch"

    summaries = []
    levels = {
        "all_shots": ["Domain_Group"],
        "by_shot": ["Domain_Group", "Shots_Int"],
        "by_source": ["Domain_Group", "Source"],
        "by_target": ["Domain_Group", "Target"],
        "by_pair": ["Source", "Target"],
        "by_source_shot": ["Domain_Group", "Source", "Shots_Int"],
        "by_target_shot": ["Domain_Group", "Target", "Shots_Int"],
    }
    acc = data.pivot(index=CASE, columns="Config", values="Acc_Mean").reindex(columns=configs)
    for level, columns in levels.items():
        for values, block in cases.groupby(columns, sort=True):
            values = values if isinstance(values, tuple) else (values,)
            matched = block.loc[block["Matched"]].set_index(CASE)[configs]
            paired_acc = acc.reindex(matched.index).dropna()
            means = matched.mean()
            for config in configs:
                summaries.append({
                    "Level": level, **dict(zip(columns, values)), "Config": config,
                    "F1_Mean": means[config], "F1_Delta_pp": means[config] - means[configs[0]],
                    "Acc_Mean": paired_acc[config].mean(), "Acc_Cases_Used": len(paired_acc),
                    "Cases_Used": len(matched), "Cases_Available": len(block),
                    "Shots_Used": matched.index.get_level_values("Shots_Int").nunique(),
                })

    # An overall learning curve must keep the same transfer pairs at each shown shot.
    fixed_curves = []
    for group, block in cases.groupby("Domain_Group"):
        matched = block[block["Matched"]]
        matched_shots = matched["Shots_Int"].unique()
        fixed = matched.groupby(["Source", "Target"])["Shots_Int"].transform("nunique") == len(matched_shots)
        fixed_rows = matched.loc[fixed]
        curve = fixed_rows.groupby("Shots_Int")[configs].mean().reindex(sorted(block["Shots_Int"].unique()))
        curve.index.name = "Shots_Int"
        curve = curve.reset_index().melt(id_vars="Shots_Int", var_name="Config", value_name="F1_Mean")
        curve["Domain_Group"] = group
        pair_counts = fixed_rows.groupby("Shots_Int").size()
        curve["Pairs_Used"] = curve["Shots_Int"].map(pair_counts).fillna(0).astype(int)
        curve["Pairs_Available"] = block[["Source", "Target"]].drop_duplicates().shape[0]
        fixed_curves.append(curve)
    curves = pd.concat(fixed_curves, ignore_index=True) if fixed_curves else pd.DataFrame()
    return cases, pd.DataFrame(summaries), curves
