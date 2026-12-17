"""Plot helpers used by the compare notebooks."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from utils.analysis.result_tables import comparison_tables, matched_cases, select_results


def _plot_pairs(data, configs, layout, title, show_plots, figsize=None):
    observed, common = matched_cases(data, configs)
    if common.empty:
        print("Không có cặp × shot đủ dữ liệu cho tất cả cấu hình đã chọn.")
        return None

    pairs = sorted({(src, tgt) for src, tgt, _ in common.index}, key=lambda pair: pair[::-1])
    if layout == "target":
        columns = [[p for p in pairs if p[1] == target] for target in sorted({p[1] for p in pairs})]
    elif layout == "source":
        columns = [[p for p in pairs if p[0] == source] for source in sorted({p[0] for p in pairs})]
    elif layout == "two_columns":
        columns = [
            [p for p in pairs if p[1].startswith("hhar_")],
            [p for p in pairs if not p[1].startswith("hhar_")],
        ]
    else:
        n_cols = min(3, len(pairs))
        columns = [pairs[col::n_cols] for col in range(n_cols)]

    n_rows = max(map(len, columns))
    n_cols = len(columns)
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False, sharey=True,
                             figsize=figsize or (5 * n_cols, 3.4 * n_rows + 1))
    colors = plt.get_cmap("tab20").colors
    for col, pairs_in_column in enumerate(columns):
        for idx, ax in enumerate(axes[:, col]):
            if idx >= len(pairs_in_column):
                ax.set_axis_off()
                continue
            source, target = pairs_in_column[idx]
            block = observed.xs((source, target), level=["Source", "Target"])
            # Reindex on observed shots so missing/unmatched points visibly break the line.
            scores = common.xs((source, target), level=["Source", "Target"]).reindex(block.index)
            for style, config in enumerate(configs):
                ax.plot(scores.index, scores[config], marker="o", color=colors[style % len(colors)])
            ax.set(title=f"{source} ➔ {target} ({scores.notna().all(axis=1).sum()}/{len(block)} shot)",
                   xlabel="K-shot", ylabel="Macro-F1 (%)" if col == 0 else "", ylim=(0, 100))
            ax.set_xticks(scores.index)
            ax.grid(alpha=0.25)

    handles = [Line2D([], [], marker="o", color=colors[idx % len(colors)], label=config)
               for idx, config in enumerate(configs)]
    fig.suptitle(f"{title} — {len(common)}/{len(observed)} cặp × shot khớp")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=min(3, len(configs)))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    if show_plots:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_by_targets(_df, config_list, protocol, title_suffix="", show_plots=True, k_shots=None,
                    domains=None, figsize=None, *, eval_run=None):
    data, configs = select_results(_df, config_list, protocol, eval_run=eval_run,
                                   shots=k_shots, domains=domains)
    return _plot_pairs(data, configs, "target", f"{protocol} · Theo miền đích {title_suffix}",
                       show_plots, figsize)


def plot_by_sources(_df, config_list, protocol, title_suffix="", show_plots=True, *, eval_run=None):
    data, configs = select_results(_df, config_list, protocol, eval_run=eval_run)
    return _plot_pairs(data, configs, "source", f"{protocol} · Theo miền nguồn {title_suffix}", show_plots)


def plot_by_targets_2_cols(_df, config_list, protocol, title_suffix="", show_plots=True, *, eval_run=None):
    data, configs = select_results(_df, config_list, protocol, eval_run=eval_run)
    return _plot_pairs(data, configs, "two_columns", f"{protocol} · Đích HHAR / miền khác {title_suffix}",
                       show_plots)


def plot_by_protocols(_df, config_list, show_plots=True, *, eval_run=None):
    """Compare selectors ending in /protocol on the same source, target, and k."""
    data, configs = select_results(_df, config_list, eval_run=eval_run)
    return _plot_pairs(data, configs, "grid", "So sánh protocol", show_plots)


def plot_average_by_shot(_df, config_list, protocol, show_plots=True, *, eval_run=None):
    """Plot matched means with the same transfer pairs at every shot in each group."""
    data, configs = select_results(_df, config_list, protocol, eval_run=eval_run)
    _, _, curves = comparison_tables(data, configs)
    if curves.empty or not curves["Pairs_Used"].any():
        print("Không có tập cặp miền chung trên toàn bộ các shot để vẽ đường trung bình.")
        return None
    groups = list(curves.groupby("Domain_Group"))
    fig, axes = plt.subplots(1, len(groups), squeeze=False, sharey=True, figsize=(5 * len(groups), 4))
    for ax, (name, block) in zip(axes[0], groups):
        for config, line in block.groupby("Config", sort=False):
            ax.plot(line["Shots_Int"], line["F1_Mean"], marker="o", label=config)
        used = block["Pairs_Used"].max()
        available = block["Pairs_Available"].iat[0]
        ax.set(title=f"{name} ({used}/{available} cặp)", xlabel="K-shot", ylim=(0, 100))
        ax.set_xticks(sorted(block["Shots_Int"].unique()))
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Macro-F1 (%)")
    axes[0, -1].legend()
    fig.tight_layout()
    if show_plots:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_domain_heatmap(_df, config_list, protocol, show_plots=True, *, eval_run=None, k_shots=None):
    """Source × target Macro-F1 averaged over identical shots within each pair."""
    data, configs = select_results(_df, config_list, protocol, eval_run=eval_run, shots=k_shots)
    _, summary, _ = comparison_tables(data, configs)
    if summary.empty or not summary["Cases_Used"].any():
        print("Không có cặp miền đủ dữ liệu để vẽ heatmap.")
        return None

    pairs = summary[summary["Level"] == "by_pair"]
    domains = sorted(set(pairs["Source"]) | set(pairs["Target"]))
    fig, axes = plt.subplots(1, len(configs), squeeze=False, layout="constrained",
                             figsize=(5 * len(configs), 4.5))
    for ax, config in zip(axes[0], configs):
        rows = pairs[pairs["Config"] == config]
        grid = rows.pivot(index="Source", columns="Target", values="F1_Mean").reindex(
            index=domains, columns=domains
        )
        heatmap = ax.imshow(grid.to_numpy(dtype=float), cmap="viridis", vmin=0, vmax=100)
        for row in rows.itertuples(index=False):
            x = domains.index(row.Target)
            y = domains.index(row.Source)
            if row.Cases_Used:
                ax.text(x, y, f"{row.F1_Mean:.1f}\n{row.Cases_Used}/{row.Cases_Available} shot",
                        ha="center", va="center", color="white" if row.F1_Mean < 55 else "black")
            else:
                ax.text(x, y, "N/A", ha="center", va="center")
        ax.set(title=config, xlabel="Miền đích", ylabel="Miền nguồn")
        ax.set_xticks(range(len(domains)), domains, rotation=30, ha="right")
        ax.set_yticks(range(len(domains)), domains)
    fig.colorbar(heatmap, ax=list(axes[0]), label="Macro-F1 (%)")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)
    return fig
