import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.lines import Line2D

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.lines import Line2D


def plot_by_targets(_df, config_list, protocol, title_suffix="", show_plots=True, k_shots=None, domains=None,
                    figsize=None):
    configs = [tuple(item.split("/")) for item in config_list]
    config_names = [f"{m} ({b})" for m, b in configs]

    # 1. Lọc theo Protocol và Config
    df_filtered = _df[_df['Protocol'] == protocol].copy()
    df_filtered['Config'] = df_filtered['Method'] + " (" + df_filtered['Backbone'] + ")"
    df_filtered = df_filtered[df_filtered['Config'].isin(config_names)]

    # 2. Lọc theo danh sách K-Shots (nếu có truyền vào)
    if k_shots is not None:
        df_filtered = df_filtered[df_filtered['Shots_Int'].isin(k_shots)]

    # 3. Lọc theo danh sách Domains (nếu có truyền vào)
    if domains is not None:
        valid_pairs = []
        for p in df_filtered['Pair'].unique():
            src, tgt = p.split(" ➔ ")
            if src in domains and tgt in domains:
                valid_pairs.append(p)
        df_filtered = df_filtered[df_filtered['Pair'].isin(valid_pairs)]

    if df_filtered.empty:
        print(f"⚠️ Không có dữ liệu cho các cấu hình: {config_list} trong {protocol} (sau khi lọc)")
        return

    min_points = 1 if k_shots is not None else 3
    valid_pairs = [p for p in df_filtered['Pair'].unique() if
                   len(df_filtered[df_filtered['Pair'] == p]['Shots_Int'].unique()) >= min_points]

    if not valid_pairs:
        print("⚠️ Không có cặp nào đủ dữ liệu để vẽ.")
        return

    # Cột là Target, Hàng là Source
    targets = sorted(list(set([p.split(" ➔ ")[1] for p in valid_pairs])))
    n_cols = len(targets)

    target_counts = {tgt: 0 for tgt in targets}
    for p in valid_pairs:
        target_counts[p.split(" ➔ ")[1]] += 1
    n_rows = max(target_counts.values())

    # --- TỰ ĐỘNG TÍNH FIGURE SIZE NẾU KHÔNG TRUYỀN VÀO ---
    if figsize is None:
        # Chiều rộng: 4.5 inch mỗi cột (vừa đủ cho 2 cột) + 1.5 inch cho legend
        # Chiều cao: 4.0 inch mỗi hàng + 2.0 inch cho title và legend
        figsize = (4.5 * n_cols + 1.5, 4.0 * n_rows + 2.0)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharey=False)  # Bỏ sharey để tránh dẹt hình
    axes = np.atleast_2d(axes)
    if axes.shape[1] != n_cols:
        axes = axes.T

    HIGH_CONTRAST_COLORS = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#8338EC", "#FF006E", "#457B9D", "#E76F51"]
    palette = HIGH_CONTRAST_COLORS[:len(config_names)]
    MARKERS = ['o', 's', 'v', 'D', '^', 'P', 'X', '*']
    row_counters = {tgt: 0 for tgt in targets}

    valid_pairs.sort(key=lambda x: (x.split(" ➔ ")[1], x.split(" ➔ ")[0]))

    for pair in valid_pairs:
        src, tgt = pair.split(" ➔ ")
        col_idx = targets.index(tgt)
        row_idx = row_counters[tgt]

        ax = axes[row_idx, col_idx]
        df_pair = df_filtered[df_filtered['Pair'] == pair]

        sns.lineplot(
            data=df_pair, x='Shots_Int', y='F1_Mean', hue='Config',
            style='Config', markers=MARKERS[:len(config_names)], dashes=False,
            linewidth=2, markersize=7, ax=ax, legend=False,
            palette=dict(zip(config_names, palette)), hue_order=config_names, style_order=config_names
        )

        # SỬA TITLE: Rõ ràng và in đậm
        ax.set_title(f'{src} ➔ {tgt}', fontsize=12, fontweight='bold', pad=12, color='#1D3557')

        ax.set_xlabel('Số lượng K-Shot' if row_idx == n_rows - 1 else '', fontsize=10)
        ax.set_ylabel('Macro F1-Score (%)' if col_idx == 0 else '', fontsize=10)

        if not df_pair.empty:
            ax.set_xticks(sorted(df_pair['Shots_Int'].unique()))

        ax.set_ylim(10, 100)
        ax.grid(True, linestyle='--', alpha=0.7)

        row_counters[tgt] += 1

    # Ẩn các ô trống
    for col_idx, tgt in enumerate(targets):
        for row_idx in range(row_counters[tgt], n_rows):
            axes[row_idx, col_idx].axis('off')

    fig.suptitle(f'So sánh F1-Score (Cột: Target - {protocol} - {title_suffix})', fontsize=16, fontweight='bold',
                 y=0.98)

    custom_lines = [Line2D([0], [0], color=palette[idx], lw=2, marker=MARKERS[idx]) for idx in range(len(config_names))]

    # Đặt Legend ở phía trên, nằm giữa Title và các Subplots
    fig.legend(custom_lines, config_names, title='Cấu hình', loc='upper center',
               bbox_to_anchor=(0.5, 0.92), ncol=min(len(config_names), 4),
               fontsize=9, title_fontsize=10, frameon=True, borderpad=0.6, columnspacing=1.5)

    # Tinh chỉnh khoảng cách (top rộng ra để chừa chỗ cho Legend)
    plt.subplots_adjust(top=0.78, bottom=0.1, left=0.1, right=0.95, wspace=0.25, hspace=0.35)

    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def plot_by_sources(_df, config_list, protocol, title_suffix="", show_plots=True):
    configs = [tuple(item.split("/")) for item in config_list]
    config_names = [f"{m} ({b})" for m, b in configs]

    df_filtered = _df[_df['Protocol'] == protocol].copy()
    df_filtered['Config'] = df_filtered['Method'] + " (" + df_filtered['Backbone'] + ")"
    df_filtered = df_filtered[df_filtered['Config'].isin(config_names)]

    if df_filtered.empty:
        print(f"⚠️ Không có dữ liệu cho các cấu hình: {config_list} trong {protocol}")
        return

    valid_pairs = [p for p in df_filtered['Pair'].unique() if
                   len(df_filtered[df_filtered['Pair'] == p]['Shots_Int'].unique()) >= 3]
    if not valid_pairs:
        return

    # Cột là Source, Hàng là Target
    sources = sorted(list(set([p.split(" ➔ ")[0] for p in valid_pairs])))
    n_cols = len(sources)

    source_counts = {src: 0 for src in sources}
    for p in valid_pairs:
        source_counts[p.split(" ➔ ")[0]] += 1
    n_rows = max(source_counts.values())

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4.2 * n_rows + 2.5), sharey=True)
    axes = np.atleast_2d(axes)
    if axes.shape[1] != n_cols:
        axes = axes.T

    HIGH_CONTRAST_COLORS = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#8338EC", "#FF006E"]
    palette = HIGH_CONTRAST_COLORS[:len(config_names)]
    MARKERS = ['o', 's', 'v', 'D', '^', 'P']
    row_counters = {src: 0 for src in sources}

    # Sắp xếp cặp theo Source (cột) -> Target (hàng)
    valid_pairs.sort(key=lambda x: (x.split(" ➔ ")[0], x.split(" ➔ ")[1]))

    for pair in valid_pairs:
        src, tgt = pair.split(" ➔ ")
        col_idx = sources.index(src)
        row_idx = row_counters[src]

        ax = axes[row_idx, col_idx]
        df_pair = df_filtered[df_filtered['Pair'] == pair]

        sns.lineplot(
            data=df_pair, x='Shots_Int', y='F1_Mean', hue='Config',
            style='Config', markers=MARKERS[:len(config_names)], dashes=False,
            linewidth=2, markersize=7, ax=ax, legend=False,
            palette=dict(zip(config_names, palette)), hue_order=config_names, style_order=config_names
        )

        ax.set_title(f'{pair}', fontsize=11, fontweight='bold', pad=10)
        ax.set_xlabel('Số lượng K-Shot' if row_idx == n_rows - 1 else '', fontsize=9)
        ax.set_ylabel('Macro F1-Score (%)' if col_idx == 0 else '', fontsize=9)
        ax.set_xticks(sorted(df_pair['Shots_Int'].unique()))
        ax.set_ylim(10, 100)
        ax.grid(True, linestyle='--', alpha=0.6)

        row_counters[src] += 1

    # Ẩn các ô trống
    for col_idx, src in enumerate(sources):
        for row_idx in range(row_counters[src], n_rows):
            axes[row_idx, col_idx].axis('off')

    fig.suptitle(f'So sánh F1-Score (Cột: Source - {protocol} - {title_suffix})', fontsize=18, fontweight='bold',
                 y=0.97)

    custom_lines = [Line2D([0], [0], color=palette[idx], lw=2, marker=MARKERS[idx]) for idx in range(len(config_names))]
    fig.legend(custom_lines, config_names, title='Cấu hình', loc='upper center', bbox_to_anchor=(0.5, 0.92),
               ncol=len(config_names), fontsize=11, title_fontsize=12, frameon=True, borderpad=0.6, columnspacing=2.0)

    plt.subplots_adjust(top=0.80, bottom=0.08, left=0.06, right=0.98, wspace=0.18, hspace=0.45)
    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def plot_by_targets_2_cols(_df, config_list, protocol, title_suffix="", show_plots=True):
    configs = [tuple(item.split("/")) for item in config_list]
    config_names = [f"{m} ({b})" for m, b in configs]

    df_filtered = _df[_df['Protocol'] == protocol].copy()
    df_filtered['Config'] = df_filtered['Method'] + " (" + df_filtered['Backbone'] + ")"
    df_filtered = df_filtered[df_filtered['Config'].isin(config_names)]

    if df_filtered.empty:
        print(f"⚠️ Không có dữ liệu cho các cấu hình: {config_list} trong {protocol}")
        return

    valid_pairs = [p for p in df_filtered['Pair'].unique() if
                   len(df_filtered[df_filtered['Pair'] == p]['Shots_Int'].unique()) >= 3]
    if not valid_pairs:
        return

    # Phân loại các cặp vào 2 cột
    # Cột 0: Target là hhar (hhar_watch, hhar_phone)
    # Cột 1: Target là uci_har hoặc motion_sense
    pairs_col0 = [p for p in valid_pairs if p.split(" ➔ ")[1] in ['hhar_watch', 'hhar_phone']]
    pairs_col1 = [p for p in valid_pairs if p.split(" ➔ ")[1] in ['uci_har', 'motion_sense']]

    # Sắp xếp lại thứ tự cho đẹp (theo Target rồi đến Source)
    pairs_col0.sort(key=lambda x: (x.split(" ➔ ")[1], x.split(" ➔ ")[0]))
    pairs_col1.sort(key=lambda x: (x.split(" ➔ ")[1], x.split(" ➔ ")[0]))

    # Tính số hàng cần thiết cho mỗi cột
    n_rows_col0 = len(pairs_col0)
    n_rows_col1 = len(pairs_col1)
    n_rows = max(n_rows_col0, n_rows_col1)

    # Tạo figure với 2 cột
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 4.2 * n_rows + 2.5), sharey=True)

    # Đảm bảo axes luôn là mảng 2D kể cả khi n_rows = 1
    if n_rows == 1:
        axes = np.array([axes])

    HIGH_CONTRAST_COLORS = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#8338EC", "#FF006E"]
    palette = HIGH_CONTRAST_COLORS[:len(config_names)]
    MARKERS = ['o', 's', 'v', 'D', '^', 'P']

    def draw_plot(ax, pair):
        src, tgt = pair.split(" ➔ ")
        df_pair = df_filtered[df_filtered['Pair'] == pair]

        sns.lineplot(
            data=df_pair, x='Shots_Int', y='F1_Mean', hue='Config',
            style='Config', markers=MARKERS[:len(config_names)], dashes=False,
            linewidth=2, markersize=7, ax=ax, legend=False,
            palette=dict(zip(config_names, palette)), hue_order=config_names, style_order=config_names
        )

        ax.set_title(f'{pair}', fontsize=11, fontweight='bold', pad=10)
        ax.set_xlabel('Số lượng K-Shot', fontsize=9)
        ax.set_ylabel('Macro F1-Score (%)', fontsize=9)
        ax.set_xticks(sorted(df_pair['Shots_Int'].unique()))
        ax.set_ylim(10, 100)
        ax.grid(True, linestyle='--', alpha=0.6)

    # Vẽ cột 0 (Target: HHAR)
    for i, pair in enumerate(pairs_col0):
        draw_plot(axes[i, 0], pair)

    # Ẩn các ô trống ở cột 0 (nếu có)
    for i in range(n_rows_col0, n_rows):
        axes[i, 0].axis('off')

    # Vẽ cột 1 (Target: UCI, MotionSense)
    for i, pair in enumerate(pairs_col1):
        draw_plot(axes[i, 1], pair)

    # Ẩn các ô trống ở cột 1 (nếu có)
    for i in range(n_rows_col1, n_rows):
        axes[i, 1].axis('off')

    # Tạo tiêu đề chung
    fig.suptitle(
        f'So sánh F1-Score - {protocol} - {title_suffix}',
        fontsize=16, fontweight='bold', y=0.98)

    # Tạo legend chung
    custom_lines = [Line2D([0], [0], color=palette[idx], lw=2, marker=MARKERS[idx]) for idx in range(len(config_names))]
    fig.legend(custom_lines, config_names, title='Cấu hình', loc='upper center', bbox_to_anchor=(0.5, 0.93),
               ncol=len(config_names), fontsize=11, title_fontsize=12, frameon=True, borderpad=0.6, columnspacing=2.0)

    plt.subplots_adjust(top=0.85, bottom=0.08, left=0.08, right=0.95, wspace=0.2, hspace=0.4)

    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def plot_by_protocols(_df, config_list, show_plots=True):
    """
    Vẽ biểu đồ so sánh F1-Score giữa các Protocol khác nhau (hoặc so sánh chéo Method/Backbone/Protocol).

    Args:
        config_list (list): Danh sách các chuỗi định danh "method/backbone/protocol"
                            (VD: ["tstcc/standard/full_finetuning", "tstcc/cnn_lstm/linear_probing"])
        show_plots (bool): True để hiển thị, False để đóng fig.
    """
    # 1. Parse cấu hình đầu vào
    parsed_configs = []
    for item in config_list:
        parts = item.split("/")
        if len(parts) == 3:
            method, backbone, protocol = parts
            # Nhãn hiển thị trên legend
            label = f"{method} ({backbone}) - {protocol}"
            parsed_configs.append({'method': method, 'backbone': backbone, 'protocol': protocol, 'label': label})
        else:
            print(f"⚠️ Bỏ qua config không đúng định dạng 'method/backbone/protocol': {item}")
            continue

    if not parsed_configs:
        return

    # 2. Lọc dữ liệu
    df_filtered = _df.copy()
    df_filtered['Config_Label'] = df_filtered['Method'] + " (" + df_filtered['Backbone'] + ") - " + df_filtered[
        'Protocol']

    valid_labels = [c['label'] for c in parsed_configs]
    df_filtered = df_filtered[df_filtered['Config_Label'].isin(valid_labels)]

    if df_filtered.empty:
        print(f"⚠️ Không có dữ liệu cho các cấu hình: {config_list}")
        return

    # 3. Xác định các cặp (Source ➔ Target) có đủ dữ liệu cho TẤT CẢ các config
    # (Chỉ vẽ những cặp mà tất cả config đều có ít nhất 3 mốc k-shot để vẽ đường)
    valid_pairs = []
    for pair in df_filtered['Pair'].unique():
        df_pair = df_filtered[df_filtered['Pair'] == pair]
        # Đếm số lượng config có mặt trong cặp này
        configs_in_pair = df_pair['Config_Label'].unique()
        if len(configs_in_pair) == len(valid_labels):
            # Kiểm tra xem config nào cũng có >= 3 mốc k-shot
            if all(len(df_pair[df_pair['Config_Label'] == lbl]['Shots_Int'].unique()) >= 3 for lbl in valid_labels):
                valid_pairs.append(pair)

    if not valid_pairs:
        print("⚠️ Không có cặp (Source ➔ Target) nào chứa đủ dữ liệu cho tất cả các config yêu cầu.")
        return

    # 4. Sắp xếp cặp theo Target -> Source để hiển thị đẹp
    valid_pairs.sort(key=lambda x: (x.split(" ➔ ")[1], x.split(" ➔ ")[0]))

    # 5. Tính toán Grid (lưới) hiển thị
    n_pairs = len(valid_pairs)
    n_cols = min(3, n_pairs)  # Tối đa 3 cột
    n_rows = (n_pairs + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4.2 * n_rows + 2.5), sharey=True)
    axes = np.atleast_2d(axes)
    if axes.shape[1] != n_cols:
        axes = axes.T

    # 6. Cấu hình màu sắc và marker
    HIGH_CONTRAST_COLORS = ["#E63946", "#1D3557", "#2A9D8F", "#F4A261", "#8338EC", "#FF006E", "#457B9D", "#E76F51"]
    palette = HIGH_CONTRAST_COLORS[:len(valid_labels)]
    MARKERS = ['o', 's', 'v', 'D', '^', 'P', 'X', '*']

    # Map label -> màu và marker để đồng bộ
    label_color_map = dict(zip(valid_labels, palette))
    label_marker_map = dict(zip(valid_labels, MARKERS[:len(valid_labels)]))

    # 7. Vẽ từng Subplot
    for idx, pair in enumerate(valid_pairs):
        row_idx = idx // n_cols
        col_idx = idx % n_cols
        ax = axes[row_idx, col_idx]

        df_pair = df_filtered[df_filtered['Pair'] == pair]

        # Sử dụng hue='Config_Label' để phân biệt các cấu hình/protocol
        sns.lineplot(
            data=df_pair, x='Shots_Int', y='F1_Mean', hue='Config_Label',
            style='Config_Label', markers=label_marker_map, dashes=False,
            linewidth=2, markersize=7, ax=ax, legend=False,
            palette=label_color_map,
            hue_order=valid_labels,
            style_order=valid_labels
        )

        ax.set_title(f'{pair}', fontsize=11, fontweight='bold', pad=10)

        # Chỉ hiện nhãn trục ở các vị trí cần thiết
        if row_idx == n_rows - 1 or (idx + n_cols >= n_pairs):
            ax.set_xlabel('Số lượng K-Shot', fontsize=9)
        else:
            ax.set_xlabel('')

        if col_idx == 0:
            ax.set_ylabel('Macro F1-Score (%)', fontsize=9)
        else:
            ax.set_ylabel('')

        ax.set_xticks(sorted(df_pair['Shots_Int'].unique()))
        ax.set_ylim(10, 100)
        ax.grid(True, linestyle='--', alpha=0.6)

    # 8. Ẩn các ô trống (nếu số cặp không chia hết cho số cột)
    for idx in range(n_pairs, n_rows * n_cols):
        row_idx = idx // n_cols
        col_idx = idx % n_cols
        axes[row_idx, col_idx].axis('off')

    # 9. Tiêu đề và Legend
    fig.suptitle(f'So sánh F1-Score theo Protocol / Cấu hình', fontsize=18, fontweight='bold', y=0.97)

    custom_lines = [Line2D([0], [0], color=label_color_map[lbl], lw=2, marker=label_marker_map[lbl]) for lbl in
                    valid_labels]

    # Tính số cột cho legend để không bị tràn
    ncol_legend = min(len(valid_labels), 4)

    fig.legend(custom_lines, valid_labels, title='Cấu hình & Protocol',
               loc='upper center', bbox_to_anchor=(0.5, 0.92),
               ncol=ncol_legend, fontsize=11, title_fontsize=12, frameon=True, borderpad=0.6, columnspacing=2.0)

    plt.subplots_adjust(top=0.80, bottom=0.08, left=0.06, right=0.98, wspace=0.18, hspace=0.45)

    if show_plots:
        plt.show()
    else:
        plt.close(fig)
