import pandas as pd
import numpy as np
import math


def print_summary_pivot_clean_by_pair(df_or_path):
    """
    In bảng tổng kết F1-Score (Macro) CHIA THEO TỪNG CẶP CHUYỂN GIAO (Source ➔ Target).
    Chỉ lấy các backbone có chứa chữ 'clean'.
    Sắp xếp Shots tăng dần. Đánh dấu * vào kết quả tốt nhất mỗi hàng.
    Tên cột (Backbone) tự động tách thành 3 dòng dựa trên cụm 'clean_train'.
    """
    # 1. Đọc dữ liệu
    if isinstance(df_or_path, str):
        df = pd.read_csv(df_or_path)
    elif isinstance(df_or_path, pd.DataFrame):
        df = df_or_path.copy()
    else:
        raise TypeError("❌ df_or_path phải là DataFrame hoặc đường dẫn file CSV.")

    # 2. Lọc dữ liệu hợp lệ
    if 'F1_Mean' not in df.columns:
        print("⚠️ DataFrame không có cột 'F1_Mean'.")
        return None
    df_pivot = df[df['F1_Mean'] > 0]

    # 3. Lọc chỉ backbone có chữ 'clean'
    df_pivot = df_pivot[df_pivot['Backbone'].str.contains('clean', case=False, na=False)]

    if df_pivot.empty:
        print("⚠️ Không có dữ liệu F1 hợp lệ (>0) cho các backbone chứa chữ 'clean'.")
        return None

    # 4. Tạo cột Pair (Source ➔ Target) và Shots_Int
    df_pivot['Pair'] = df_pivot['Source'] + " ➔ " + df_pivot['Target']
    df_pivot['Shots_Int'] = df_pivot['Shots'].astype(str).str.extract(r'(\d+)').astype(int)

    # 5. Lấy danh sách các cặp chuyển giao
    unique_pairs = sorted(df_pivot['Pair'].unique())

    print("\n" + "=" * 100)
    print("📊 BẢNG TỔNG KẾT: TRUNG BÌNH F1-SCORE (MACRO) - CHIA THEO TỪNG CẶP CHUYỂN GIAO")
    print("=" * 100)

    # 6. Duyệt qua từng cặp chuyển giao
    for pair in unique_pairs:
        print(f"\n\n{'=' * 100}")
        print(f"🌐 CẶP CHUYỂN GIAO: {pair.upper()}")
        print(f"{'=' * 100}")

        df_pair = df_pivot[df_pivot['Pair'] == pair]

        # Tính trung bình
        summary = df_pair.groupby(['Shots_Int', 'Shots', 'Protocol', 'Method', 'Backbone']).agg(
            Avg_F1_Mean=('F1_Mean', 'mean'),
            Avg_F1_Std=('F1_Std', 'mean')
        ).reset_index()

        # Format "Mean ± Std"
        summary['F1_Report'] = summary.apply(
            lambda r: f"{r['Avg_F1_Mean']:.2f} ± {r['Avg_F1_Std']:.2f}", axis=1
        )

        # Duyệt từng Protocol
        protocols = sorted(summary['Protocol'].unique())
        for protocol in protocols:
            print(f"\n{'#' * 80}")
            print(f"🔹 PROTOCOL: {protocol.upper()}")
            print(f"{'#' * 80}")

            df_proto = summary[summary['Protocol'] == protocol]

            # Duyệt từng Method
            for method in sorted(df_proto['Method'].unique()):
                df_method = df_proto[df_proto['Method'] == method]

                pivot_method = df_method.pivot_table(
                    values='F1_Report',
                    index='Shots',
                    columns='Backbone',
                    aggfunc='first'
                )

                # Sắp xếp lại index theo Shots_Int tăng dần
                shot_order = df_method.drop_duplicates('Shots').sort_values('Shots_Int')[['Shots', 'Shots_Int']]
                pivot_method = pivot_method.reindex(shot_order['Shots'].tolist())
                pivot_method = pivot_method[sorted(pivot_method.columns)]

                print(f"\n  ┌─── 🔸 METHOD: {method.upper()} " + "─" * (60 - len(method)))
                print(f"  │")

                cols = pivot_method.columns.tolist()
                col_width = 24  # Độ rộng mỗi cột

                # --- TÁCH TÊN CỘT THÀNH 3 DÒNG DỰA VÀO 'clean_train' ---
                col_lines = []
                max_lines = 1

                for col in cols:
                    if "clean_train" in col:
                        parts = col.split("clean_train")
                        line1 = parts[0]
                        line2 = "clean_train"
                        line3 = parts[1].lstrip('_')  # Bỏ dấu gạch dưới ở đầu phần 3 nếu có
                        lines = [line1, line2, line3]
                    else:
                        lines = [col]

                    col_lines.append(lines)
                    max_lines = max(max_lines, len(lines))

                # --- IN HEADER ĐA DÒNG ---
                for i in range(max_lines):
                    row_str = "  │ " + (f"{'Shots':<{col_width}}" if i == 0 else " " * col_width) + " | "
                    for col_idx in range(len(cols)):
                        line_text = col_lines[col_idx][i] if i < len(col_lines[col_idx]) else ""
                        # Thêm dấu gạch dưới nối tiếp cho đẹp nếu cần (tùy chọn)
                        row_str += f"{line_text:<{col_width}} | "
                    print(row_str[:-3])  # Bỏ " | " cuối cùng

                # In dòng kẻ ngang
                print("  │ " + "-" * (len(row_str) - 4))

                # --- IN DỮ LIỆU ---
                for idx, row in pivot_method.iterrows():
                    row_means = []
                    for val in row:
                        if pd.isna(val):
                            row_means.append(-1.0)
                        else:
                            try:
                                mean_val = float(str(val).split("±")[0].strip())
                                row_means.append(mean_val)
                            except:
                                row_means.append(-1.0)

                    max_idx = row_means.index(max(row_means)) if row_means else -1

                    row_str = "  │ " + f"{idx:<{col_width}} | "
                    for i, val in enumerate(row):
                        val_str = str(val)
                        if i == max_idx:
                            val_str += " *"
                        row_str += f"{val_str:<{col_width}} | "

                    print(row_str[:-3])

                print(f"  └" + "─" * (len(row_str) - 2))

    return df_pivot


def print_summary_all(df_or_path):
    """
    In bảng tổng kết F1-Score (Macro) CHIA THEO TỪNG CẶP CHUYỂN GIAO.
    KHÔNG LỌC backbone, in ra TOÀN BỘ dữ liệu có trong file CSV.
    Tự động tách tên cột thành 3 dòng nếu có 'clean_train'.
    """
    # 1. Đọc dữ liệu
    if isinstance(df_or_path, str):
        df = pd.read_csv(df_or_path)
    elif isinstance(df_or_path, pd.DataFrame):
        df = df_or_path.copy()
    else:
        raise TypeError("❌ df_or_path phải là DataFrame hoặc đường dẫn file CSV.")

    # 2. Lọc dữ liệu hợp lệ (F1 > 0)
    if 'F1_Mean' not in df.columns:
        print("⚠️ DataFrame không có cột 'F1_Mean'.")
        return None
    df_pivot = df[df['F1_Mean'] > 0]

    if df_pivot.empty:
        print("⚠️ Không có dữ liệu F1 hợp lệ (>0).")
        return None

    # 3. Tạo cột Pair và Shots_Int
    df_pivot['Pair'] = df_pivot['Source'] + " ➔ " + df_pivot['Target']
    df_pivot['Shots_Int'] = df_pivot['Shots'].astype(str).str.extract(r'(\d+)').astype(int)

    # 4. Lấy danh sách các cặp
    unique_pairs = sorted(df_pivot['Pair'].unique())

    print("\n" + "=" * 120)
    print("📊 BẢNG TỔNG KẾT: TRUNG BÌNH F1-SCORE (MACRO) - CHIA THEO TỪNG CẶP CHUYỂN GIAO")
    print("=" * 120)

    for pair in unique_pairs:
        print(f"\n\n{'=' * 120}")
        print(f"🌐 CẶP CHUYỂN GIAO: {pair.upper()}")
        print(f"{'=' * 120}")

        df_pair = df_pivot[df_pivot['Pair'] == pair]

        # Tính trung bình
        summary = df_pair.groupby(['Shots_Int', 'Shots', 'Protocol', 'Method', 'Backbone']).agg(
            Avg_F1_Mean=('F1_Mean', 'mean'),
            Avg_F1_Std=('F1_Std', 'mean')
        ).reset_index()

        summary['F1_Report'] = summary.apply(
            lambda r: f"{r['Avg_F1_Mean']:.2f} ± {r['Avg_F1_Std']:.2f}", axis=1
        )

        # Duyệt từng Protocol
        protocols = sorted(summary['Protocol'].unique())
        for protocol in protocols:
            print(f"\n{'#' * 100}")
            print(f"🔹 PROTOCOL: {protocol.upper()}")
            print(f"{'#' * 100}")

            df_proto = summary[summary['Protocol'] == protocol]

            # Duyệt từng Method
            for method in sorted(df_proto['Method'].unique()):
                df_method = df_proto[df_proto['Method'] == method]

                pivot_method = df_method.pivot_table(
                    values='F1_Report',
                    index='Shots',
                    columns='Backbone',
                    aggfunc='first'
                )

                # Sắp xếp lại index theo Shots_Int tăng dần
                shot_order = df_method.drop_duplicates('Shots').sort_values('Shots_Int')[['Shots', 'Shots_Int']]
                pivot_method = pivot_method.reindex(shot_order['Shots'].tolist())

                # Sắp xếp cột (Backbone) theo alphabet để dễ nhìn
                pivot_method = pivot_method[sorted(pivot_method.columns)]

                print(f"\n  ┌─── 🔸 METHOD: {method.upper()} " + "─" * (60 - len(method)))
                print(f"  │")

                cols = pivot_method.columns.tolist()
                col_width = 24

                # --- TÁCH TÊN CỘT ĐA DÒNG ---
                col_lines = []
                max_lines = 1
                for col in cols:
                    if "clean_train" in col:
                        parts = col.split("clean_train")
                        line1 = parts[0]
                        line2 = "clean_train"
                        line3 = parts[1].lstrip('_')
                        lines = [line1, line2, line3]
                    else:
                        # Nếu không có clean_train, có thể tên rất dài, ta cắt theo độ rộng col_width
                        n_lines = math.ceil(len(col) / col_width)
                        lines = [col[i * col_width:(i + 1) * col_width] for i in range(n_lines)]

                    col_lines.append(lines)
                    max_lines = max(max_lines, len(lines))

                # --- IN HEADER ---
                for i in range(max_lines):
                    row_str = "  │ " + (f"{'Shots':<{col_width}}" if i == 0 else " " * col_width) + " | "
                    for col_idx in range(len(cols)):
                        line_text = col_lines[col_idx][i] if i < len(col_lines[col_idx]) else ""
                        row_str += f"{line_text:<{col_width}} | "
                    print(row_str[:-3])

                print("  │ " + "-" * (len(row_str) - 4))

                # --- IN DỮ LIỆU ---
                for idx, row in pivot_method.iterrows():
                    row_means = []
                    for val in row:
                        if pd.isna(val):
                            row_means.append(-1.0)
                        else:
                            try:
                                mean_val = float(str(val).split("±")[0].strip())
                                row_means.append(mean_val)
                            except:
                                row_means.append(-1.0)

                    max_idx = row_means.index(max(row_means)) if row_means else -1

                    row_str = "  │ " + f"{idx:<{col_width}} | "
                    for i, val in enumerate(row):
                        val_str = str(val)
                        if i == max_idx:
                            val_str += " *"
                        row_str += f"{val_str:<{col_width}} | "

                    print(row_str[:-3])

                print(f"  └" + "─" * (len(row_str) - 2))

    return df_pivot


import pandas as pd
import math


def print_summary_minimal(df_or_path):
    """
    In bảng tổng kết F1-Score (Macro) tối giản - KHÔNG khung, KHÔNG dấu #.
    Chỉ lọc 2 protocol: full_finetuning, linear_probing.
    Tất cả backbone (kể cả clean và không clean).
    """
    # 1. Đọc dữ liệu
    if isinstance(df_or_path, str):
        df = pd.read_csv(df_or_path)
    elif isinstance(df_or_path, pd.DataFrame):
        df = df_or_path.copy()
    else:
        raise TypeError("❌ df_or_path phải là DataFrame hoặc đường dẫn file CSV.")

    # 2. Lọc dữ liệu hợp lệ
    if 'F1_Mean' not in df.columns:
        print("⚠️ Thiếu cột F1_Mean.")
        return None

    df = df[df['F1_Mean'] > 0]

    # 3. Chỉ lấy 2 protocol cần thiết
    target_protocols = ["full_finetuning", "linear_probing"]
    df = df[df['Protocol'].isin(target_protocols)]

    if df.empty:
        print("⚠️ Không có dữ liệu cho 2 protocol yêu cầu.")
        return None

    # 4. Tạo cột Pair và Shots_Int
    df['Pair'] = df['Source'] + " ➔ " + df['Target']
    df['Shots_Int'] = df['Shots'].astype(str).str.extract(r'(\d+)').astype(int)

    # 5. Duyệt từng cặp
    for pair in sorted(df['Pair'].unique()):
        print(f"\n{'=' * 100}")
        print(f"🌐 CẶP: {pair.upper()}")
        print(f"{'=' * 100}")

        df_pair = df[df['Pair'] == pair]

        # Tính trung bình
        summary = df_pair.groupby(['Shots_Int', 'Shots', 'Protocol', 'Method', 'Backbone']).agg(
            Avg_F1_Mean=('F1_Mean', 'mean'),
            Avg_F1_Std=('F1_Std', 'mean')
        ).reset_index()

        summary['F1_Report'] = summary.apply(
            lambda r: f"{r['Avg_F1_Mean']:.2f} ± {r['Avg_F1_Std']:.2f}", axis=1
        )

        # Duyệt từng protocol
        for protocol in target_protocols:
            df_proto = summary[summary['Protocol'] == protocol]
            if df_proto.empty:
                continue

            print(f"\n🔹 PROTOCOL: {protocol.upper()}")

            # Duyệt từng method
            for method in sorted(df_proto['Method'].unique()):
                df_method = df_proto[df_proto['Method'] == method]

                pivot_method = df_method.pivot_table(
                    values='F1_Report',
                    index='Shots',
                    columns='Backbone',
                    aggfunc='first'
                )

                # Sắp xếp index theo số shot
                shot_order = df_method.drop_duplicates('Shots').sort_values('Shots_Int')[['Shots', 'Shots_Int']]
                pivot_method = pivot_method.reindex(shot_order['Shots'].tolist())
                pivot_method = pivot_method[sorted(pivot_method.columns)]

                print(f"\n  METHOD: {method.upper()}")

                cols = pivot_method.columns.tolist()
                col_width = 24

                # Tách tên cột thành 3 dòng nếu có 'clean_train'
                col_lines = []
                max_lines = 1
                for col in cols:
                    if "clean_train" in col:
                        parts = col.split("clean_train")
                        lines = [parts[0], "clean_train", parts[1].lstrip('_')]
                    else:
                        n_lines = math.ceil(len(col) / col_width)
                        lines = [col[i * col_width:(i + 1) * col_width] for i in range(n_lines)]
                    col_lines.append(lines)
                    max_lines = max(max_lines, len(lines))

                # In header
                for i in range(max_lines):
                    row_str = "    " + (f"{'Shots':<{col_width}}" if i == 0 else " " * col_width) + " | "
                    for col_idx in range(len(cols)):
                        line_text = col_lines[col_idx][i] if i < len(col_lines[col_idx]) else ""
                        row_str += f"{line_text:<{col_width}} | "
                    print(row_str[:-3])

                # Dòng kẻ đơn giản
                print("    " + "-" * (len(row_str) - 4))

                # In dữ liệu
                for idx, row in pivot_method.iterrows():
                    row_means = []
                    for val in row:
                        if pd.isna(val):
                            row_means.append(-1.0)
                        else:
                            try:
                                mean_val = float(str(val).split("±")[0].strip())
                                row_means.append(mean_val)
                            except:
                                row_means.append(-1.0)

                    max_idx = row_means.index(max(row_means)) if row_means else -1

                    row_str = "    " + f"{idx:<{col_width}} | "
                    for i, val in enumerate(row):
                        val_str = str(val)
                        if i == max_idx:
                            val_str += " *"
                        row_str += f"{val_str:<{col_width}} | "

                    print(row_str[:-3])

    return df

if __name__ == '__main__':
    # print_summary_pivot_clean_by_pair("../../outputs_evaluation/aggregated_k_shot_detailed.csv")
    # print_summary_all("../../outputs_evaluation/aggregated_k_shot_detailed.csv")
    print_summary_minimal("../../outputs_evaluation/aggregated_k_shot_detailed.csv")
