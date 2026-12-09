"""
===============================================================================
SCRIPT: print_f1_by_domain.py
===============================================================================
Đọc aggregated_k_shot_detailed.csv, lọc theo CONFIG_LIST dạng "method/backbone",
in bảng Source (hàng) × Target (cột) cho từng Protocol.
Mỗi ô gộp NHIỀU SHOT thành nhiều dòng nhỏ: "10s: 45.2 ± 3.1", "30s: ...", ...

Cấu trúc CSV:
    Method   = tên thư mục cấp 1 trong cross_k_shot/   (vd: tstcc, pcl)
    Backbone = tên thư mục cấp 2                        (vd: standard, standard_ts3)
    Protocol = tên thư mục protocol                     (vd: linear_probing, full_finetuning)
    Shots    = "10_shot", "100_shot", ...               (string)
    Shots_Int= 10, 100, ...                             (int, đã có sẵn trong CSV)
    Source, Target, F1_Mean, F1_Std, ...

Cách dùng:
    1. Sửa CONFIG_LIST / PROTOCOLS / SHOTS_FILTER ở dưới.
    2. Chạy:  python scripts/05_analysis/print_f1_by_domain.py
===============================================================================
"""


def domain_sort_key(name, DOMAIN_ORDER):
    if name in DOMAIN_ORDER:
        return (0, DOMAIN_ORDER.index(name), name)
    return (1, 0, name)


def build_multi_shot_table(df_slice, rows, cols, shots,DASH):
    """
    Bảng text: hàng = Source, cột = Target.
    Mỗi ô gồm nhiều dòng (mỗi shot 1 dòng): "10s: 45.2 ± 3.1".
    Ô cùng miền (Source == Target) hoặc thiếu dữ liệu = DASH (1 dòng).
    """
    # cell[(row, col)] = dict {shot: "45.2 ± 3.1"}
    cell = {}
    for _, r in df_slice.iterrows():
        key = (r["Source"], r["Target"])
        cell.setdefault(key, {})[int(r["_ShotInt"])] = f"{r['F1_Mean']:.2f} ± {r['F1_Std']:.2f}"

    # Độ rộng cột: max giữa tên cột, DASH, và độ dài dòng "10s: xx.xx ± yy.yy"
    col_widths = {}
    for c in cols:
        width = max(len(c), len(DASH))
        for r in rows:
            entries = cell.get((r, c), {})
            if not entries:
                continue
            for s in shots:
                if s in entries:
                    line = f"{s}s: {entries[s]}"
                    width = max(width, len(line))
        col_widths[c] = width

    row_width = max([len("Source \\ Target")] + [len(r) for r in rows])

    header = "Source \\ Target".ljust(row_width) + "  " + "  ".join(
        c.ljust(col_widths[c]) for c in cols
    )
    sep = "-" * len(header)

    # Mỗi ô cao tối đa len(shots) dòng. Ô cùng miền chỉ 1 dòng (DASH) và để trống các dòng dưới.
    lines = [sep, header, sep]
    for r in rows:
        # Chuẩn bị nội dung từng cột: list các dòng (độ dài = len(shots))
        col_lines = {}
        for c in cols:
            if r == c:
                col_lines[c] = [DASH] + [""] * (len(shots) - 1)
            else:
                entries = cell.get((r, c), {})
                if not entries:
                    col_lines[c] = [DASH] + [""] * (len(shots) - 1)
                else:
                    block = []
                    for s in shots:
                        block.append(f"{s}s: {entries[s]}" if s in entries else "")
                    col_lines[c] = block

        # In từng dòng con
        for i in range(len(shots)):
            left = r if i == 0 else ""
            parts = []
            for c in cols:
                parts.append(col_lines[c][i].ljust(col_widths[c]))
            lines.append(left.ljust(row_width) + "  " + "  ".join(parts))
    lines.append(sep)
    return "\n".join(lines)


def parse_config_list(config_list):
    """Tách 'method/backbone' ở dấu '/' ĐẦU TIÊN."""
    parsed = []
    for item in config_list:
        if "/" not in item:
            print(f"⚠️ Bỏ qua (thiếu '/'): {item}")
            continue
        method, backbone = item.split("/", 1)
        method, backbone = method.strip(), backbone.strip()
        if not method or not backbone:
            print(f"⚠️ Bỏ qua (method hoặc backbone rỗng): {item}")
            continue
        parsed.append((method, backbone, f"{method}/{backbone}"))
    return parsed


