"""
confusion_metrics.py
Module tính metrics (precision / recall / f1 / accuracy) từ confusion matrix
trong detailed_all_seeds.json. Dùng chung cho by_target/ và by_method/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from utils.checkpoint_paths import cross_summary_paths


# ---------------------------------------------------------------------------
# Parse config string
# ---------------------------------------------------------------------------
def parse_config_string(cfg: str) -> tuple[str, str]:
    """
    "pcl/standard"           -> ("pcl",   "standard")
    "swav/standard_bs64"     -> ("swav",  "standard_bs64")
    "crosshar/cnn_transformer" -> ("crosshar", "cnn_transformer")
    Nếu không có dấu '/' -> coi cả chuỗi là method, backbone = "".
    """
    if "/" in cfg:
        method, backbone = cfg.split("/", 1)
        return method.strip(), backbone.strip()
    return cfg.strip(), ""


def configs_to_pairs(config_list: Iterable[str]) -> list[tuple[str, str]]:
    return [parse_config_string(c) for c in config_list]


# ---------------------------------------------------------------------------
# Discover folders
# ---------------------------------------------------------------------------
def discover_folders(
        root: str | Path,
        config_pairs: list[tuple[str, str]] | None = None,
        protocols: list[str] | None = None,
) -> list[dict]:
    """
    Quét kết quả canonical và các thư mục historical dưới cross_k_shot.
    Trả về list dict: {method, backbone, source, target, k_shot, protocol, detailed_path}

    config_pairs: nếu None -> auto-discover mọi method/backbone.
    protocols:    nếu None -> auto-discover mọi mode (linear_probing, full_finetuning).
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Root không tồn tại: {root}")

    if protocols is None:
        protocols = ["linear_probing", "full_finetuning"]

    found: list[dict] = []

    for method_dir in sorted(root.iterdir()):
        if not method_dir.is_dir():
            continue
        method = method_dir.name

        for backbone_dir in sorted(method_dir.iterdir()):
            if not backbone_dir.is_dir():
                continue
            backbone = backbone_dir.name

            if config_pairs is not None and (method, backbone) not in config_pairs:
                continue

            for transfer_dir in sorted(backbone_dir.iterdir()):
                if not transfer_dir.is_dir():
                    continue
                transfer = transfer_dir.name
                if "_to_" not in transfer:
                    continue
                source, target = transfer.split("_to_", 1)

                for k_dir in sorted(transfer_dir.iterdir()):
                    if not k_dir.is_dir():
                        continue
                    k_name = k_dir.name  # vd "50_shot"
                    if not k_name.endswith("_shot"):
                        continue
                    try:
                        k_value = int(k_name.replace("_shot", ""))
                    except ValueError:
                        continue

                    for mode_dir in sorted(k_dir.iterdir()):
                        if not mode_dir.is_dir():
                            continue
                        protocol = mode_dir.name
                        if protocol not in protocols:
                            continue

                        detailed = mode_dir / "detailed_all_seeds.json"
                        if not detailed.is_file():
                            continue

                        found.append(
                            dict(
                                method=method,
                                backbone=backbone,
                                source=source,
                                target=target,
                                k_shot=k_value,
                                protocol=protocol,
                                detailed_path=detailed,
                            )
                        )
    for summary, method, variant, backbone, run, pair, shot in cross_summary_paths(root):
        if summary.name != "summary.json":
            continue  # Historical trees are already scanned above.
        protocol_map = {"full_ft": "full_finetuning", "linear_probe": "linear_probing"}
        protocol = protocol_map.get(summary.parent.name, summary.parent.name)
        config = f"{variant}/{backbone}/{run}"
        detailed = summary.parent / "detailed_all_seeds.json"
        if protocol not in protocols or not detailed.is_file():
            continue
        if config_pairs is not None and (method, config) not in config_pairs:
            continue
        source, target = pair.split("_to_", 1)
        found.append(dict(method=method, backbone=config, source=source, target=target,
                          k_shot=int(shot.removesuffix("_shot")), protocol=protocol, detailed_path=detailed))
    return found


# ---------------------------------------------------------------------------
# Load detailed_all_seeds.json
# ---------------------------------------------------------------------------
def load_detailed(path: str | Path) -> dict:
    """
    Trả về:
    {
      "class_names": [...],                # lấy từ keys của per_class_f1 (seed đầu tiên)
      "cm_per_seed": {seed_name: np.ndarray},
      "f1_per_seed": {seed_name: np.ndarray (theo class_names)},
      "acc_per_seed": {seed_name: float (%), },
    }
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not raw:
        raise ValueError(f"File rỗng: {path}")

    first_seed = next(iter(raw.values()))
    class_names = list(first_seed["per_class_f1"].keys())

    cm_per_seed: dict[str, np.ndarray] = {}
    f1_per_seed: dict[str, np.ndarray] = {}
    acc_per_seed: dict[str, float] = {}

    for seed_name, payload in raw.items():
        cm = np.asarray(payload["confusion_matrix"], dtype=np.float64)
        if cm.shape[0] != cm.shape[1]:
            raise ValueError(f"CM không vuông ở {path} / {seed_name}: {cm.shape}")
        if cm.shape[0] != len(class_names):
            raise ValueError(
                f"CM size {cm.shape} != n_class {len(class_names)} ở {path} / {seed_name}"
            )
        cm_per_seed[seed_name] = cm

        f1 = np.asarray(
            [payload["per_class_f1"][c] for c in class_names], dtype=np.float64
        )
        f1_per_seed[seed_name] = f1

        acc_per_seed[seed_name] = float(payload["metrics"]["accuracy"])

    return dict(
        class_names=class_names,
        cm_per_seed=cm_per_seed,
        f1_per_seed=f1_per_seed,
        acc_per_seed=acc_per_seed,
    )


# ---------------------------------------------------------------------------
# Metrics từ 1 CM
# ---------------------------------------------------------------------------
# ... (các phần trên giữ nguyên)

def metrics_from_cm(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=np.float64)
    diag = np.diag(cm)
    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)

    recall = np.where(row_sum > 0, diag / row_sum, 0.0)
    precision = np.where(col_sum > 0, diag / col_sum, 0.0)

    # Sửa cảnh báo chia cho 0: thêm np.where kiểm tra mẫu số > 0
    f1 = np.where(
        (precision + recall) > 0,
        2 * precision * recall / np.where((precision + recall) > 0, precision + recall, 1),
        0.0,
    )

    total = cm.sum()
    accuracy = diag.sum() / total if total > 0 else 0.0

    return dict(
        precision=precision * 100.0,
        recall=recall * 100.0,
        f1=f1 * 100.0,
        accuracy=accuracy * 100.0,
        support=row_sum.astype(int),
    )


# ... (các hàm khác giữ nguyên)


# ---------------------------------------------------------------------------
# Mean metrics qua seed
# ---------------------------------------------------------------------------
def mean_metrics_over_seeds(detailed: dict) -> dict:
    """
    Tính metrics cho từng seed, rồi mean qua seed.
    Trả về dict:
      precision, recall, f1, f1_std : np.ndarray (n_class,)
      accuracy, accuracy_std       : float
      support                      : np.ndarray (n_class,) (mean count)
      f1_from_mean_cm              : np.ndarray (n_class,)  # để cross-check
      n_seeds                      : int
    """
    cm_list = list(detailed["cm_per_seed"].values())
    n_seeds = len(cm_list)

    per_seed_metrics = [metrics_from_cm(cm) for cm in cm_list]

    precision = np.mean([m["precision"] for m in per_seed_metrics], axis=0)
    recall = np.mean([m["recall"] for m in per_seed_metrics], axis=0)
    f1 = np.mean([m["f1"] for m in per_seed_metrics], axis=0)
    f1_std = np.std([m["f1"] for m in per_seed_metrics], axis=0)

    accuracy = float(np.mean([m["accuracy"] for m in per_seed_metrics]))
    accuracy_std = float(np.std([m["accuracy"] for m in per_seed_metrics]))

    support = np.mean([m["support"] for m in per_seed_metrics], axis=0)

    mean_cm = np.mean(cm_list, axis=0)
    metrics_mean_cm = metrics_from_cm(mean_cm)
    f1_from_mean_cm = metrics_mean_cm["f1"]

    return dict(
        precision=precision,
        recall=recall,
        f1=f1,
        f1_std=f1_std,
        accuracy=accuracy,
        accuracy_std=accuracy_std,
        support=support,
        f1_from_mean_cm=f1_from_mean_cm,
        n_seeds=n_seeds,
    )

    # ... (các hàm cũ giữ nguyên)

    # ---------------------------------------------------------------------------
    # HÀM MỚI: Load & Cache toàn bộ dữ liệu 1 lần
    # ---------------------------------------------------------------------------


def load_all_data(root: str | Path) -> dict:
    """
    Quét TOÀN BỘ thư mục, đọc tất cả file detailed_all_seeds.json vào RAM.
    Không lọc config hay protocol ở bước này.
    """
    # Truyền None để discover_folders lấy hết
    folders = discover_folders(root, config_pairs=None, protocols=None)

    if not folders:
        print("[warn] Không tìm thấy folder nào.")
        return {}

    cache = {}
    print(f"[cache] Đang đọc {len(folders)} file kết quả...")

    for f in folders:
        key = f"{f['method']}_{f['backbone']}_{f['source']}_to_{f['target']}_{f['k_shot']}_shot_{f['protocol']}"
        cache[key] = {
            "meta": f,
            "detailed": load_detailed(f["detailed_path"])
        }

    print(f"[cache] Đã load xong {len(cache)} files vào RAM.")
    return cache
