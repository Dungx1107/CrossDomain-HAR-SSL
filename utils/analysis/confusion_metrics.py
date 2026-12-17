"""
confusion_metrics.py
Module tính metrics (precision / recall / f1 / accuracy) từ confusion matrix
trong detailed_all_seeds.json. Dùng chung cho by_target/ và by_method/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable
from warnings import warn

import numpy as np
import pandas as pd

from utils.checkpoint_paths import cross_detailed_paths, normalize_transfer_protocol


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

    modes = {normalize_transfer_protocol(mode) for mode in protocols} if protocols is not None else None
    found = []
    for path, method, variant, backbone, run, pair, shot in cross_detailed_paths(root):
        protocol = normalize_transfer_protocol(path.parent.name)
        if modes is not None and protocol not in modes:
            continue
        legacy = len(path.relative_to(root).parts) == 6
        if not legacy and run == "smoke":
            continue
        # Preserve the method/backbone interface that the notebooks already use.
        config = backbone if legacy else f"{variant}/{backbone}/{run}"
        if config_pairs is not None and (method, config) not in config_pairs:
            continue
        source, target = pair.split("_to_", 1)
        found.append(dict(method=method, backbone=config, encoder_backbone=backbone,
                          variant=variant, eval_run=run, source=source, target=target,
                          k_shot=int(shot.removesuffix("_shot")), protocol=protocol, detailed_path=path))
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
        if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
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

    recall = np.divide(diag, row_sum, out=np.zeros_like(diag), where=row_sum > 0)
    precision = np.divide(diag, col_sum, out=np.zeros_like(diag), where=col_sum > 0)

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


def compare_class_metrics(loaded_data, configs, target, protocol, k_shot=None, *, by_shot=False):
    """Average per-class F1 on common source/shot cases for a target."""
    configs = set(configs)
    cases = {}
    for item in loaded_data.values():
        meta = item["meta"]
        config = f"{meta['method']}/{meta['backbone']}"
        if config not in configs or meta["target"] != target or meta["protocol"] != protocol:
            continue
        if k_shot is not None and meta["k_shot"] != k_shot:
            continue
        key = (meta["source"], meta["k_shot"])
        cases.setdefault(key, {})[config] = item["detailed"]

    matched = {
        key: case for key, case in cases.items()
        if case.keys() == configs and len({
            (frozenset(item["cm_per_seed"]), frozenset(item["class_names"])) for item in case.values()
        }) == 1
    }
    rows = []
    for (_, shot), case in matched.items():
        for config, details in case.items():
            f1 = mean_metrics_over_seeds(details)["f1"]
            rows.extend({"config": config, "class_name": name, "k_shot": shot, "f1": score}
                        for name, score in zip(details["class_names"], f1))
    print(f"{len(matched)}/{len(cases)} cặp nguồn → {target} × shot khớp.")
    frame = pd.DataFrame(rows, columns=["config", "class_name", "k_shot", "f1"])
    keys = ["config", "class_name", "k_shot"] if by_shot else ["config", "class_name"]
    return frame.groupby(keys, as_index=False)["f1"].mean()


def load_all_data(root: str | Path, *, eval_run: str | None = None) -> dict:
    """
    Quét TOÀN BỘ thư mục, đọc tất cả file detailed_all_seeds.json vào RAM.
    Có thể giới hạn theo eval_run; không giới hạn shot hay protocol.
    """
    folders = discover_folders(root)
    if eval_run is not None:
        folders = [folder for folder in folders if folder["eval_run"] == eval_run]

    if not folders:
        print("[warn] Không tìm thấy folder nào.")
        return {}

    cache = {}
    print(f"[cache] Đang đọc {len(folders)} file kết quả...")

    for f in folders:
        key = f"{f['method']}_{f['backbone']}_{f['source']}_to_{f['target']}_{f['k_shot']}_shot_{f['protocol']}"
        if key in cache:
            raise ValueError(f"Trùng kết quả confusion: {f['detailed_path']}")
        try:
            detailed = load_detailed(f["detailed_path"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            warn(f"Bỏ qua {f['detailed_path']}: {exc}", stacklevel=2)
            continue
        cache[key] = {"meta": f, "detailed": detailed}

    print(f"[cache] Đã load xong {len(cache)} files vào RAM.")
    return cache
