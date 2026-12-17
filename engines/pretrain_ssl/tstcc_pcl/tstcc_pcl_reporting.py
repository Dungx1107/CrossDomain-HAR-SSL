"""
===============================================================================
MODULE: TS-TCC x PCL REPORTING (CONFIG, LOG, BIỂU ĐỒ, COMPLEXITY, TÓM TẮT)
===============================================================================
Mọi thứ liên quan đến GHI / IN kết quả của pretrain hybrid TS-TCC x PCL nằm ở đây,
để tstcc_pcl_trainer.py chỉ giữ luồng: dựng -> (E-step, M-step) mỗi epoch -> lưu.
===============================================================================
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import matplotlib.pyplot as plt

from utils.data_io import data_sha256
from config.methods.tstcc_config import TSTCCConfig
from config.methods.tstcc_pcl_config import TSTCCPCLConfig as Cfg
from models.encoders.builder import build_encoder
from utils.complexity import ComplexityAnalyzer


def save_json(obj: dict, path: Union[str, Path]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def build_config(
        data_path, total_samples, in_channels, seq_len, t_out, t_max, backbone_type,
        batch_size, learning_rate, weight_decay, epochs, warmup_epochs, num_clusters,
        num_workers, ckpt_dir, checkpoint_name, device, seed, timesteps=None,
) -> dict:
    return {
        "data_path": str(data_path),
        "source_train_sha256": data_sha256(data_path),
        "checkpoint_selection": "last_epoch",
        "total_samples": total_samples,
        "in_channels": in_channels,
        "seq_len": seq_len,
        "backbone_type": backbone_type,
        "encoder_seq_len": t_out,
        "t_samples_range": [Cfg.MIN_T, t_max],
        "timesteps": timesteps,
        "normalize_before_tc": True,
        "tc_hidden_dim": TSTCCConfig.TC_HIDDEN_DIM,
        "tc_depth": TSTCCConfig.TC_DEPTH,
        "tc_heads": TSTCCConfig.TC_HEADS,
        "tc_mlp_dim": TSTCCConfig.TC_MLP_DIM,
        "lambda_tc": Cfg.LAMBDA_TC,
        "lambda_cc": Cfg.LAMBDA_CC,
        "lambda_proto": Cfg.LAMBDA_PROTO,
        "cc_temperature": Cfg.CC_TEMPERATURE,
        "proto_tau": Cfg.PROTO_TAU,
        "alpha": Cfg.ALPHA,
        "num_clusters": list(num_clusters),
        "cluster_sizes_cfg": list(Cfg.CLUSTER_SIZES),
        "density_clamp_percentiles": list(Cfg.DENSITY_CLAMP_PERCENTILES),
        "proto_mode": Cfg.PROTO_MODE,
        "proto_negative_limit": Cfg.PROTO_NEGATIVES,
        "kmeans_n_init": Cfg.KMEANS_N_INIT,
        "kmeans_iters": Cfg.KMEANS_ITERS,
        "warmup_epochs": warmup_epochs,
        "grad_clip_max_norm": TSTCCConfig.GRAD_CLIP_MAX_NORM,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "num_workers": num_workers,
        "ckpt_dir": str(ckpt_dir),
        "checkpoint_name": checkpoint_name,
        "device": device,
        "seed": seed,
        "torch_version": torch.__version__,
    }


def save_history_csv(history: List[Dict[str, Any]], path: Union[str, Path]) -> None:
    """Cột = hợp các key của mọi dòng (nmi_K* chỉ có ở vài epoch)."""
    fieldnames: List[str] = []
    for row in history:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        for row in history:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"📊 Đã lưu lịch sử loss tại: {path}")


def plot_history(
        history: List[Dict[str, Any]], save_path: Union[str, Path], title: str,
        num_clusters: Sequence[int], warmup_epochs: int,
) -> None:
    epochs = [h["epoch"] for h in history]
    has_nmi = any(f"nmi_K{k}" in h for h in history for k in num_clusters)
    n_rows = 4 if has_nmi else 3
    fig, axes = plt.subplots(n_rows, 1, figsize=(9, 3.2 * n_rows), sharex=True)

    ax = axes[0]
    ax.plot(epochs, [h["loss_total"] for h in history], label="Total", color="#d62728", linewidth=2.0)
    ax.plot(epochs, [h["loss_tc"] for h in history], label="TC", color="#1f77b4", linestyle="--")
    if Cfg.LAMBDA_CC > 0:
        ax.plot(epochs, [h["loss_cc"] for h in history], label="Instance (NT-Xent)", color="#ff7f0e", linestyle="--")
    ax.plot(epochs, [h["loss_proto"] for h in history], label="Proto", color="#2ca02c", linestyle=":")
    ax.axvline(x=warmup_epochs + 0.5, color="gray", linestyle="-.", alpha=0.7, label="Bắt đầu phân cụm")
    ax.set_title(f"TS-TCC x PCL Pretraining Convergence: {title}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(epochs, [h["proto_acc"] for h in history], label="Prototype acc", color="#2ca02c")
    ax.axvline(x=warmup_epochs + 0.5, color="gray", linestyle="-.", alpha=0.7)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=9)

    ax = axes[2]
    for k in num_clusters:
        xs = [h["epoch"] for h in history if f"entropy_ratio_K{k}" in h]
        ys = [h[f"entropy_ratio_K{k}"] for h in history if f"entropy_ratio_K{k}" in h]
        if xs:
            ax.plot(xs, ys, label=f"K={k}")
    ax.axhline(y=1.0, color="gray", linestyle="-.", alpha=0.6)
    ax.set_ylabel("Entropy cụm / ln K")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=9)

    if has_nmi:
        ax = axes[3]
        for k in num_clusters:
            xs = [h["epoch"] for h in history if f"nmi_K{k}" in h]
            ys = [h[f"nmi_K{k}"] for h in history if f"nmi_K{k}" in h]
            if xs:
                ax.plot(xs, ys, marker="o", label=f"K={k}")
        ax.set_ylabel("NMI với nhãn thật")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=9)

    axes[-1].set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"📈 Đã lưu biểu đồ phân tích tại: {save_path}")


def save_training_outputs(
        history, target_dir, checkpoint_path, backbone_type, dataset_name,
        in_channels, seq_len, device, measure_complexity, num_clusters, warmup_epochs,
) -> None:
    target_dir = Path(target_dir)
    save_history_csv(history, target_dir / "history.csv")
    plot_history(
        history, target_dir / "loss_curve.png",
        title=f"{backbone_type.upper()} on {dataset_name}",
        num_clusters=num_clusters, warmup_epochs=warmup_epochs,
    )
    if measure_complexity:
        complexity_info = ComplexityAnalyzer.measure_from_checkpoint(
            checkpoint_path=checkpoint_path,
            backbone_type=backbone_type,
            in_channels=in_channels,
            input_size=(1, in_channels, seq_len),
            device=device,
            build_fn=build_encoder,
        )
        save_json(complexity_info, target_dir / "complexity.json")
        print(f"📊 Đã lưu độ phức tạp tại: {target_dir / 'complexity.json'}")


# =============================================================================
# CONSOLE
# =============================================================================

def print_header(
        dataset_name, data_path, ckpt_dir, backbone_type, t_out, t_max, epochs, batch_size,
        warmup_epochs, num_clusters, total_samples, device,
) -> None:
    print("=" * 85)
    print(f"🚀 PRETRAIN SSL (TS-TCC x PCL) | Dataset: {dataset_name.upper()} | N = {total_samples:,}")
    print(f"   📂 Nguồn      : {data_path}")
    print(f"   📁 Lưu tại    : {ckpt_dir}")
    print(f"   🧠 Backbone: {backbone_type.upper()} | T_out={t_out} | t ∈ [{Cfg.MIN_T}, {t_max}] | "
          f"Thiết bị: {str(device).upper()}")
    print(f"   ⏱️ Epochs: {epochs} (warm-up TS-TCC: {warmup_epochs}) | Batch: {batch_size}")
    print(f"   🔵 K = {list(num_clusters)} | λ_tc={Cfg.LAMBDA_TC} λ_cc={Cfg.LAMBDA_CC} "
          f"λ_proto={Cfg.LAMBDA_PROTO} | τ_proto={Cfg.PROTO_TAU}")
    print("=" * 85)


def print_cluster_stats(epoch: int, stats: List[Dict[str, float]]) -> None:
    for st in stats:
        print(f"   🧩 [E-step ep{epoch:03d}] K={st['num_clusters']:<4} | "
              f"Entropy/lnK: {st['entropy_ratio']:.3f} | Cỡ cụm: [{st['size_min']}, {st['size_max']}] | "
              f"Rỗng: {st['num_empty']} | φ: [{st['phi_min']:.3f}, {st['phi_max']:.3f}]")


def log_epoch(row: Dict[str, Any], epochs: int) -> None:
    remaining = (epochs - row["epoch"]) * row["epoch_time_sec"] / 60
    line = (
        f"Epoch [{row['epoch']:03d}/{epochs:03d}] ({row['phase']}) | "
        f"Total: {row['loss_total']:.4f} (TC: {row['loss_tc']:.4f}, CC: {row['loss_cc']:.4f}, "
        f"Proto: {row['loss_proto']:.4f}) | ProtoAcc: {row['proto_acc'] * 100:5.1f}% | "
        f"gnorm: {row['grad_norm']:.2f} | {row['epoch_time_sec']:.1f}s/epoch "
        f"(E-step {row['estep_time_sec']:.1f}s, chờ data {row['data_time']:.1f}s) | ETA {remaining:.1f} phút"
    )
    nmis = [f"K{k.split('_K')[1]}={v:.3f}" for k, v in row.items() if k.startswith("nmi_K")]
    if nmis:
        line += " | NMI: " + ", ".join(nmis)
    print(line)


def print_summary(
        checkpoint_path, final_row: Dict[str, Any], total_samples: int,
        total_time_sec: float, estep_time_sec: float, peak_vram_mb: Optional[float],
) -> None:
    print("\n" + "=" * 85)
    print("🎉 HOÀN THÀNH PRETRAIN TS-TCC x PCL")
    print(f"   📁 Checkpoint (encoder epoch cuối): {checkpoint_path}")
    print(f"   📉 Loss cuối : {final_row['loss_total']:.5f} "
          f"(TC {final_row['loss_tc']:.4f}, Proto {final_row['loss_proto']:.4f}, "
          f"ProtoAcc {final_row['proto_acc'] * 100:.1f}%)")
    print(f"   📊 Tổng số mẫu: {total_samples:,}")
    print(f"   ⏱️ Tổng thời gian: {format_duration(total_time_sec)} ({total_time_sec:.1f}s) "
          f"| trong đó E-step: {estep_time_sec:.1f}s")
    if peak_vram_mb is not None:
        print(f"   ⚡ Peak VRAM (PyTorch): {peak_vram_mb:.1f} MB")
    print("=" * 85)