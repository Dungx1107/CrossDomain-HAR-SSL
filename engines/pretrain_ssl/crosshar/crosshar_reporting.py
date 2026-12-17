"""
===============================================================================
MODULE: CROSSHAR REPORTING (CONFIG, LOG, BIỂU ĐỒ, COMPLEXITY, TÓM TẮT)
===============================================================================
Mọi thứ liên quan đến GHI / IN kết quả của quá trình pretrain CrossHAR nằm ở đây,
để `crosshar_sequential_trainer.py` chỉ giữ luồng: khởi tạo -> huấn luyện -> lưu best.
===============================================================================
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

from utils.data_io import data_sha256
from config.methods.crosshar_config import CrossHARConfig
from models.encoders.builder import build_encoder
from utils.complexity import ComplexityAnalyzer
from utils.plotting import PlottingUtils


# =============================================================================
# CONFIG / FILE
# =============================================================================

def save_json(obj: dict, path: Union[str, Path]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def format_duration(seconds: float) -> str:
    """Giây -> 'HH:MM:SS'."""
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def build_config(
        data_path, train_samples, val_samples, in_channels, seq_len, backbone_type,
        feature_dim, feature_length, mask_ratio, temperature, batch_size,
        learning_rate, weight_decay, epochs, warmup_msm_epochs,
        target_dir, checkpoint_name, device,
        extra: Optional[Dict[str, Any]] = None,
) -> dict:
    """Tạo dict config đầy đủ để tái lập + audit."""
    cfg = {
        "data_path": str(data_path) if data_path is not None else None,
        "source_train_sha256": data_sha256(data_path) if data_path is not None else None,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "in_channels": in_channels,
        "seq_len": seq_len,
        "backbone_type": backbone_type,
        "feature_dim": feature_dim,
        "feature_length": feature_length,
        "mask_ratio": mask_ratio,
        "temperature": temperature,
        "implementation_version": "shared_masked_views_v2",
        "input_normalization": "channel_instance_norm",
        "alpha_stage_a": 1.0,
        "reconstruction_head": "linear_gelu_layernorm_linear",
        "contrastive_head": "context_token_transformer",
        "masked_views_shared_between_losses": True,
        "mask_replacement": "per_view_sample_bernoulli_zero_or_keep",
        "mask_prob": CrossHARConfig.MASK_PROB,
        "replace_prob": CrossHARConfig.REPLACE_PROB,
        "online_augmentations": True,
        "strong_view_jitter_sigma": 0.01,
        "strong_view_max_segments": 8,
        "alpha": CrossHARConfig.ALPHA,
        "beta_stage_b": CrossHARConfig.BETA,
        "grad_clip_max_norm": CrossHARConfig.GRAD_CLIP_MAX_NORM,
        "eta_min": CrossHARConfig.ETA_MIN,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "warmup_msm_epochs": warmup_msm_epochs,
        "target_dir": str(target_dir),
        "checkpoint_name": checkpoint_name,
        "device": device,
        "torch_version": torch.__version__,
    }
    if extra:
        cfg.update(extra)
    return cfg


def save_history_csv(history: List[Dict[str, Any]], path: Union[str, Path]) -> None:
    with open(path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "stage",
            "train_total", "train_lm", "train_lr",
            "val_total", "val_lm", "val_lr",
            "lr", "grad_norm", "epoch_time_sec",
        ])
        for r in history:
            writer.writerow([
                r["epoch"], r["stage"],
                f"{r['train_loss_total']:.5f}", f"{r['train_loss_m']:.5f}", f"{r['train_loss_r']:.5f}",
                f"{r['val_loss_total']:.5f}", f"{r['val_loss_m']:.5f}", f"{r['val_loss_r']:.5f}",
                f"{r['lr']:.3e}", f"{r['grad_norm']:.4f}", f"{r['epoch_time_sec']:.2f}",
            ])
    print(f"📊 Đã lưu lịch sử loss tại: {path}")


def save_training_outputs(
        history: List[Dict[str, Any]],
        target_dir: Union[str, Path],
        checkpoint_path: Union[str, Path],
        backbone_type: str,
        dataset_name: str,
        in_channels: int,
        seq_len: int,
        device: str,
        measure_complexity: bool,
        warmup_msm_epochs: int,
) -> None:
    """Sau khi train xong: lưu CSV loss, vẽ đường cong loss, đo độ phức tạp encoder."""
    target_dir = Path(target_dir)

    save_history_csv(history, target_dir / "history.csv")
    PlottingUtils.plot_crosshar_loss_history(
        history, target_dir / "pretrain_loss_curve.png",
        title=f"{backbone_type.upper()} on {dataset_name}",
        warmup_msm_epochs=warmup_msm_epochs,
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
        dataset_name, data_path, target_dir, backbone_type, in_channels,
        epochs, warmup_msm_epochs, batch_size, device, train_samples, val_samples,
) -> None:
    print("=" * 85)
    print(f"🚀 PRETRAIN SSL (CROSSHAR - SEQUENTIAL UPDATING) | Dataset: {dataset_name.upper()}")
    if data_path is not None:
        print(f"   📂 Nguồn      : {data_path}")
    print(f"   📁 Lưu tại    : {target_dir}")
    print(f"   🧠 Backbone: {backbone_type.upper()} | Kênh: {in_channels} | Thiết bị: {str(device).upper()}")
    print(f"   ⏱️ Tổng: {epochs} epochs (Stage A - Chỉ MSM: {warmup_msm_epochs} | "
          f"Stage B: {max(epochs - warmup_msm_epochs, 0)}) | Batch: {batch_size}")
    print(f"   📊 Train: {train_samples:,} mẫu | Val: {val_samples:,} mẫu")
    print("=" * 85)


def print_stage_b_banner() -> None:
    print("\n" + "#" * 80)
    print("🔄 BƯỚC SANG GIAI ĐOẠN B (JOINT: 6*MSM + 1*CR) -> RESET BEST VAL LOSS")
    print("#" * 80)


def log_epoch(
        epoch: int, epochs: int, stage: str, rec: Dict[str, Any],
        best_loss: float, saved_msg: str = "",
) -> None:
    print(
        f"Epoch [{epoch:02d}/{epochs:02d}] ({stage}) | "
        f"Train: {rec['train_loss_total']:.4f} (Lm: {rec['train_loss_m']:.4f}, Lr: {rec['train_loss_r']:.4f}) | "
        f"Val: {rec['val_loss_total']:.4f} (Lm: {rec['val_loss_m']:.4f}, Lr: {rec['val_loss_r']:.4f}) | "
        f"Best: {best_loss:.4f} | {rec['epoch_time_sec']:.1f}s{saved_msg}"
    )


def print_summary(
        checkpoint_path, best_val_loss: float, train_samples: int,
        total_time_sec: float, avg_epoch_time_sec: float,
        peak_vram_mb: Optional[float] = None,
) -> None:
    print("\n" + "=" * 85)
    print("🎉 HOÀN THÀNH PRETRAIN CROSSHAR")
    print(f"   📁 Checkpoint        : {checkpoint_path}")
    print(f"   📉 Best Val Loss     : {best_val_loss:.5f} (tính trong giai đoạn cuối)")
    print(f"   📊 Số mẫu train      : {train_samples:,}")
    print(f"   ⏱️ Tổng thời gian    : {format_duration(total_time_sec)} ({total_time_sec:.1f}s)")
    print(f"   ⏱️ TB mỗi epoch      : {avg_epoch_time_sec:.2f}s")
    if peak_vram_mb is not None:
        print(f"   ⚡ Peak VRAM (PyTorch): {peak_vram_mb:.1f} MB")
    print("=" * 85)
