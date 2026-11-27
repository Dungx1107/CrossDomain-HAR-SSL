"""
===============================================================================
ENGINE: HUẤN LUYỆN PRETRAIN PHÂN CẤP TUẦN TỰ (CROSSHAR SEQUENTIAL TRAINER)
===============================================================================
- Tự động lấy động feature_dim và feature_length từ encoder backbone.
- Reset best_val_loss khi chuyển từ Stage A (MSM) sang Stage B (Joint 6*MSM + 1*CR).
- Tích hợp đo thời gian pretrain, giám sát GPU (load / VRAM / nhiệt độ), đo complexity.

Bố cục:
    crosshar_sequential_trainer.py : luồng huấn luyện (file này)
    crosshar_reporting.py          : config, CSV/JSON, biểu đồ, complexity, in ấn
===============================================================================
"""

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from config.methods.crosshar_config import CrossHARConfig
from models.encoders.builder import build_encoder
from models.ssl.hybrid.crosshar.crosshar_model import CrossHARPretrainModel
from utils.hardware import print_gpu_status
from utils.checkpoint_paths import ssl_checkpoint_name, ssl_checkpoint_dir, get_output_root
from engines.pretrain_ssl.crosshar.crosshar_reporting import (
    build_config, save_json, save_training_outputs,
    print_header, print_stage_b_banner, log_epoch, print_summary,
)

METHOD_NAME = "crosshar"  # checkpoints/ssl_pretrain/crosshar/<dataset>/<backbone>_<tag>/


# =============================================================================
# HELPERS — SETUP
# =============================================================================

def _sync(device: str) -> None:
    """Đồng bộ CUDA để đo thời gian chính xác."""
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _build_ssl_model(
        backbone_type: str, in_channels: int, seq_len: int,
        mask_ratio: float, temperature: float, device: str,
) -> Tuple[nn.Module, int, int]:
    """Dò feature_dim / feature_length từ backbone rồi dựng CrossHARPretrainModel."""
    temp_encoder = build_encoder(backbone_type=backbone_type, in_channels=in_channels)
    with torch.no_grad():
        dummy_out = temp_encoder(torch.randn(2, in_channels, seq_len))
        feat_dim, feat_len = dummy_out.shape[1], dummy_out.shape[2]
    del temp_encoder

    print(f"🔍 [Pretrain Auto-Config] Backbone: {backbone_type.upper()} -> Output shape: (B, {feat_dim}, {feat_len})")

    model = CrossHARPretrainModel(
        backbone_type=backbone_type,
        in_channels=in_channels,
        feature_dim=feat_dim,
        feature_length=feat_len,
        mask_ratio=mask_ratio,
        temperature=temperature,
    ).to(device)
    return model, feat_dim, feat_len


def _stage_config(epoch: int, warmup_msm_epochs: int) -> Tuple[str, float, float]:
    """Trả về (tên stage, alpha, beta) cho epoch hiện tại."""
    if epoch <= warmup_msm_epochs:
        return "Stage A (MSM Only)", CrossHARConfig.ALPHA, 0.0
    return "Stage B (Joint: 6*MSM + 1*CR)", CrossHARConfig.ALPHA, CrossHARConfig.BETA


# =============================================================================
# HELPERS — TRAIN / EVAL
# =============================================================================

def _train_one_epoch(
        model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
        device: str, alpha: float, beta: float,
) -> Dict[str, float]:
    """Chạy 1 epoch train, trả về loss / grad-norm trung bình theo batch."""
    model.train()
    totals = {"total": 0.0, "m": 0.0, "r": 0.0, "grad_norm": 0.0}
    batches = 0

    for x_raw, x_neg, x_pos in loader:
        x_raw = x_raw.to(device, non_blocking=True)
        x_neg = x_neg.to(device, non_blocking=True)
        x_pos = x_pos.to(device, non_blocking=True)

        optimizer.zero_grad()
        out = model(x_raw, x_neg, x_pos, alpha=alpha, beta=beta)
        out["loss_total"].backward()
        gnorm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=CrossHARConfig.GRAD_CLIP_MAX_NORM)
        optimizer.step()

        totals["total"] += out["loss_total"].item()
        totals["m"] += out["loss_m"].item()
        totals["r"] += out["loss_r"].item()
        totals["grad_norm"] += float(gnorm)
        batches += 1

    n = max(batches, 1)
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def _evaluate(
        model: nn.Module, loader: DataLoader, device: str, alpha: float, beta: float,
) -> Dict[str, float]:
    """Chạy 1 epoch val, trả về loss trung bình theo batch."""
    model.eval()
    totals = {"total": 0.0, "m": 0.0, "r": 0.0}
    batches = 0

    for v_raw, v_neg, v_pos in loader:
        v_raw = v_raw.to(device, non_blocking=True)
        v_neg = v_neg.to(device, non_blocking=True)
        v_pos = v_pos.to(device, non_blocking=True)

        out = model(v_raw, v_neg, v_pos, alpha=alpha, beta=beta)
        totals["total"] += out["loss_total"].item()
        totals["m"] += out["loss_m"].item()
        totals["r"] += out["loss_r"].item()
        batches += 1

    n = max(batches, 1)
    return {k: v / n for k, v in totals.items()}


# =============================================================================
# MAIN
# =============================================================================

def train_crosshar_sequential(
        train_loader: DataLoader,
        val_loader: DataLoader,
        dataset_name: str,
        data_path: Optional[Union[str, Path]] = None,
        backbone_type: str = "cnn_transformer",
        in_channels: int = 6,
        epochs: int = CrossHARConfig.EPOCHS,
        warmup_msm_epochs: int = CrossHARConfig.WARMUP_MSM_EPOCHS,
        learning_rate: float = CrossHARConfig.LEARNING_RATE,
        weight_decay: float = CrossHARConfig.WEIGHT_DECAY,
        mask_ratio: float = CrossHARConfig.MASK_RATIO,
        temperature: float = CrossHARConfig.TEMPERATURE,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        measure_complexity: bool = True,
        seq_len: int = CrossHARConfig.SEQ_LEN,
        tag: str = "",
        extra_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    # ---- Đường dẫn: checkpoints/ssl_pretrain/crosshar/<dataset>/<backbone>_<tag>/ ----
    target_dir = ssl_checkpoint_dir(get_output_root(), METHOD_NAME, dataset_name, backbone_type, tag=tag)
    target_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = ssl_checkpoint_name(METHOD_NAME, backbone_type, dataset_name)
    checkpoint_path = target_dir / checkpoint_name

    # ---- 1. Model (tự dò feature_dim / feature_length) ----
    model, feat_dim, feat_len = _build_ssl_model(
        backbone_type, in_channels, seq_len, mask_ratio, temperature, device
    )
    train_samples = len(train_loader.dataset)
    val_samples = len(val_loader.dataset)

    # ---- 2. Config + 3. Optimizer / Scheduler ----
    save_json(
        build_config(
            data_path=data_path, train_samples=train_samples, val_samples=val_samples,
            in_channels=in_channels, seq_len=seq_len, backbone_type=backbone_type,
            feature_dim=feat_dim, feature_length=feat_len, mask_ratio=mask_ratio,
            temperature=temperature, batch_size=train_loader.batch_size,
            learning_rate=learning_rate, weight_decay=weight_decay, epochs=epochs,
            warmup_msm_epochs=warmup_msm_epochs, target_dir=target_dir,
            checkpoint_name=checkpoint_name, device=device, extra=extra_config,
        ),
        target_dir / "config.json",
    )
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=CrossHARConfig.ETA_MIN)

    # ---- 4. Vòng lặp huấn luyện (lưu encoder có val loss thấp nhất, reset khi sang Stage B) ----
    print_header(
        dataset_name, data_path, target_dir, backbone_type, in_channels,
        epochs, warmup_msm_epochs, train_loader.batch_size, device, train_samples, val_samples,
    )
    best_val_loss = float("inf")
    history = []

    use_cuda = str(device).startswith("cuda")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    _sync(device)
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        stage, alpha, beta = _stage_config(epoch, warmup_msm_epochs)
        if epoch == warmup_msm_epochs + 1:
            print_stage_b_banner()
            best_val_loss = float("inf")

        t_epoch = time.time()
        tr = _train_one_epoch(model, train_loader, optimizer, device, alpha, beta)
        va = _evaluate(model, val_loader, device, alpha, beta)

        scheduler.step()
        curr_lr = optimizer.param_groups[0]["lr"]
        _sync(device)
        epoch_time = time.time() - t_epoch

        rec = {
            "epoch": epoch,
            "stage": stage,
            "train_loss_total": tr["total"],
            "train_loss_m": tr["m"],
            "train_loss_r": tr["r"],
            "val_loss_total": va["total"],
            "val_loss_m": va["m"],
            "val_loss_r": va["r"],
            "lr": curr_lr,
            "grad_norm": tr["grad_norm"],
            "epoch_time_sec": epoch_time,
        }
        history.append(rec)

        eval_criterion = va["m"] if beta == 0.0 else va["total"]
        saved_msg = ""
        if eval_criterion < best_val_loss:
            best_val_loss = eval_criterion
            torch.save(model.encoder.state_dict(), checkpoint_path)
            saved_msg = f" ⭐ [ĐÃ LƯU CHECKPOINT EPOCH {epoch}]"

        if epoch % 5 == 0 or epoch == 1 or epoch == warmup_msm_epochs + 1 or epoch == epochs:
            log_epoch(epoch, epochs, stage, rec, best_val_loss, saved_msg)
            print_gpu_status()

    _sync(device)
    total_time = time.time() - t_start
    avg_epoch_time = total_time / max(len(history), 1)
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else None

    # ---- 5. Lưu kết quả + 6. Tóm tắt ----
    save_json(
        {
            "best_val_loss": best_val_loss,
            "checkpoint_path": str(checkpoint_path),
            "epochs_run": len(history),
            "total_train_time_sec": round(total_time, 2),
            "avg_epoch_time_sec": round(avg_epoch_time, 3),
            "peak_vram_pytorch_mb": round(peak_vram_mb, 1) if peak_vram_mb is not None else None,
        },
        target_dir / "training_summary.json",
    )
    save_training_outputs(
        history, target_dir, checkpoint_path, backbone_type, dataset_name,
        in_channels, seq_len, device, measure_complexity, warmup_msm_epochs,
    )
    print_summary(checkpoint_path, best_val_loss, train_samples, total_time, avg_epoch_time, peak_vram_mb)

    return {
        "best_val_loss": best_val_loss,
        "checkpoint_path": str(checkpoint_path),
        "history": history,
        "total_train_time_sec": total_time,
    }