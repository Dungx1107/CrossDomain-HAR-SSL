"""
===============================================================================
ENGINE: HUẤN LUYỆN SELF-SUPERVISED LEARNING (TS-TCC)
===============================================================================
- Hỗ trợ kiến trúc TS-TCC chuẩn hóa (Temporal & Contextual Contrasting).
- Tích hợp đo đạc độ phức tạp mô hình (Complexity), kiểm tra GPU và ghi log CSV.

Bố cục:
    tstcc_trainer.py   : luồng huấn luyện (file này)
    tstcc_reporting.py : config, CSV/JSON, biểu đồ, complexity, in ấn
===============================================================================
"""

from pathlib import Path
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW

from datasets.contrastive_dataset import ContrastiveDatasetWrapper
from models.ssl.tstcc.ts_tcc_model import TSTCCModel
from models.ssl.tstcc.augmentations import build_augmentation
from models.encoders.builder import build_encoder
from config.methods.tstcc_config import TSTCCConfig
from utils.hardware import print_gpu_status
from engines.pretrain_ssl.tstcc.tstcc_reporting import (
    build_config, save_json, save_training_outputs,
    print_header, log_epoch, print_summary,
)
from utils.checkpoint_paths import ssl_checkpoint_name, ssl_checkpoint_dir, get_output_root

METHOD_NAME = "tstcc"  # checkpoints/ssl_pretrain/tstcc/<dataset>/<backbone>_<tag>/


# =============================================================================
# HELPERS — SETUP
# =============================================================================

def _build_loader(
        data_path, batch_size: int, num_workers: int, device: str, aug_pipeline=None
) -> DataLoader:
    """Tạo DataLoader cho cặp view (weak, strong|fft) của TS-TCC."""
    dataset = ContrastiveDatasetWrapper(data_path, aug_pipeline=aug_pipeline)
    use_workers = num_workers if torch.cuda.is_available() else 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(dataset) >= batch_size,
        num_workers=use_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(use_workers > 0),
    )


def _build_ssl_model(
        model: Optional[nn.Module], backbone_type: str, in_channels: int,
        feature_dim: int, temperature: float, device: str,
        tc_type: str = "transformer"
) -> nn.Module:
    """Dùng model truyền vào, hoặc dựng TSTCCModel mới từ TSTCCConfig."""
    if model is not None:
        return model.to(device)
    return TSTCCModel(
        encoder=build_encoder(backbone_type=backbone_type, in_channels=in_channels),
        in_channels=in_channels,
        feature_dim=feature_dim,
        timesteps=TSTCCConfig.TIMESTEPS,
        lambda1=TSTCCConfig.LAMBDA1,
        lambda2=TSTCCConfig.LAMBDA2,
        temperature=temperature,
        tc_hidden_dim=TSTCCConfig.TC_HIDDEN_DIM,
        tc_depth=TSTCCConfig.TC_DEPTH,
        tc_heads=TSTCCConfig.TC_HEADS,
        tc_mlp_dim=TSTCCConfig.TC_MLP_DIM,
        tc_type=tc_type,
        tc_lstm_layers=TSTCCConfig.TC_LSTM_LAYERS,
        tc_dec_depth=TSTCCConfig.TC_DEC_DEPTH,
        tc_dropout=TSTCCConfig.TC_DROPOUT,
        tc_pos_enc=TSTCCConfig.TC_USE_POS_ENC,
    ).to(device)


# =============================================================================
# HELPERS — TRAIN
# =============================================================================

def _train_one_epoch(
        ssl_model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: str
) -> Dict[str, float]:
    """Chạy 1 epoch, trả về loss/grad-norm trung bình theo batch."""
    ssl_model.train()
    totals = {"loss_total": 0.0, "loss_tc": 0.0, "loss_cc": 0.0, "grad_norm": 0.0}

    for x_w, x_s in loader:
        x_w = x_w.to(device, non_blocking=True)
        x_s = x_s.to(device, non_blocking=True)

        optimizer.zero_grad()
        loss, loss_tc, loss_cc = ssl_model(x_w, x_s)
        loss.backward()
        gnorm = nn.utils.clip_grad_norm_(
            ssl_model.parameters(), max_norm=TSTCCConfig.GRAD_CLIP_MAX_NORM
        )
        optimizer.step()

        totals["loss_total"] += loss.item()
        totals["loss_tc"] += loss_tc.item()
        totals["loss_cc"] += loss_cc.item()
        totals["grad_norm"] += gnorm.item()

    n = len(loader)
    return {k: v / n for k, v in totals.items()}


# =============================================================================
# MAIN
# =============================================================================

def train_tstcc_encoder(
        data_path: Union[str, Path],
        dataset_name: str,
        backbone_type: str = "standard",
        model: Optional[nn.Module] = None,
        in_channels: int = 6,
        feature_dim: int = 128,
        batch_size: int = 64,
        learning_rate: float = 3e-4,
        weight_decay: float = 3e-4,
        epochs: int = 60,
        temperature: float = 0.2,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        measure_complexity: bool = True,
        seq_len: int = 128,
        num_workers: int = 2,
        tag: str = "",
        tc_type: str = TSTCCConfig.TC_TYPE,
        aug_mode: str = "original",
        fft_max_seg: int = TSTCCConfig.FFT_MAX_SEG,
        fft_alpha: float = TSTCCConfig.FFT_ALPHA,
) -> None:
    # ---- Đường dẫn: checkpoints/ssl_pretrain/tstcc/<dataset>/<backbone>_<tag>/ ----
    target_dir = ssl_checkpoint_dir(get_output_root(), METHOD_NAME, dataset_name, backbone_type, tag=tag)
    target_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = ssl_checkpoint_name(METHOD_NAME, backbone_type, dataset_name)
    checkpoint_path = target_dir / checkpoint_name

    # ---- 1. Dữ liệu + 2. Model ----
    aug_pipeline = build_augmentation(
        aug_mode, max_seg=fft_max_seg, alpha=fft_alpha,
        scale_loc=TSTCCConfig.FFT_SCALE_LOC, scale_sigma=TSTCCConfig.FFT_SCALE_SIGMA,
        jitter_ratio=TSTCCConfig.WEAK_JITTER_SIGMA,
    )
    loader = _build_loader(data_path, batch_size, num_workers, device, aug_pipeline)
    total_samples = len(loader.dataset)
    ssl_model = _build_ssl_model(
        model, backbone_type, in_channels, feature_dim, temperature, device, tc_type
    )

    # ---- 3. Config + 4. Optimizer ----
    save_json(
        build_config(
            data_path=data_path, total_samples=total_samples, in_channels=in_channels,
            seq_len=seq_len, backbone_type=backbone_type, feature_dim=feature_dim,
            temperature=temperature, batch_size=batch_size, learning_rate=learning_rate,
            weight_decay=weight_decay, epochs=epochs, num_workers=num_workers,
            target_dir=target_dir, checkpoint_name=checkpoint_name,
            device=device,
            extra={"aug_mode": aug_mode, "fft_max_seg": fft_max_seg, "fft_alpha": fft_alpha,
                   "tc_type": tc_type},
        ),
        target_dir / "config.json",
    )
    save_json(
        {"tc_type": tc_type, "timesteps": TSTCCConfig.TIMESTEPS,
         "tc_hidden_dim": TSTCCConfig.TC_HIDDEN_DIM, "tc_lstm_layers": TSTCCConfig.TC_LSTM_LAYERS,
         "tc_depth": TSTCCConfig.TC_DEPTH, "tc_heads": TSTCCConfig.TC_HEADS,
         "tc_mlp_dim": TSTCCConfig.TC_MLP_DIM, "tc_dec_depth": TSTCCConfig.TC_DEC_DEPTH,
         "tc_dropout": TSTCCConfig.TC_DROPOUT, "tc_pos_enc": TSTCCConfig.TC_USE_POS_ENC},
        target_dir / "tc_config.json",
    )
    optimizer = AdamW(ssl_model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # ---- 5. Vòng lặp huấn luyện (lưu encoder có loss thấp nhất) ----
    print_header(dataset_name, data_path, target_dir, backbone_type, epochs, batch_size)
    best_loss = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        metrics = _train_one_epoch(ssl_model, loader, optimizer, device)
        history.append({"epoch": epoch, **metrics})

        if metrics["loss_total"] < best_loss:
            best_loss = metrics["loss_total"]
            torch.save(ssl_model.encoder.state_dict(), checkpoint_path)

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            log_epoch(epoch, epochs, metrics, best_loss)
            print_gpu_status()

    # ---- 6. Lưu kết quả + 7. Tóm tắt ----
    save_training_outputs(
        history, target_dir, checkpoint_path, backbone_type, dataset_name,
        in_channels, seq_len, device, measure_complexity,
    )
    print_summary(checkpoint_path, best_loss, total_samples)