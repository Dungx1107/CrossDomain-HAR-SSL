"""
===============================================================================
ENGINE: HUẤN LUYỆN SSL LAI TS-TCC x PCL
===============================================================================
Đặt file tại: engines/pretrain_ssl/tstcc_pcl/tstcc_pcl_trainer.py

Bố cục:
    tstcc_pcl_trainer.py   : luồng huấn luyện (file này)
    tstcc_pcl_reporting.py : config.json, CSV, biểu đồ, complexity, in ấn
    (dùng chung) models/ssl/pcl/clustering.py : k-means + φ ; losses/pcl_loss.py : prototype_nce

MỖI EPOCH
    (1) E-step (sau warm-up): model.eval(), context embedding (B, ctx_dim) của TOÀN BỘ mẫu GỐC (không augmentation)
        -> k-means cho từng K_m -> centroid + nhãn cụm + φ.
    (2) M-step: mỗi batch (x_weak, x_strong, idx):  loss = λ_tc·TC + λ_cc·NT-Xent + λ_proto·ProtoNCE(cụm[idx]).
    Warm-up (epoch <= WARMUP_EPOCHS): chưa có cụm -> loss = TS-TCC gốc.

GIỮ GIỐNG tstcc_swav để so sánh công bằng
    AdamW một nhóm (weight_decay 3e-4), LR KHÔNG đổi, clip_grad 2.0, drop_last, kiểm tra encoder trước khi train,
    chỉ tích lũy metric trên GPU (đồng bộ 1 lần cuối epoch), kiểm tra NaN/Inf.

KHÁC tstcc_swav (có chủ ý)
    - Lưu encoder ở EPOCH CUỐI (1 file duy nhất): cụm đổi mỗi epoch nên loss giữa các epoch không so sánh được,
      không chọn "best theo loss". Đường dẫn dùng ssl_checkpoint_dir (hỗ trợ --tag) như TS-TCC / PCL / CrossHAR.
    - Nhãn thật (nếu file .pt có) CHỈ dùng để tính NMI theo dõi, không tham gia huấn luyện.
===============================================================================
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import normalized_mutual_info_score
from torch.optim import AdamW
from torch.utils.data import DataLoader

from config.methods.tstcc_config import TSTCCConfig
from config.methods.tstcc_pcl_config import TSTCCPCLConfig as Cfg
from datasets.pcl_dataset import PCLDatasetWrapper
from models.encoders.builder import build_encoder
from models.ssl.hybrid.tstcc_pcl.tstcc_pcl_model import TSTCCPCLModel
from models.ssl.pcl.clustering import ClusterResult, cluster_stats, run_kmeans
from engines.pretrain_ssl.tstcc_pcl import tstcc_pcl_reporting as rep
from utils.reproducibility import seed_everything, dataloader_seed_kwargs
from utils.checkpoint_paths import SSL_ENCODER_NAME, ssl_checkpoint_dir, get_output_root
from utils.hardware import print_gpu_status

METHOD_NAME = "tstcc_pcl"  # checkpoints/ssl_pretrain/tstcc_pcl/<dataset>/<backbone>_<tag>/


# =============================================================================
# HELPERS — SETUP
# =============================================================================

def _sync(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _build_loader(dataset: PCLDatasetWrapper, batch_size: int, num_workers: int, device: str, seed: int = 42) -> DataLoader:
    """DataLoader trả (x_weak, x_strong, idx). drop_last: BatchNorm / NT-Xent cần batch đầy."""
    use_workers = num_workers if torch.cuda.is_available() else 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(dataset) >= batch_size,
        num_workers=use_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(use_workers > 0),
        **dataloader_seed_kwargs(seed),
    )


def _check_encoder(encoder: nn.Module, in_channels: int, seq_len: int, feature_dim: int, device: str, timesteps: int) -> int:
    """Chạy thử 1 batch giả; trả về độ dài chuỗi sau encoder (T_out). Giống tstcc_swav."""
    encoder.eval()
    with torch.no_grad():
        out = encoder(torch.zeros(2, in_channels, seq_len, device=device))
    if out.dim() != 3 or out.shape[1] != feature_dim:
        raise ValueError(f"TC cần encoder trả (B, {feature_dim}, T); nhận được {tuple(out.shape)}.")
    t_out = out.shape[2]
    if t_out - timesteps <= Cfg.MIN_T:
        raise ValueError(f"T_out={t_out} quá ngắn cho TIMESTEPS={timesteps}, MIN_T={Cfg.MIN_T}.")
    return t_out


def _build_model(backbone_type: str, in_channels: int, feature_dim: int, device: str) -> TSTCCPCLModel:
    return TSTCCPCLModel(
        encoder=build_encoder(backbone_type=backbone_type, in_channels=in_channels),
        in_channels=in_channels,
        feature_dim=feature_dim,
        timesteps=TSTCCConfig.TIMESTEPS,
        tc_hidden_dim=TSTCCConfig.TC_HIDDEN_DIM,
        tc_depth=TSTCCConfig.TC_DEPTH,
        tc_heads=TSTCCConfig.TC_HEADS,
        tc_mlp_dim=TSTCCConfig.TC_MLP_DIM,
        lambda_tc=Cfg.LAMBDA_TC,
        lambda_cc=Cfg.LAMBDA_CC,
        lambda_proto=Cfg.LAMBDA_PROTO,
        proto_mode=Cfg.PROTO_MODE, proto_negatives=Cfg.PROTO_NEGATIVES,
        cc_temperature=Cfg.CC_TEMPERATURE,
        min_t=Cfg.MIN_T,
    ).to(device)


def _resolve_num_clusters(n: int, override: Optional[Sequence[int]]) -> List[int]:
    """K_m: giá trị người dùng đặt, hoặc round(N / cỡ cụm) theo CLUSTER_SIZES (khử trùng, tăng dần)."""
    ks = [int(k) for k in override] if override else [round(n / s) for s in Cfg.CLUSTER_SIZES]
    ks = [min(max(k, Cfg.MIN_CLUSTERS), max(n // 2, Cfg.MIN_CLUSTERS)) for k in ks]
    return sorted(set(ks))


def _load_labels(data_path, expected_n: int) -> Optional[np.ndarray]:
    """Nhãn thật (nếu có) CHỈ để tính NMI theo dõi."""
    try:
        data = torch.load(data_path, map_location="cpu", weights_only=True)
        if isinstance(data, dict) and "labels" in data:
            y = data["labels"].reshape(-1).numpy()
            if len(y) == expected_n:
                return y
    except Exception:
        pass
    return None


# =============================================================================
# E-STEP
# =============================================================================

@torch.no_grad()
def _extract_context(model: TSTCCPCLModel, samples: torch.Tensor, device: str, batch_size: int = 1024) -> torch.Tensor:
    """Context embedding L2-chuẩn hóa (N, ctx_dim) của toàn bộ mẫu GỐC, chế độ eval (BN dùng thống kê chạy)."""
    model.eval()
    feats = []
    for start in range(0, samples.shape[0], batch_size):
        xb = samples[start:start + batch_size].to(device, non_blocking=True)
        feats.append(model.context_embed(xb))
    model.train()
    return torch.cat(feats, dim=0)


def _e_step(model: TSTCCPCLModel, samples: torch.Tensor, num_clusters: Sequence[int],
            device: str, seed: int) -> List[ClusterResult]:
    feats = _extract_context(model, samples, device)
    return run_kmeans(
        feats, num_clusters,
        tau=Cfg.PROTO_TAU, alpha=Cfg.ALPHA, n_iters=Cfg.KMEANS_ITERS,
        n_init=Cfg.KMEANS_N_INIT, seed=seed, clamp_percentiles=Cfg.DENSITY_CLAMP_PERCENTILES,
    )


# =============================================================================
# M-STEP
# =============================================================================

def _train_one_epoch(model: TSTCCPCLModel, loader: DataLoader, optimizer: torch.optim.Optimizer,
                     device: str, clusters: Optional[List[ClusterResult]]) -> Dict[str, float]:
    model.train()
    use_proto = clusters is not None
    if use_proto:
        protos = [c.centroids for c in clusters]
        densities = [c.density for c in clusters]
        assignments = [c.assignments for c in clusters]

    keys = ["loss_total", "loss_tc", "loss_cc", "loss_proto", "proto_acc", "grad_norm"]
    # Mọi metric tích lũy ngay trên GPU, chỉ đồng bộ 1 lần cuối epoch (như tstcc_swav)
    totals = torch.zeros(len(keys), device=device)
    all_finite = torch.ones((), dtype=torch.bool, device=device)

    data_wait = 0.0
    t_prev = time.perf_counter()
    for x_w, x_s, idx in loader:
        data_wait += time.perf_counter() - t_prev

        x_w = x_w.to(device, non_blocking=True)
        x_s = x_s.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_proto:
            idx_dev = idx.to(device, non_blocking=True)
            cluster_ids = [a[idx_dev] for a in assignments]
            loss, loss_tc, loss_cc, loss_proto = model(x_w, x_s, protos, cluster_ids, densities)
        else:
            loss, loss_tc, loss_cc, loss_proto = model(x_w, x_s)
        loss.backward()
        gnorm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=TSTCCConfig.GRAD_CLIP_MAX_NORM)
        optimizer.step()

        totals += torch.stack([
            loss.detach(), loss_tc.detach(), loss_cc.detach(), loss_proto.detach(),
            model.last_stats["proto_acc"], gnorm.detach(),
        ])
        all_finite &= torch.isfinite(loss.detach())
        t_prev = time.perf_counter()

    if not all_finite.item():
        raise RuntimeError("Loss không hữu hạn (NaN/Inf) trong epoch — dừng huấn luyện.")

    n = max(len(loader), 1)
    out = {k: v / n for k, v in zip(keys, totals.tolist())}
    out["data_time"] = data_wait
    return out


# =============================================================================
# MAIN
# =============================================================================

def train_tstcc_pcl_encoder(
        data_path: Union[str, Path],
        dataset_name: str,
        backbone_type: str = "standard",
        in_channels: int = 6,
        feature_dim: int = 128,
        batch_size: int = 64,
        learning_rate: float = 3e-4,
        weight_decay: float = 3e-4,
        epochs: int = 60,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        seq_len: int = 128,
        num_workers: int = 2,
        measure_complexity: bool = True,
        tag: str = "",
        num_clusters: Optional[Sequence[int]] = None,
        warmup_epochs: int = Cfg.WARMUP_EPOCHS,
        seed: int = Cfg.SEED,
) -> None:
    device = str(device)
    ckpt_dir = ssl_checkpoint_dir(get_output_root(), METHOD_NAME, dataset_name, backbone_type, tag=tag)
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_name = SSL_ENCODER_NAME
    checkpoint_path = ckpt_dir / checkpoint_name

    seed_everything(seed)

    # ---- Dữ liệu ---------------------------------------------------------------------
    dataset = PCLDatasetWrapper(data_path)
    total_samples = len(dataset)
    raw_samples = dataset.raw_samples()              # (N, C, T) mẫu gốc cho E-step
    labels = _load_labels(data_path, total_samples)  # chỉ để theo dõi NMI
    loader = _build_loader(dataset, batch_size, num_workers, device, seed=seed)
    ks = _resolve_num_clusters(total_samples, num_clusters)

    # ---- Model ---------------------------------------------------------------------------
    model = _build_model(backbone_type, in_channels, feature_dim, device)
    t_out = _check_encoder(model.encoder, in_channels, seq_len, feature_dim, device, model.timesteps)
    t_max = t_out - model.timesteps - 1
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    rep.print_header(dataset_name, data_path, ckpt_dir, backbone_type, t_out, t_max, epochs, batch_size,
                     warmup_epochs, ks, total_samples, device)
    rep.save_json(
        rep.build_config(
            data_path=data_path, total_samples=total_samples, in_channels=in_channels, seq_len=seq_len,
            t_out=t_out, t_max=t_max, backbone_type=backbone_type, batch_size=batch_size,
            learning_rate=learning_rate, weight_decay=weight_decay, epochs=epochs,
            warmup_epochs=warmup_epochs, num_clusters=ks, num_workers=num_workers,
            ckpt_dir=ckpt_dir, checkpoint_name=checkpoint_name, device=device, seed=seed, timesteps=model.timesteps,
        ),
        ckpt_dir / "manifest.json",
    )
    if epochs <= warmup_epochs:
        print("   ⚠️ epochs <= warmup_epochs: sẽ KHÔNG có pha prototype (chỉ TS-TCC thuần).")
    if labels is None:
        print("   ℹ️ Không đọc được nhãn từ file dữ liệu -> bỏ qua theo dõi NMI.")

    use_cuda = device.startswith("cuda")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    _sync(device)
    t_start = time.perf_counter()
    total_estep_time = 0.0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        t_epoch = time.perf_counter()

        # (1) E-step (sau warm-up)
        use_proto = epoch > warmup_epochs
        clusters, stats, estep_time = None, [], 0.0
        if use_proto:
            t_e = time.perf_counter()
            clusters = _e_step(model, raw_samples, ks, device, seed=seed + epoch)
            _sync(device)
            estep_time = time.perf_counter() - t_e
            total_estep_time += estep_time
            stats = [cluster_stats(c) for c in clusters]

        # (2) M-step (đã sync cuối epoch)
        metrics = _train_one_epoch(model, loader, optimizer, device, clusters)

        row: Dict[str, Any] = {
            "epoch": epoch,
            "phase": "proto" if use_proto else "warmup",
            **metrics,
            "estep_time_sec": estep_time,
            "epoch_time_sec": time.perf_counter() - t_epoch,
        }
        for st in stats:
            k = st["num_clusters"]
            row[f"entropy_ratio_K{k}"] = st["entropy_ratio"]
            row[f"size_min_K{k}"] = st["size_min"]
            row[f"size_max_K{k}"] = st["size_max"]
            row[f"num_empty_K{k}"] = st["num_empty"]

        # NMI với nhãn thật: CHỈ để theo dõi chất lượng cụm
        if use_proto and labels is not None and (
                epoch % Cfg.MONITOR_EVERY == 0 or epoch == epochs or epoch == warmup_epochs + 1):
            for c in clusters:
                row[f"nmi_K{c.num_clusters}"] = float(
                    normalized_mutual_info_score(labels, c.assignments.cpu().numpy())
                )
        history.append(row)

        if epoch % Cfg.LOG_EVERY == 0 or epoch == 1 or epoch == warmup_epochs + 1 or epoch == epochs:
            rep.log_epoch(row, epochs)
            if use_proto:
                rep.print_cluster_stats(epoch, stats)
            print_gpu_status()

    _sync(device)
    total_time = time.perf_counter() - t_start
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else None

    # ---- Lưu encoder epoch cuối (chỉ encoder: thứ fine-tune / few-shot cần) -------------------
    torch.save(model.encoder.state_dict(), checkpoint_path)

    rep.save_json(
        {
            "checkpoint_path": str(checkpoint_path),
            "epochs_run": len(history),
            "num_clusters": ks,
            "final_loss_total": history[-1]["loss_total"],
            "final_loss_tc": history[-1]["loss_tc"],
            "final_loss_proto": history[-1]["loss_proto"],
            "final_proto_acc": history[-1]["proto_acc"],
            "total_train_time_sec": round(total_time, 2),
            "total_estep_time_sec": round(total_estep_time, 2),
            "avg_epoch_time_sec": round(total_time / max(len(history), 1), 3),
            "avg_data_wait_sec_per_epoch": round(sum(h["data_time"] for h in history) / max(len(history), 1), 2),
            "peak_vram_pytorch_mb": round(peak_vram_mb, 1) if peak_vram_mb is not None else None,
        },
        ckpt_dir / "pretrain_summary.json",
    )
    rep.save_training_outputs(
        history, ckpt_dir, checkpoint_path, backbone_type, dataset_name,
        in_channels, seq_len, device, measure_complexity, ks, warmup_epochs,
    )
    rep.print_summary(checkpoint_path, history[-1], total_samples, total_time, total_estep_time, peak_vram_mb)

    del model, optimizer, loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()