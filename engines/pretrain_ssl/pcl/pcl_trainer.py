"""
===============================================================================
MODULE: PCL TRAINER — VÒNG HUẤN LUYỆN E-STEP / M-STEP
===============================================================================
PHÂN CÔNG (đối chiếu bố cục SwAV: model / loss / trainer / reporting)
    models/ssl/pcl/pcl_model.py     encoder + momentum encoder + queue -> (q, k)
    models/ssl/pcl/clustering.py    E-step: k-means + nồng độ φ
    losses/pcl_loss.py              ProtoNCE
    pcl_trainer.py (file này)       KHI NÀO chạy E-step / M-step, lịch LR, chọn checkpoint, log
    pcl_reporting.py                ghi file + in log

THỨ TỰ MỖI EPOCH  (Algorithm 1 của bài báo)
    (1) đặt learning rate theo epoch
    (2) E-step  (chỉ sau warm-up): momentum encoder (eval) trích embedding TOÀN BỘ mẫu gốc
                -> k-means cho từng K_m -> centroid + nhãn cụm + φ
    (3) M-step  : với mỗi batch (view_q, view_k, idx)
                  q, k = model(view_q, view_k)         (cập nhật EMA rồi tính key)
                  loss = ProtoNCE(q, k, queue, centroid, nhãn cụm[idx], φ)
                  backward -> optimizer.step() -> enqueue(k)
    Trong INSTANCE_WARMUP_EPOCHS epoch đầu: bỏ E-step, loss chỉ gồm InfoNCE.

KHÁC BẢN GỐC (CÓ CHỦ Ý, phù hợp dữ liệu HAR nhỏ)
    - AdamW + lịch LR theo epoch (như trainer SwAV) thay SGD 0.03.
    - k-means bằng PyTorch thay faiss; K_m suy từ kích thước cụm trung bình (CLUSTER_SIZES) theo N.
    - Cặp view (weak, strong) lấy từ TS_TCC_Augmentation.
    - Lưu encoder ở EPOCH CUỐI: cụm đổi mỗi epoch nên loss giữa các epoch không so sánh được
      -> không chọn "best theo loss" như SwAV.
    - Nhãn thật (nếu file .pt có) CHỈ dùng để tính NMI theo dõi, không tham gia huấn luyện.
===============================================================================
"""

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from sklearn.metrics import normalized_mutual_info_score
from torch.optim import AdamW
from torch.utils.data import DataLoader

from config.methods.pcl_config import PCLConfig
from datasets.pcl_dataset import PCLDatasetWrapper
from losses.pcl_loss import ProtoNCELoss
from models.encoders.builder import build_encoder
from models.ssl.pcl.clustering import ClusterResult, cluster_stats, run_kmeans
from models.ssl.pcl.pcl_model import PCLModel
from engines.pretrain_ssl.pcl import pcl_reporting as rep
from utils.reproducibility import seed_everything, dataloader_seed_kwargs
from utils.checkpoint_paths import SSL_ENCODER_NAME, ssl_checkpoint_dir, get_output_root
from utils.hardware import print_gpu_status

METHOD_NAME = "pcl"  # checkpoints/ssl_pretrain/pcl/<dataset>/<backbone>_<tag>/
MIN_LR = 1e-6


# =============================================================================
# 1. TIỆN ÍCH
# =============================================================================
def _sync(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _lr_at_epoch(epoch: int, total_epochs: int, base_lr: float, warmup_epochs: int, min_lr: float = MIN_LR) -> float:
    """LR của epoch `epoch` (đếm từ 1): tăng tuyến tính trong warmup rồi giảm cosine về min_lr."""
    if epoch <= warmup_epochs:
        return base_lr * epoch / max(1, warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _resolve_num_clusters(n: int, override: Optional[Sequence[int]]) -> List[int]:
    """K_m: dùng giá trị người dùng đặt, hoặc round(N / cỡ cụm) theo CLUSTER_SIZES (khử trùng, tăng dần)."""
    if override:
        ks = [int(k) for k in override]
    else:
        ks = [round(n / s) for s in PCLConfig.CLUSTER_SIZES]
    ks = [min(max(k, PCLConfig.MIN_CLUSTERS), max(n // 2, PCLConfig.MIN_CLUSTERS)) for k in ks]
    return sorted(set(ks))


def _load_labels(data_path, expected_n: int) -> Optional[np.ndarray]:
    """Nhãn thật (nếu có) CHỈ để tính NMI theo dõi. Không có / lệch kích thước -> None."""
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
# 2. DỰNG CÁC THÀNH PHẦN
# =============================================================================
def _build_loader(dataset: PCLDatasetWrapper, batch_size: int, num_workers: int, device: str, seed: int = 42) -> DataLoader:
    """
    DataLoader trả (x_weak, x_strong, idx).
    [LƯU Ý] drop_last=True (khi dataset >= 1 batch): batch cuối nhỏ làm queue/BN kém ổn định.
    """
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


def _build_model(backbone_type: str, in_channels: int, queue_size: int, device: str) -> PCLModel:
    """[LƯU Ý] FEATURE_DIM phải khớp đầu ra thật của encoder (build_encoder)."""
    return PCLModel(
        encoder=build_encoder(backbone_type=backbone_type, in_channels=in_channels),
        feature_dim=PCLConfig.FEATURE_DIM,
        projection_dim=PCLConfig.PROJECTION_DIM,
        queue_size=queue_size,
        momentum=PCLConfig.MOMENTUM,
    ).to(device)


def _build_optimizer(model: PCLModel, learning_rate: float) -> torch.optim.Optimizer:
    """
    AdamW 2 nhóm (có / không weight decay) — giống trainer SwAV.
    Không weight decay cho bias và norm-layer (tham số 1 chiều). Nhánh momentum có requires_grad=False
    nên tự bị loại.
    """
    decay, no_decay = [], []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 else decay).append(param)
    return AdamW(
        [{"params": decay, "weight_decay": PCLConfig.WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=learning_rate,
    )


# =============================================================================
# 3. E-STEP
# =============================================================================
@torch.no_grad()
def _extract_features(model: PCLModel, samples: torch.Tensor, device: str, batch_size: int = 1024) -> torch.Tensor:
    """
    Embedding L2-chuẩn hóa (N, D) của TOÀN BỘ mẫu gốc từ MOMENTUM encoder, chế độ eval
    (BatchNorm dùng thống kê chạy, không phụ thuộc batch).
    """
    model.eval()
    feats = []
    for start in range(0, samples.shape[0], batch_size):
        xb = samples[start:start + batch_size].to(device, non_blocking=True)
        feats.append(model.momentum_embed(xb))
    model.train()
    return torch.cat(feats, dim=0)


def _e_step(model: PCLModel, samples: torch.Tensor, num_clusters: Sequence[int], device: str, seed: int) -> List[ClusterResult]:
    feats = _extract_features(model, samples, device)
    return run_kmeans(
        feats, num_clusters,
        tau=PCLConfig.TAU, alpha=PCLConfig.ALPHA, n_iters=PCLConfig.KMEANS_ITERS,
        n_init=PCLConfig.KMEANS_N_INIT, seed=seed, clamp_percentiles=PCLConfig.DENSITY_CLAMP_PERCENTILES,
    )


# =============================================================================
# 4. M-STEP: MỘT EPOCH HUẤN LUYỆN
# =============================================================================
def _train_one_epoch(
        model: PCLModel,
        criterion: ProtoNCELoss,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        device: str,
        clusters: Optional[List[ClusterResult]],
) -> Dict[str, float]:
    """
    clusters=None -> pha warm-up (chỉ InfoNCE). Ngược lại ProtoNCE với kết quả E-step của epoch này.
    Trả về trung bình theo batch của loss_total, loss_inst, loss_proto, inst_acc, proto_acc.
    """
    model.train()
    use_proto = clusters is not None
    if use_proto:
        protos = [c.centroids for c in clusters]
        densities = [c.density for c in clusters]
        assignments = [c.assignments for c in clusters]

    keys = ("loss_total", "loss_inst", "loss_proto", "inst_acc", "proto_acc")
    sums = {k: 0.0 for k in keys}
    n_batches = 0

    for x_w, x_s, idx in loader:
        x_w = x_w.to(device, non_blocking=True)
        x_s = x_s.to(device, non_blocking=True)
        x_q, x_k = (x_s, x_w) if PCLConfig.QUERY_VIEW == "strong" else (x_w, x_s)

        optimizer.zero_grad()
        q, k = model(x_q, x_k)  # q có gradient, k (momentum) không

        if use_proto:
            idx_dev = idx.to(device)
            cluster_ids = [a[idx_dev] for a in assignments]
            loss, parts = criterion(q, k, model.queue, protos, cluster_ids, densities)
        else:
            loss, parts = criterion(q, k, model.queue)

        loss.backward()
        optimizer.step()
        model.enqueue(k)  # sau backward: queue đã dùng xong

        sums["loss_total"] += loss.item()
        for name in ("loss_inst", "loss_proto", "inst_acc", "proto_acc"):
            sums[name] += parts[name].item()
        n_batches += 1

    n = max(n_batches, 1)
    return {k: v / n for k, v in sums.items()}


# =============================================================================
# 5. HÀM CHÍNH
# =============================================================================
def train_pcl_encoder(
        data_path: Union[str, Path],
        dataset_name: str,
        backbone_type: str,
        in_channels: int,
        seq_len: int,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        num_workers: int,
        device: str,
        measure_complexity: bool = True,
        tag: str = "",
        num_clusters: Optional[Sequence[int]] = None,
        warmup_epochs: int = PCLConfig.INSTANCE_WARMUP_EPOCHS,
        queue_size: int = PCLConfig.QUEUE_SIZE,
        seed: int = PCLConfig.SEED,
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
    raw_samples = dataset.raw_samples()           # (N, C, T) mẫu gốc cho E-step
    labels = _load_labels(data_path, total_samples)  # chỉ để theo dõi NMI
    loader = _build_loader(dataset, batch_size, num_workers, device, seed=seed)

    ks = _resolve_num_clusters(total_samples, num_clusters)
    queue_size = min(queue_size, total_samples)
    queue_size = max(batch_size, (queue_size // batch_size) * batch_size)

    # ---- Model, loss, optimizer ---------------------------------------------------------
    model = _build_model(backbone_type, in_channels, queue_size, device)
    criterion = ProtoNCELoss(tau=PCLConfig.TAU, mode=PCLConfig.PROTO_MODE).to(device)
    optimizer = _build_optimizer(model, learning_rate)

    rep.print_header(dataset_name, data_path, ckpt_dir, backbone_type, epochs, batch_size,
                     warmup_epochs, ks, queue_size, total_samples, device)
    rep.save_json(
        rep.build_config(
            data_path=data_path, total_samples=total_samples, in_channels=in_channels,
            seq_len=seq_len, backbone_type=backbone_type, batch_size=batch_size,
            learning_rate=learning_rate, epochs=epochs, warmup_epochs=warmup_epochs,
            num_clusters=ks, queue_size=queue_size, num_workers=num_workers,
            ckpt_dir=ckpt_dir, checkpoint_name=checkpoint_name, device=device, seed=seed,
        ),
        ckpt_dir / "manifest.json",
    )
    if epochs <= warmup_epochs:
        print("   ⚠️ epochs <= warmup_epochs: sẽ KHÔNG có pha ProtoNCE (chỉ InfoNCE).")
    if labels is None:
        print("   ℹ️ Không đọc được nhãn từ file dữ liệu -> bỏ qua theo dõi NMI.")

    use_cuda = device.startswith("cuda")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    _sync(device)
    t_start = time.time()
    total_estep_time = 0.0
    history: List[Dict[str, Any]] = []

    # ---- Vòng lặp epoch -----------------------------------------------------------------
    for epoch in range(1, epochs + 1):
        t_epoch = time.time()

        # (1) LR của epoch này, gán cho MỌI nhóm tham số
        lr = _lr_at_epoch(epoch, epochs, learning_rate, PCLConfig.LR_WARMUP_EPOCHS)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # (2) E-step (sau warm-up)
        use_proto = epoch > warmup_epochs
        clusters, stats, estep_time = None, [], 0.0
        if use_proto:
            t_e = time.time()
            clusters = _e_step(model, raw_samples, ks, device, seed=seed + epoch)
            _sync(device)
            estep_time = time.time() - t_e
            total_estep_time += estep_time
            stats = [cluster_stats(c) for c in clusters]

        # (3) M-step
        metrics = _train_one_epoch(model, criterion, loader, optimizer, device, clusters)
        _sync(device)

        row: Dict[str, Any] = {
            "epoch": epoch,
            "phase": "proto" if use_proto else "warmup",
            "lr": lr,
            **metrics,
            "estep_time_sec": estep_time,
            "epoch_time_sec": time.time() - t_epoch,
        }
        for st in stats:
            k = st["num_clusters"]
            row[f"entropy_ratio_K{k}"] = st["entropy_ratio"]
            row[f"size_min_K{k}"] = st["size_min"]
            row[f"size_max_K{k}"] = st["size_max"]
            row[f"num_empty_K{k}"] = st["num_empty"]

        # NMI với nhãn thật: CHỈ để theo dõi chất lượng cụm
        if use_proto and labels is not None and (
                epoch % PCLConfig.MONITOR_EVERY == 0 or epoch == epochs or epoch == warmup_epochs + 1):
            for c in clusters:
                row[f"nmi_K{c.num_clusters}"] = float(
                    normalized_mutual_info_score(labels, c.assignments.cpu().numpy())
                )
        history.append(row)

        if epoch % PCLConfig.LOG_EVERY == 0 or epoch == 1 or epoch == warmup_epochs + 1 or epoch == epochs:
            rep.log_epoch(row, epochs)
            if use_proto:
                rep.print_cluster_stats(epoch, stats)
            print_gpu_status()

    _sync(device)
    total_time = time.time() - t_start
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if use_cuda else None

    # ---- Lưu encoder epoch cuối (chỉ encoder: thứ fine-tune / few-shot cần) -------------------
    torch.save(model.encoder.state_dict(), checkpoint_path)

    rep.save_json(
        {
            "checkpoint_path": str(checkpoint_path),
            "epochs_run": len(history),
            "num_clusters": ks,
            "final_loss_total": history[-1]["loss_total"],
            "final_inst_acc": history[-1]["inst_acc"],
            "final_proto_acc": history[-1]["proto_acc"],
            "total_train_time_sec": round(total_time, 2),
            "total_estep_time_sec": round(total_estep_time, 2),
            "avg_epoch_time_sec": round(total_time / max(len(history), 1), 3),
            "peak_vram_pytorch_mb": round(peak_vram_mb, 1) if peak_vram_mb is not None else None,
        },
        ckpt_dir / "training_summary.json",
    )
    rep.save_training_outputs(
        history, ckpt_dir, checkpoint_path, backbone_type, dataset_name,
        in_channels, seq_len, device, measure_complexity, ks, warmup_epochs,
    )
    rep.print_summary(checkpoint_path, history[-1], total_samples, total_time, total_estep_time, peak_vram_mb)

    del model, criterion, optimizer, loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()