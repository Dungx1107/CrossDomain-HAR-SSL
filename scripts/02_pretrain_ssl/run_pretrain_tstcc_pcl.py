"""
===============================================================================
SCRIPT: PRETRAIN HYBRID TS-TCC x PCL ENCODER
===============================================================================
Đặt file tại: scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py

Checkpoint theo quy ước run_few_shot.py đọc (method = "tstcc_pcl"):
    checkpoints/ssl_pretrain/tstcc_pcl/<dataset>/<backbone>[_<tag>]/
        tstcc_pcl_<backbone>_encoder_pretrained_<dataset>.pt      (encoder ở epoch cuối)
        config.json, training_log.csv, loss_curve.png, pretrain_summary.json, complexity.json
===============================================================================
"""

import argparse
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.datasets.registry import DATASETS
from config.datasets.base_dataset_config import BaseDatasetConfig
from config.methods.tstcc_pcl_config import TSTCCPCLConfig as Cfg
from engines.pretrain_ssl.tstcc_pcl.tstcc_pcl_trainer import train_tstcc_pcl_encoder
from engines.pretrain_ssl.tstcc_pcl.tstcc_pcl_reporting import format_duration

# ================== ARGUMENT PARSER ==================
parser = argparse.ArgumentParser(description="Pretrain hybrid TS-TCC x PCL trên HAR datasets")
parser.add_argument("--backbone", type=str, default="standard",
                    choices=["tstcc", "standard", "cnn_transformer", "vit_1d", "cnn_lstm", "cnn_lstm_il", "tstcc_lstm"])
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--weight_decay", type=float, default=3e-4)
parser.add_argument("--datasets", nargs="+",
                    default=["uci_har", "motion_sense", "hhar_phone", "hhar_watch"])
parser.add_argument("--num_workers", type=int, default=2,
                    help="Tăng lên (4-8) nếu log cho thấy 'chờ data' chiếm phần lớn thời gian epoch")
parser.add_argument("--tag", type=str, default="",
                    help="Tag phụ để phân biệt lần chạy / ablation (vd 'bs64_ep60', 'lcc0'). Rỗng = không tag.")
parser.add_argument("--seed", type=int, default=Cfg.SEED)
parser.add_argument("--no_complexity", action="store_true", help="Bỏ qua đo params/MACs/latency của encoder")

# --- Ghi đè config cho ablation (mặc định lấy từ TSTCCPCLConfig) ---
parser.add_argument("--num_clusters", nargs="+", type=int, default=None,
                    help="Đặt K cố định cho các mức (vd 50 100 200). Mặc định: suy từ N và CLUSTER_SIZES.")
parser.add_argument("--lambda_cc", type=float, default=None, help="0 = bỏ số hạng instance NT-Xent (ablation)")
parser.add_argument("--lambda_proto", type=float, default=None)
parser.add_argument("--min_t", type=int, default=None)
parser.add_argument("--warmup_epochs", type=int, default=None, help="Số epoch đầu chưa phân cụm (= TS-TCC thuần)")
args = parser.parse_args()

for attr, val in [("LAMBDA_CC", args.lambda_cc), ("LAMBDA_PROTO", args.lambda_proto),
                  ("MIN_T", args.min_t), ("WARMUP_EPOCHS", args.warmup_epochs)]:
    if val is not None:
        setattr(Cfg, attr, val)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    if DEVICE == "cuda":
        torch.backends.cudnn.benchmark = True   # shape cố định (B, 6, 128) -> chọn kernel nhanh nhất

    print("=" * 85)
    print(f"🌟 PRETRAIN TSTCC_PCL TRÊN: {args.datasets} | Thiết bị: {DEVICE.upper()}")
    print(f"🧠 Backbone: {args.backbone.upper()} | Epochs: {args.epochs} | Batch: {args.batch_size} "
          f"| λ_tc={Cfg.LAMBDA_TC} λ_cc={Cfg.LAMBDA_CC} λ_proto={Cfg.LAMBDA_PROTO} "
          f"| warm-up={Cfg.WARMUP_EPOCHS} | min_t={Cfg.MIN_T}")
    print("=" * 85)

    wall = {}
    for name in args.datasets:
        if name not in DATASETS:
            print(f"⚠️ Bỏ qua dataset không hợp lệ: {name}")
            continue

        data_path = DATASETS[name]["all"]
        if not data_path.exists():
            print(f"❌ Không tìm thấy file dữ liệu: {data_path}")
            continue

        t0 = time.perf_counter()
        train_tstcc_pcl_encoder(
            data_path=data_path,
            dataset_name=name,
            backbone_type=args.backbone,
            in_channels=BaseDatasetConfig.IN_CHANNELS,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            device=DEVICE,
            seq_len=BaseDatasetConfig.WINDOW_SIZE,
            num_workers=args.num_workers if DEVICE == "cuda" else 0,
            measure_complexity=not args.no_complexity,
            tag=args.tag,
            num_clusters=args.num_clusters,
            warmup_epochs=Cfg.WARMUP_EPOCHS,
            seed=args.seed,
        )
        wall[name] = format_duration(time.perf_counter() - t0)

    print("\n" + "=" * 85)
    print("🎉 HOÀN THÀNH PRETRAIN! Thời gian từng dataset (gồm cả setup):", wall)
    print("=" * 85)


if __name__ == "__main__":
    main()

# =============================================================================
# CÁCH CHẠY
# =============================================================================
# Smoke test (4 epoch, 1 dataset): xem T_out, "E-step", "chờ data", ProtoAcc, NMI
#   uv run python scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py \
#       --backbone standard --epochs 4 --warmup_epochs 1 --datasets uci_har --tag smoke
#
# Chạy thật (cùng cấu hình tstcc_swav: 60 epoch, batch 64, lr/wd 3e-4):
#   uv run python scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py \
#       --backbone standard --epochs 60 --batch_size 64 --tag bs64_ep60
#
# Ablation: bỏ số hạng instance NT-Xent (chỉ TC + proto):
#   uv run python scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py --lambda_cc 0 --tag bs64_ep60_lcc0
# =============================================================================