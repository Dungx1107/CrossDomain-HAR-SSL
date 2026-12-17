"""
===============================================================================
SCRIPT: PRETRAIN PCL (PROTOTYPICAL CONTRASTIVE LEARNING)
===============================================================================
Chỉ làm: CLI -> gọi trainer. Đo phần cứng, thời gian, lưu mô hình, complexity nằm trong engine.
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
from config.methods.pcl_config import PCLConfig
from engines.pretrain_ssl.pcl.pcl_trainer import train_pcl_encoder
from engines.pretrain_ssl.pcl.pcl_reporting import format_duration


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain SSL bằng PCL (Prototypical Contrastive Learning).")
    parser.add_argument("--datasets", nargs="+", default=["uci_har", "motion_sense", "hhar_phone", "hhar_watch"],
                        help="Key trong config/datasets/registry.py")
    parser.add_argument(
        "--backbone", type=str, default="standard",
        choices=["tstcc", "standard", "cnn_transformer", "vit_1d", "cnn_lstm", "cnn_lstm_il", "tstcc_lstm"],
        help="Loại kiến trúc backbone (mặc định: standard)",
    )
    parser.add_argument("--epochs", type=int, default=PCLConfig.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=PCLConfig.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=PCLConfig.LEARNING_RATE)
    parser.add_argument("--warmup_epochs", type=int, default=PCLConfig.INSTANCE_WARMUP_EPOCHS,
                        help="Số epoch đầu chỉ dùng InfoNCE (chưa phân cụm).")
    parser.add_argument("--num_clusters", nargs="+", type=int, default=None,
                        help="Đặt K cố định cho các mức (vd 50 100 200). Mặc định: suy từ N và PCLConfig.CLUSTER_SIZES.")
    parser.add_argument("--queue_size", type=int, default=PCLConfig.QUEUE_SIZE)
    parser.add_argument("--seed", type=int, default=PCLConfig.SEED)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tag", type=str, default="",
                        help="Tag phụ để phân biệt lần chạy (vd 'bs64_ep60'). Rỗng = không tag.")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 85)
    print(f"🌟 BẮT ĐẦU PRETRAIN PCL TRÊN: {args.datasets} | Thiết bị: {args.device.upper()}")
    print(f"🧠 Backbone: {args.backbone.upper()} | Epochs: {args.epochs} | Batch Size: {args.batch_size}")
    print("=" * 85)

    t_all = time.time()
    for ds_name in args.datasets:
        if ds_name not in DATASETS:
            print(f"⚠️ Bỏ qua {ds_name}: không có trong Dataset Registry.")
            continue

        data_path = DATASETS[ds_name]["train"]
        if not data_path.exists():
            print(f"❌ Không tìm thấy file dữ liệu: {data_path}")
            continue

        train_pcl_encoder(
            data_path=data_path,
            dataset_name=ds_name,
            backbone_type=args.backbone,
            in_channels=BaseDatasetConfig.IN_CHANNELS,
            seq_len=BaseDatasetConfig.WINDOW_SIZE,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            num_workers=args.num_workers,
            device=args.device,
            tag=args.tag,
            num_clusters=args.num_clusters,
            warmup_epochs=args.warmup_epochs,
            queue_size=args.queue_size,
            seed=args.seed,
        )

    print("\n" + "=" * 85)
    print(f"🎉 HOÀN THÀNH PRETRAIN PCL! Tổng thời gian toàn bộ: {format_duration(time.time() - t_all)}")
    print("=" * 85)


if __name__ == "__main__":
    main()