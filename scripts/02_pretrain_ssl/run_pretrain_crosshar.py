"""
===============================================================================
SCRIPT: PRETRAIN CROSSHAR (3D PERMUTATION 6X + SEQUENTIAL UPDATING)
NẠP TRỌN VẸN 100% DỮ LIỆU MIỀN NGUỒN (dataset_all.pt)
===============================================================================
Script chỉ làm: CLI -> nạp dữ liệu -> dựng DataLoader -> gọi trainer.
Đo phần cứng, thời gian, lưu mô hình, complexity đều nằm trong engine.
===============================================================================
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.datasets.registry import DATASETS
from config.datasets.base_dataset_config import BaseDatasetConfig
from config.methods.crosshar_config import CrossHARConfig
from datasets.crosshar_dataset import Physical3DAugmentation, CrossHARPretrainDataset
from engines.pretrain_ssl.crosshar.crosshar_sequential_trainer import train_crosshar_sequential
from engines.pretrain_ssl.crosshar.crosshar_reporting import format_duration

# ================== ARGUMENT PARSER ==================
parser = argparse.ArgumentParser(description="CrossHAR Hierarchical Pretrain Runner")
parser.add_argument("--datasets", nargs="+", default=["motion_sense"],
                    help="Key trong config/datasets/registry.py (vd motion_sense uci_har hhar_phone hhar_watch)")
parser.add_argument("--backbone", type=str, default="cnn_transformer", choices=["standard", "cnn_transformer", "vit_1d", "tstcc", "cnn_lstm"])  # <-- Thêm 3 backbone
parser.add_argument("--epochs", type=int, default=CrossHARConfig.EPOCHS)
parser.add_argument("--warmup_msm_epochs", type=int, default=CrossHARConfig.WARMUP_MSM_EPOCHS)
parser.add_argument("--batch_size", type=int, default=CrossHARConfig.BATCH_SIZE)
parser.add_argument("--lr", type=float, default=CrossHARConfig.LEARNING_RATE)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--expand_6x", action="store_true", default=True)
parser.add_argument("--tag", type=str, default="",
                    help="Tag phụ để phân biệt lần chạy (vd 'bs64'). Rỗng = không tag.")
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_dataset_all_tensor(file_path: Path) -> torch.Tensor:
    if not file_path.exists():
        raise FileNotFoundError(f"❌ Không tìm thấy file dữ liệu toàn phần: {file_path}")

    data = torch.load(file_path, map_location="cpu", weights_only=True)
    X = data["samples"]
    y = data["labels"].squeeze()

    mask = (y >= 0) & (y < CrossHARConfig.NUM_COMMON_CLASSES)
    X = X[mask]

    if not isinstance(X, torch.Tensor):
        X = torch.tensor(X, dtype=torch.float32)
    else:
        X = X.float()

    if X.ndim == 3 and X.shape[1] == 128 and X.shape[2] == 6:
        X = X.permute(0, 2, 1)

    return X


def main():
    print("=" * 90)
    print("🌟 BẮT ĐẦU CHƯƠNG TRÌNH PRETRAIN CROSSHAR CHUẨN (100% DATASET_ALL)")
    print(f"🔧 Backbone: {args.backbone.upper()} | Tổng Epochs: {args.epochs} | Thiết bị: {DEVICE.upper()}")
    print("=" * 90)

    aug3d = Physical3DAugmentation()
    torch.manual_seed(args.seed)
    t_all = time.time()

    for ds_name in args.datasets:
        if ds_name not in DATASETS:
            print(f"⚠️ Bỏ qua dataset không hợp lệ: {ds_name}")
            continue

        # data_path = DATASETS[ds_name]["all"]
        data_path = DATASETS[ds_name]["train"]
        print(f"\n📂 Đang nạp 100% dữ liệu miền nguồn [{ds_name.upper()}]: {data_path}")

        X_all = load_dataset_all_tensor(data_path)
        print(f"   - Tổng số mẫu 100% gốc: {X_all.shape[0]}")

        # Train lấy trọn vẹn 100%, Val dùng chính tập này (chưa expand) để theo dõi loss tiến trình
        X_train = X_all
        X_val = X_all

        if args.expand_6x:
            X_train_pretrain = aug3d.expand_dataset_6x(X_train)
            print(f"   - Sau mở rộng 6x ma trận hoán vị 3D: {X_train_pretrain.shape[0]} mẫu")
        else:
            X_train_pretrain = X_train

        train_ds = CrossHARPretrainDataset(X_train_pretrain)
        val_ds = CrossHARPretrainDataset(X_val)

        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            drop_last=True if len(train_ds) >= args.batch_size else False
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

        train_crosshar_sequential(
            train_loader=train_loader,
            val_loader=val_loader,
            dataset_name=ds_name,
            data_path=data_path,
            backbone_type=args.backbone,
            in_channels=BaseDatasetConfig.IN_CHANNELS,
            epochs=args.epochs,
            warmup_msm_epochs=args.warmup_msm_epochs,
            learning_rate=args.lr,
            device=DEVICE,
            tag=args.tag,
            extra_config={"seed": args.seed, "expand_6x": args.expand_6x},
        )

    print("\n" + "=" * 90)
    print(f"🎉 HOÀN THÀNH PRETRAIN! Tổng thời gian toàn bộ: {format_duration(time.time() - t_all)}")
    print("=" * 90)


if __name__ == "__main__":
    main()