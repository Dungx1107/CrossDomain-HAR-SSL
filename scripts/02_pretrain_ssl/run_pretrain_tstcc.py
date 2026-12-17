"""
===============================================================================
SCRIPT: PRETRAIN TS-TCC CONTRASTIVE ENCODER
===============================================================================
"""

import argparse
from pathlib import Path
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engines.pretrain_ssl.tstcc.tstcc_trainer import train_tstcc_encoder
from models.ssl.tstcc.settings import is_zou_recipe
from config.datasets.registry import DATASETS
from config.datasets.base_dataset_config import BaseDatasetConfig
from config.methods.tstcc_config import TSTCCConfig

# ================== ARGUMENT PARSER ==================
parser = argparse.ArgumentParser(
    description="Pretrain TS-TCC SSL trên HAR DATASETS"
)
parser.add_argument(
    "--backbone",
    type=str,
    default="standard",
    choices=["tstcc", "standard", "cnn_transformer", "vit_1d", "cnn_lstm", "cnn_lstm_il", "tstcc_lstm"],
    help="Loại kiến trúc backbone (mặc định: vit_1d)",
)
parser.add_argument(
    "--epochs",
    type=int,
    default=None,
    help="Số epoch pretrain: mặc định 100 cho đủ bộ Zou, còn lại 60",
)
parser.add_argument(
    "--batch_size",
    type=int,
    default=None,
    help="Batch size: mặc định 128 cho đủ bộ Zou, còn lại 64",
)
parser.add_argument(
    "--datasets",
    nargs="+",
    default=["uci_har", "motion_sense"],
    help="Danh sách dataset cần pretrain",
)
parser.add_argument("--seed", type=int, default=42, help="Seed cho mỗi lượt pretrain độc lập")
parser.add_argument("--tag", type=str, default="",
                    help="Tag phụ để phân biệt lần chạy (vd 'bs64', 'bs128'). Rỗng = không tag.")
parser.add_argument("--tc_type", type=str, default="transformer",
                    choices=["transformer", "lstm", "contrastive_transformer"],
                    help="Module TC: transformer (gốc) | lstm | contrastive_transformer (Zou et al. 2022). "
                         "Biến thể TC có thư mục riêng.")
parser.add_argument("--aug", type=str, default="original", choices=["original", "fft"],
                    help="Cặp view: original (weak=scaling, strong=perm+jitter) hoặc fft (weak=jitter, "
                         "FFT view; Zou et al. 2022). FFT có thư mục biến thể riêng.")
parser.add_argument("--fft_max_seg", type=int, default=TSTCCConfig.FFT_MAX_SEG,
                    help="Số đoạn tối đa của permutation trong view FFT (HAR=8).")
parser.add_argument("--fft_alpha", type=float, default=TSTCCConfig.FFT_ALPHA,
                    help="Alpha của Beta(alpha, alpha) cho warp tần số (HAR=0.5).")
parser.add_argument("--timesteps", type=int, default=None,
                    help="Horizon K cho TC; mặc định suy từ chiều dài latent.")
args = parser.parse_args()
zou_recipe = is_zou_recipe(args.backbone, args.tc_type, args.aug)
if args.epochs is None:
    args.epochs = 100 if zou_recipe else TSTCCConfig.EPOCHS
if args.batch_size is None:
    args.batch_size = 128 if zou_recipe else TSTCCConfig.BATCH_SIZE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    print("=" * 80)
    print(f"🌟 BẮT ĐẦU PRETRAIN SSL TRÊN: {args.datasets} | Thiết bị: {DEVICE.upper()}")
    print(f"🧠 Backbone: {args.backbone.upper()} | TC: {args.tc_type.upper()} | AUG: {args.aug.upper()} | "
          f"Epochs: {args.epochs} | Batch Size: {args.batch_size}")
    print("=" * 80)

    for name in args.datasets:
        if name not in DATASETS:
            print(f"⚠️ Bỏ qua dataset không hợp lệ: {name}")
            continue

        data_path = DATASETS[name]["train"]

        if not data_path.exists():
            print(f"❌ Không tìm thấy file dữ liệu: {data_path}")
            continue

        train_tstcc_encoder(
            data_path=data_path,
            dataset_name=name,
            backbone_type=args.backbone,
            in_channels=BaseDatasetConfig.IN_CHANNELS,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=DEVICE,
            num_workers=2 if DEVICE == "cuda" else 0,
            seed=args.seed,
            tag=args.tag,
            tc_type=args.tc_type,
            aug_mode=args.aug,
            fft_max_seg=args.fft_max_seg,
            fft_alpha=args.fft_alpha,
            timesteps=args.timesteps,
        )
    print("\n" + "=" * 80)
    print("🎉 HOÀN THÀNH PRETRAIN!")
    print("=" * 80)


if __name__ == "__main__":
    main()