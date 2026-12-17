"""
===============================================================================
SCRIPT: FEW-SHOT CROSS-DOMAIN ADAPTATION
- Đọc dữ liệu:        utils/data_io.py        (load_data)
- Lấy mẫu k-shot:     utils/sampling.py       (sample_k_shot)
- Đánh giá + báo cáo: utils/few_shot_report.py (evaluate_model, save_k_shot_report)
- Mỗi (k_shot, protocol) ghi summary.json, confusion_matrix.png,
  và model_last.pt + metrics.json cho từng seed.
===============================================================================
"""

import sys, json, argparse
from pathlib import Path
import torch
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.checkpoint_paths import cross_k_shot_dir, get_output_root, method_variant, ssl_checkpoint_path

OUTPUT_ROOT = get_output_root()

from engines.transfer.finetune_trainer import train_and_eval_finetune
from models.encoders.builder import build_encoder
from config.datasets.registry import DATASETS
from config.datasets.base_dataset_config import BaseDatasetConfig
from utils.data_io import data_sha256, load_data
from utils.reproducibility import seed_everything, dataloader_seed_kwargs
from utils.sampling import sample_k_shot
from engines.evaluation.few_shot_report import evaluate_model, save_k_shot_report

MODE_DISPLAY_NAMES = {
    "full": "linear_probing",
    "partial": "partial_finetuning",
    "none": "full_finetuning"
}

COMMON_CLASS_NAMES = ['Walking', 'Upstairs', 'Downstairs', 'Sitting', 'Standing']
NUM_COMMON_CLASSES = len(COMMON_CLASS_NAMES)

parser = argparse.ArgumentParser(description="Few-shot Cross-Domain HAR")
parser.add_argument("--freeze_modes", nargs="+", type=str, default=["none"],
                    help="Các chế độ chạy: 'full', 'none', 'partial' (mặc định 1 block), hoặc 'partial:N' (mở N block)")
parser.add_argument("--method", type=str, default="tstcc", choices=["tstcc", "swav", "crosshar", "tstcc_swav", "pcl", "tstcc_pcl"])
parser.add_argument("--backbone", type=str, default="standard",
                    choices=["standard", "cnn_transformer", "vit_1d", "tstcc", "cnn_lstm",
                             "cnn_lstm_il", "tstcc_lstm", "crosshar_original"])
parser.add_argument("--pretrain_tag", type=str, default="",
                    help="ID lượt pretrain; mặc định default.")
parser.add_argument("--variant", default="", help="Biến thể bổ sung: tc_lstm, tcct_fft, ...")
parser.add_argument("--eval_run", default="default", help="ID lượt đánh giá; dùng ID mới khi chạy lại")
parser.add_argument("--append_protocols", action="store_true",
                    help="Thêm protocol chưa chạy vào eval_run hiện có, không ghi đè kết quả")
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2024, 7, 99])
parser.add_argument("--k_shots", nargs="+", type=int, default=[10, 20, 30, 50, 80, 100])
parser.add_argument("--pairs", nargs="+", type=str, required=True, help="e.g., motion_sense:uci_har")
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_mode(mode_str):
    """'partial:2' -> ('partial', 2, 'partial_2blocks'); 'full' -> ('full', 1, 'linear_probing')."""
    freeze_mode, _, blocks_str = mode_str.partition(":")
    if freeze_mode not in MODE_DISPLAY_NAMES:
        raise ValueError(f"freeze_mode '{freeze_mode}' không hợp lệ. Chọn trong {list(MODE_DISPLAY_NAMES)}")
    num_blocks = int(blocks_str) if blocks_str else 1
    display_name = f"partial_{num_blocks}blocks" if freeze_mode == "partial" else MODE_DISPLAY_NAMES[freeze_mode]
    return freeze_mode, num_blocks, display_name


MODES = [parse_mode(m) for m in args.freeze_modes]  # kiểm tra sớm, lỗi thì dừng ngay


def protocol_folder(mode, num_blocks):
    return {"none": "full_ft", "full": "linear_probe", "partial": f"partial_ft_{num_blocks}"}[mode]


def run_few_shot(src, tgt):
    print(f"\n{'=' * 70}\n🔄 FEW-SHOT BENCHMARK: [{src.upper()}] ➔ [{tgt.upper()}]\n{'=' * 70}")
    if src == tgt:
        raise ValueError("Few-shot cross-domain requires different source and target domains.")
    cfg = DATASETS[tgt]

    X_tr_full, y_tr_full = load_data(cfg["train"], NUM_COMMON_CLASSES)
    X_ts_full, y_ts_full = load_data(cfg["test"], NUM_COMMON_CLASSES)

    source_ckpt = ssl_checkpoint_path(
        OUTPUT_ROOT,
        method=args.method,
        dataset=src,
        backbone=args.backbone,
        tag=args.pretrain_tag, variant=args.variant,
    )
    if not source_ckpt.exists():
        raise FileNotFoundError(f"❌ Thiếu checkpoint pretrain tại: {source_ckpt}")

    test_loader = DataLoader(TensorDataset(X_ts_full, y_ts_full), batch_size=64, shuffle=False,
                             **dataloader_seed_kwargs(0))

    counts = torch.bincount(y_tr_full, minlength=NUM_COMMON_CLASSES)
    if counts.min().item() < max(args.k_shots):
        raise ValueError(f"{tgt} thiếu mẫu cho {max(args.k_shots)}-shot: {counts.tolist()}")
    family, variant = method_variant(args.method, args.variant)
    base_save_dir = cross_k_shot_dir(
        OUTPUT_ROOT, src, tgt, args.method, args.backbone, args.eval_run, variant=args.variant,
    )
    manifest = {
        "schema_version": 2, "experiment_type": "few_shot_cross_domain",
        "source_domain": src, "target_domain": tgt,
        "method": family, "method_id": args.method, "variant": variant,
        "backbone": args.backbone, "pretrain_run": args.pretrain_tag or "default",
        "eval_run": args.eval_run, "checkpoint_selection": "last_epoch",
        "checkpoint": {"path": str(source_ckpt), "sha256": data_sha256(source_ckpt)},
        "target_train": {"path": str(cfg["train"]), "sha256": data_sha256(cfg["train"])},
        "target_test": {"path": str(cfg["test"]), "sha256": data_sha256(cfg["test"])},
        "k_shots": args.k_shots, "seeds": args.seeds, "epochs": args.epochs,
        "batch_size": args.batch_size, "freeze_modes": args.freeze_modes,
    }
    manifest_path = base_save_dir / "manifest.json"
    if args.append_protocols:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in manifest.items():
            if key == "freeze_modes":
                continue
            if key in ("checkpoint", "target_train", "target_test"):
                if existing[key]["sha256"] == value["sha256"]:
                    continue  # Same input can be mounted at different paths on Kaggle and local.
            elif existing.get(key) == value:
                continue
            raise ValueError(f"Không thể bổ sung protocol: {key} khác với {manifest_path}")
        for k in args.k_shots:
            for mode, blocks, _ in MODES:
                result_dir = base_save_dir / f"k{k:03d}" / protocol_folder(mode, blocks)
                if result_dir.exists():
                    raise FileExistsError(f"Không ghi đè kết quả đã có: {result_dir}")
    else:
        base_save_dir.mkdir(parents=True, exist_ok=False)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for k in args.k_shots:
        k_shot_name = f"k{k:03d}"
        for freeze_mode, num_blocks, display_name in MODES:
            print(f"\n▶ TIẾN TRÌNH: {k_shot_name.upper()} | MODE: {display_name.upper()}")
            result_dir = base_save_dir / k_shot_name / protocol_folder(freeze_mode, num_blocks)
            result_dir.mkdir(parents=True, exist_ok=False)
            seed_results = {}

            for seed in args.seeds:
                seed_dir = result_dir / "seeds" / str(seed)
                seed_everything(seed)
                x_sub_tr, y_sub_tr = sample_k_shot(X_tr_full, y_tr_full, k, seed, NUM_COMMON_CLASSES)
                tr_loader = DataLoader(
                    TensorDataset(x_sub_tr, y_sub_tr),
                    batch_size=min(args.batch_size, len(x_sub_tr)),
                    shuffle=True,
                    **dataloader_seed_kwargs(seed),
                )

                _, _, model, metadata = train_and_eval_finetune(
                    train_loader=tr_loader,
                    val_loader=None,
                    test_loader=test_loader,
                    encoder_checkpoint_path=source_ckpt,
                    encoder=build_encoder(args.backbone, BaseDatasetConfig.IN_CHANNELS),
                    num_classes=NUM_COMMON_CLASSES,
                    in_channels=BaseDatasetConfig.IN_CHANNELS,
                    epochs=args.epochs,
                    freeze_mode=freeze_mode,
                    num_unfrozen_blocks=num_blocks,
                    save_model_path=seed_dir / "model_last.pt",
                    device=DEVICE
                )

                result = evaluate_model(model, test_loader, DEVICE, COMMON_CLASS_NAMES, metadata)
                result["train_samples_used"] = len(y_sub_tr)
                seed_results[seed] = result
                metrics = {**result, "confusion_matrix": result["confusion_matrix"].tolist()}
                with (seed_dir / "metrics.json").open("w", encoding="utf-8") as f:
                    json.dump(metrics, f, indent=2)
                print(f"   [Seed {seed:<4}] Mẫu Train: {len(y_sub_tr):<4} | "
                      f"Acc: {result['accuracy']:5.2f}% | F1: {result['macro_f1']:5.2f}%")

            summary = save_k_shot_report(
                result_dir,
                display_name, k_shot_name, k, seed_results, COMMON_CLASS_NAMES, canonical_names=True
            )
            print(f"✅ Đã lưu -> {k_shot_name} | {display_name}: "
                  f"F1 Mean = {summary['overall_metrics']['macro_f1_mean']}%")

    if args.append_protocols:
        existing["freeze_modes"] = list(dict.fromkeys([*existing["freeze_modes"], *args.freeze_modes]))
        temporary_manifest = manifest_path.with_suffix(".tmp")
        temporary_manifest.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        temporary_manifest.replace(manifest_path)


if __name__ == "__main__":
    if not all(1 <= k <= 100 for k in args.k_shots):
        parser.error("--k_shots must be between 1 and 100")
    if len(set(args.k_shots)) != len(args.k_shots) or len(set(args.seeds)) != len(args.seeds):
        parser.error("--k_shots and --seeds must not contain duplicates")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch_size must be positive")
    for p in args.pairs:
        src, tgt = p.split(":")
        run_few_shot(src.strip(), tgt.strip())

# uv run python scripts/03_cross_domain/run_few_shot.py \
#   --pairs "uci_har:hhar_phone" "uci_har:hhar_watch" "motion_sense:hhar_phone" "motion_sense:hhar_watch" "hhar_phone:motion_sense" "hhar_watch:uci_har" \
#   --method tstcc \
#   --backbone standard \
#   --k_shots 10 20 30 50 80 100 \
#   --epochs 40 \
#   --seeds 42 100 2024 7 99 \
#   --batch_size 16 \
#   --freeze_modes full none

# --- Ví dụ: 12 cặp chuyển giao cho TS-TCC + 3 cải tiến (Zou et al. 2022), xem scripts/run_tstcc_lct_all.sh ---
# uv run python scripts/03_cross_domain/run_few_shot.py \
#   --pairs uci_har:motion_sense uci_har:hhar_phone uci_har:hhar_watch \
#           motion_sense:uci_har motion_sense:hhar_phone motion_sense:hhar_watch \
#           hhar_phone:uci_har hhar_phone:motion_sense hhar_phone:hhar_watch \
#           hhar_watch:uci_har hhar_watch:motion_sense hhar_watch:hhar_phone \
#   --method tstcc --backbone tstcc_lstm --pretrain_tag bs128_ep100 --variant tcct_fft \
#   --k_shots 10 20 30 50 80 100 --epochs 40 --seeds 42 100 2024 7 99 \
#   --batch_size 16 --freeze_modes full none
