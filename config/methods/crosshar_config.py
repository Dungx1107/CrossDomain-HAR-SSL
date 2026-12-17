DEFAULT_BACKBONES = ("crosshar_original", "standard")
CROSSHAR_BACKBONES = (*DEFAULT_BACKBONES, "tstcc", "cnn_transformer", "cnn_lstm", "vit_1d")


class CrossHARConfig:
    # 1. Hàm loss: L_total = ALPHA * L_m (MSM) + BETA * L_r (Contrastive)
    ALPHA = 6.0  # Trọng số MSM ở Stage B; Stage A dùng MSM không nhân hệ số (1.0).
    BETA = 1.0  # Trọng số của Contrastive Regularization ở Stage B (Stage A ép beta = 0).
    TEMPERATURE = 0.2  # Hệ số nhiệt độ trong NT-Xent của nhánh contrastive.
    MASK_RATIO = 0.15  # Tỉ lệ mask của SegmentMaskGenerator.
    MASK_PROB = 0.8  # Xác suất zero toàn vùng chọn của MỖI view/mẫu, không phải từng điểm.
    REPLACE_PROB = 0.0  # Reference MaskConfig default: không thay bằng số ngẫu nhiên.

    # 2. Sequential Updating
    WARMUP_MSM_EPOCHS = 15  # Số epoch Stage A (chỉ MSM) trước khi sang Stage B (Joint).

    # 3. Dữ liệu
    EXPAND_FACTOR = 6  # 6 hoán vị trục 3D (Physical3DAugmentation.expand_dataset_6x).
    NUM_COMMON_CLASSES = 5  # Chỉ giữ nhãn 0..4 (5 lớp chung giữa các dataset).
    SEQ_LEN = 128  # Độ dài cửa sổ.

    # 4. Training Configuration
    EPOCHS = 60
    BATCH_SIZE = 64
    LEARNING_RATE = 5e-4
    WEIGHT_DECAY = 1e-4
    ETA_MIN = 1e-6  # LR sàn của CosineAnnealingLR.
    GRAD_CLIP_MAX_NORM = 2.0

# =============================================================================
# LƯU Ý
#   - File này là config cho SSL PRETRAINING của CrossHAR.
#   - Hyperparameter downstream (zero-shot / fine-tune) KHÔNG đặt ở đây.
#   - Tham số của view tương phản (scale N(2, 1.1), 1..7 random segments, jitter 0.01)
#     vẫn nằm trong datasets/crosshar_dataset.py (chưa tách theo yêu cầu).
# =============================================================================
