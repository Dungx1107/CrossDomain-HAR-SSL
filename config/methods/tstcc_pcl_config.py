"""
===============================================================================
MODULE: TS-TCC x PCL HYBRID CONFIGURATION
===============================================================================
Đặt file tại: config/methods/tstcc_pcl_config.py

Ý tưởng (song song với tstcc_swav):
    Giữ Encoder + Temporal Contrasting (TC) của TS-TCC. Phần Contextual Contrasting được thay bằng
    ProtoNCE của PCL, áp lên context vector (B, 32) của module TC:
        loss = λ_tc·L_TC + λ_cc·L_inst(NT-Xent giữa 2 view) + λ_proto·L_proto(k-means prototype, φ theo cụm)

    Pha WARM-UP (epoch <= WARMUP_EPOCHS): chưa có cụm -> loss = λ_tc·L_TC + λ_cc·L_inst  (= TS-TCC gốc).
    Sau warm-up: mỗi epoch chạy E-step (k-means trên context embedding của toàn bộ mẫu gốc),
    rồi thêm số hạng prototype vào loss.

Hyperparameter huấn luyện (epochs, batch, lr, weight_decay) được truyền từ CLI, mặc định giống tstcc_swav
(60 / 64 / 3e-4 / 3e-4, LR không đổi) để so sánh công bằng.
===============================================================================
"""


class TSTCCPCLConfig:
    # 1. Trọng số loss
    LAMBDA_TC = 1.0  # Temporal Contrasting
    LAMBDA_CC = 0.7  # Số hạng instance (NT-Xent giữa 2 view = CC của TS-TCC); 0 = chỉ TC + proto (ablation)
    LAMBDA_PROTO = 1.0  # Số hạng prototype (ProtoNCE)
    CC_TEMPERATURE = 0.2  # Nhiệt độ NT-Xent

    # 2. Prototype / E-step (xem pcl_config.py để biết ý nghĩa chi tiết)
    PROTO_TAU = 0.2  # φ của mỗi bộ prototype được chuẩn hóa về trung bình = PROTO_TAU
    ALPHA = 10.0  # Làm mượt trong Eq. 12: φ = mean||v-c|| / log(Z + ALPHA)
    CLUSTER_SIZES = (200, 100, 50)  # Cỡ cụm trung bình từng mức; K_m = round(N / size_m)
    MIN_CLUSTERS = 2
    DENSITY_CLAMP_PERCENTILES = (10, 90)
    KMEANS_ITERS = 20
    KMEANS_N_INIT = 5
    PROTO_MODE = "reference"  # "full": mỗi centroid một cột
    PROTO_NEGATIVES = 4096

    # 3. Lịch
    WARMUP_EPOCHS = 6  # Số epoch đầu chưa phân cụm (= TS-TCC thuần). Bài PCL: 10% tổng epoch
    MIN_T = 0  # Mốc cắt t nhỏ nhất cho TC (giống tstcc_swav)
    SEED = 42

    # 4. Theo dõi
    LOG_EVERY = 5
    # NMI giữa cụm và nhãn thật mỗi MONITOR_EVERY epoch. CHỈ ĐỂ THEO DÕI, không dùng để train / chọn checkpoint.
    MONITOR_EVERY = 5