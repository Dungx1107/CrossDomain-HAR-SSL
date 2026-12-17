"""
===============================================================================
MODULE: PCL CONFIGURATION (PROTOTYPICAL CONTRASTIVE LEARNING, Li et al., ICLR 2021)
===============================================================================
LƯU Ý: Config chuyên dụng cho SSL PRETRAINING của PCL (độc lập với SwAVConfig).

CÁC NÚM CHỈNH QUAN TRỌNG
    CLUSTER_SIZES / --num_clusters : số cụm K của từng mức (over-clustering).
    TAU                            : nhiệt độ của InfoNCE và mức nồng độ trung bình của prototype.
    INSTANCE_WARMUP_EPOCHS         : số epoch đầu CHỈ dùng InfoNCE (chưa phân cụm).
    MOMENTUM / QUEUE_SIZE          : momentum encoder (EMA) và hàng đợi âm bản kiểu MoCo.
===============================================================================
"""


class PCLConfig:
    # 1. Kiến trúc (FEATURE_DIM phải khớp đầu ra thật của encoder, như SwAVConfig)
    FEATURE_DIM = 128  # Số kênh đặc trưng của backbone
    PROJECTION_DIM = 64  # Chiều không gian nhúng (nơi prototype sống)

    # 2. ProtoNCE (Eq. 11-12 của bài báo)
    TAU = 0.2  # Nhiệt độ InfoNCE; nồng độ φ của mỗi bộ prototype được chuẩn hóa về trung bình = TAU (PCL v2: 0.2)
    ALPHA = 10.0  # Tham số làm mượt trong Eq. 12: φ = mean||v'-c|| / log(Z + ALPHA)
    # Kích thước cụm TRUNG BÌNH của từng mức; số cụm K_m = round(N / size_m).
    # Bài báo: ImageNet 1.28M ảnh, K = 25k/50k/100k  ->  cụm cỡ ~51/26/13 mẫu.
    # Với HAR nhỏ (N ~ 10k-45k) dùng cụm lớn hơn. Muốn đặt K cố định: --num_clusters 50 100 200.
    CLUSTER_SIZES = (200, 100, 50)
    MIN_CLUSTERS = 2
    # [ĐỐI CHIẾU - theo trí nhớ về mã chính thức salesforce/PCL, không có trong bài báo]
    # cắt φ về khoảng [percentile thấp, percentile cao] trước khi chuẩn hóa để ổn định.
    DENSITY_CLAMP_PERCENTILES = (10, 90)

    # 3. K-means (E-step), chạy bằng PyTorch trên GPU
    KMEANS_ITERS = 20
    KMEANS_N_INIT = 5
    PROTO_MODE = "reference"  # "full": mỗi centroid một cột

    # 4. Momentum encoder + queue (nhánh InfoNCE)
    MOMENTUM = 0.999  # Hệ số EMA của momentum encoder (bài báo: 0.999)
    QUEUE_SIZE = 4096  # Số âm bản trong queue (bài báo: r = 16000 cho ImageNet); tự cắt theo N và batch

    # 5. Training Configuration
    EPOCHS = 60
    BATCH_SIZE = 64
    LEARNING_RATE = 3e-4  # AdamW (bài báo dùng SGD 0.03; đổi optimizer để khớp các method khác trong dự án)
    WEIGHT_DECAY = 1e-4
    LR_WARMUP_EPOCHS = 5  # Warmup LEARNING RATE (khác với INSTANCE_WARMUP_EPOCHS bên dưới)
    INSTANCE_WARMUP_EPOCHS = 6  # Số epoch đầu chỉ dùng InfoNCE (bài báo: 20/200 epoch = 10%)
    # Cặp view (weak, strong) lấy từ TS_TCC_Augmentation: view nào đi qua encoder (query),
    # view còn lại đi qua momentum encoder (key). 'strong' => query phải dự đoán cụm của mẫu gốc từ view khó.
    QUERY_VIEW = "strong"  # 'strong' | 'weak'
    SEED = 42

    # 6. Theo dõi
    LOG_EVERY = 5  # In log mỗi LOG_EVERY epoch
    # Tính NMI giữa cụm và NHÃN THẬT mỗi MONITOR_EVERY epoch. CHỈ ĐỂ THEO DÕI, nhãn không dùng để train
    # (bài báo dùng AMI; NMI nhanh hơn nhiều khi K lớn).
    MONITOR_EVERY = 5