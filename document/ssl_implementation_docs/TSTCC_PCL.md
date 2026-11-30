# Tài liệu kỹ thuật: TS-TCC × PCL (`tstcc_pcl`)

> **Phạm vi:** Tài liệu này mô tả kiến trúc và luồng huấn luyện dự kiến theo
> implementation hiện có trong `CrossDomain-HAR-SSL`. Đây không phải khẳng định
> rằng code hiện chạy được nguyên trạng: model đang import hàm
> `prototype_nce` chưa được định nghĩa trong `losses/pcl_loss.py` (xem mục
> [12. Vấn đề cần xử lý](#12-vấn-đề-cần-xử-lý-trước-khi-chạy)). Các lệnh
> benchmark bên dưới chỉ dùng sau khi blocker đó đã được sửa.

## 1. Tổng quan

### 1.1. Ý tưởng

`tstcc_pcl` kết hợp tín hiệu thời gian của TS-TCC với pseudo-label prototype của
PCL trên chuỗi cảm biến HAR:

- **Temporal Contrasting (TC):** dùng ngữ cảnh quá khứ của một view để dự đoán
  các embedding ở `K` bước tiếp theo của view còn lại, theo hai chiều
  weak→strong và strong→weak.
- **Instance-level contextual contrast (NT-Xent):** kéo hai context embedding
  của cùng một mẫu lại gần nhau; các context của mẫu khác trong batch làm mẫu
  âm.
- **Prototype-level contrast (ProtoNCE):** sau giai đoạn warm-up, phân cụm
  context embedding của toàn bộ mẫu gốc ở nhiều mức. Hai view của một mẫu được
  huấn luyện dự đoán cùng pseudo-label cụm đã tính cho mẫu gốc đó.

Khác cấu hình `tstcc_swav` mặc định, `tstcc_pcl` giữ cả NT-Xent của TS-TCC và
thêm ProtoNCE; nhánh contextual không bị thay thế. Khác PCL implementation
độc lập trong repository, hybrid này không có momentum encoder hoặc FIFO queue:
hai view đi qua cùng encoder, còn NT-Xent chỉ dùng các view trong batch.

### 1.2. Pipeline dự kiến

```text
dataset_all.pt (nhãn không dùng để tối ưu)
        │
        ├── weak/strong augmentation + sample index
        │
        ├── E-step sau warm-up:
        │     mẫu gốc → encoder + TC context → L2 normalize
        │     → nhiều k-means → centroid / assignment / density φ
        │
        └── M-step mỗi batch:
              weak/strong → shared encoder → feature map
              ├── TC hai chiều
              ├── NT-Xent giữa context của hai view
              └── ProtoNCE với assignment của index mẫu gốc
                         │
                         ▼
                AdamW cập nhật model
                         │
                         ▼
          chỉ lưu encoder ở epoch cuối để transfer
```

Trong `epoch <= warmup_epochs`, chưa chạy E-step và loss prototype bằng 0. Từ
epoch tiếp theo, trainer phân cụm bằng model hiện tại ở đầu epoch rồi giữ các
assignment đó trong toàn bộ M-step của epoch.

## 2. Bản đồ mã nguồn

Các đường dẫn trong bảng tính từ thư mục gốc repository.

| Thành phần | File / symbol | Vai trò |
|---|---|---|
| CLI pretraining | [`scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py`](../../scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py) | Đọc tham số, tra dataset registry, gọi trainer theo từng dataset. |
| Cấu hình hybrid | [`config/methods/tstcc_pcl_config.py`](../../config/methods/tstcc_pcl_config.py) | Trọng số loss, lịch warm-up, cluster sizes, density và logging. |
| Cấu hình TC dùng chung | [`config/methods/tstcc_config.py`](../../config/methods/tstcc_config.py) | Số bước dự đoán, kích thước Transformer và gradient clipping. |
| Dataset views | [`datasets/contrastive_dataset.py`](../../datasets/contrastive_dataset.py) | Đọc `samples`, sinh weak/strong views bằng augmentation TS-TCC. |
| Dataset PCL | [`datasets/pcl_dataset.py`](../../datasets/pcl_dataset.py) | Trả `(x_weak, x_strong, idx)` và cung cấp mẫu gốc cho E-step. |
| Augmentation | [`models/ssl/tstcc/augmentations.py`](../../models/ssl/tstcc/augmentations.py) | Tạo các view yếu/mạnh cho mỗi cửa sổ cảm biến. |
| Hybrid model | [`models/ssl/hybrid/tstcc_pcl/tstcc_pcl_model.py`](../../models/ssl/hybrid/tstcc_pcl/tstcc_pcl_model.py) | Encoder, TC, NT-Xent, tổng loss và `context_embed()`. |
| TC | [`models/ssl/tstcc/tc.py`](../../models/ssl/tstcc/tc.py) | Transformer context, các dự đoán `W_k` và temporal InfoNCE. |
| Encoder factory | [`models/encoders/builder.py`](../../models/encoders/builder.py) | Tạo backbone được chọn qua `--backbone`. |
| Clustering | [`models/ssl/pcl/clustering.py`](../../models/ssl/pcl/clustering.py) | K-means nhiều mức, centroid, assignment, density `φ` và thống kê cụm. |
| Loss PCL dùng chung | [`losses/pcl_loss.py`](../../losses/pcl_loss.py) | Có `ProtoNCELoss`, nhưng hiện không có hàm `prototype_nce` mà model hybrid import. |
| Instance loss | [`losses/nt_xent.py`](../../losses/nt_xent.py) | NT-Xent cho weak/strong context embeddings. |
| Training engine | [`engines/pretrain_ssl/tstcc_pcl/tstcc_pcl_trainer.py`](../../engines/pretrain_ssl/tstcc_pcl/tstcc_pcl_trainer.py) | E-step/M-step, optimizer, metrics và lưu checkpoint. |
| Reporting | [`engines/pretrain_ssl/tstcc_pcl/tstcc_pcl_reporting.py`](../../engines/pretrain_ssl/tstcc_pcl/tstcc_pcl_reporting.py) | Cấu hình, CSV, biểu đồ, summary và độ phức tạp. |
| Checkpoint paths | [`utils/checkpoint_paths.py`](../../utils/checkpoint_paths.py) | Quy ước đường dẫn chung cho pretrain và downstream. |
| Few-shot downstream | [`scripts/03_cross_domain/run_few_shot.py`](../../scripts/03_cross_domain/run_few_shot.py) | Nạp encoder theo `--method tstcc_pcl`, đánh giá K-shot. |

## 3. Dữ liệu và luồng tensor

### 3.1. Dữ liệu đầu vào

- Pretraining lấy file `all` của dataset trong
  [`config/datasets/registry.py`](../../config/datasets/registry.py), thường là
  `dataset_all.pt`; không dùng `train.pt` riêng.
- Cửa sổ chuẩn có 6 kênh và 128 timestep. Batch đầu vào model có dạng
  `(B, 6, 128)`.
- `PCLDatasetWrapper` trả `(x_weak, x_strong, idx)`. Nhãn hoạt động không đi vào
  forward/loss; `idx` dùng để tra assignment đã tính cho toàn bộ dataset.
- E-step sử dụng mẫu **gốc**, không augmentation. `raw_samples()` chuyển dữ liệu
  `(N, 128, 6)` thành `(N, 6, 128)` nếu cần.

### 3.2. Forward pass trong M-step

Với batch `B`, số feature channels `F=128`, đầu ra encoder có chiều thời gian
`T_out`, chiều hidden TC `H=64` và context dimension `D=F/4=32` theo cấu hình
hiện tại:

1. Weak và strong input lần lượt qua cùng encoder:
   `(B, 6, 128) → z_w, z_s: (B, 128, T_out)`.
2. Trainer lấy một `t_samples` ngẫu nhiên và dùng chung cho cả hai hướng. Với
   `K=TIMESTEPS=3`, giá trị nằm trong `[MIN_T, T_out-K-1]` (inclusive ở biên
   trên); đây là quá khứ trước các target tương lai.
3. TC chạy hai lượt: `TC(z_w, z_s)` và `TC(z_s, z_w)`. Mỗi lượt cắt quá khứ
   `0..t`, biến context thành `c_t: (B, 64)`, rồi dùng mỗi `W_k` dự đoán một
   vector feature `(B, 128)` cho timestep tương lai tương ứng.
4. `TC.projection_head` biến mỗi context thành vector `(B, 32)`. Hai vector này
   được dùng cho NT-Xent; trong nhánh prototype chúng được chuẩn hóa L2.
5. Nếu đã qua warm-up, mỗi context view so khớp với centroid thuộc từng mức
   clustering và được giám sát bằng assignment của `idx` tương ứng.

`standard` là backbone mặc định, với `T_out=8` cho input 128 timestep. Encoder
TS-TCC tùy chọn thường cho `T_out=18`. Không nên giả định mọi backbone cho cùng
`T_out`: trainer kiểm tra đầu ra phải có dạng `(B, 128, T_out)` và đủ chiều thời
gian để chứa các bước dự đoán.

### 3.3. Context dùng cho E-step

`context_embed()` chạy encoder và TC Transformer ở chế độ eval, không gradient,
với mốc cắt xác định `t = T_out - K - 1` (context dài nhất còn hợp lệ). Kết quả
qua projection head rồi chuẩn hóa L2, thành `(N, 32)` cho toàn bộ mẫu gốc. Đây
là cách tạo pseudo-label khác với M-step, nơi `t` được lấy ngẫu nhiên cho mỗi
batch.

## 4. Mục tiêu huấn luyện

### 4.1. Temporal Contrasting (`L_TC`)

Với hướng weak→strong, đặt `y_k^i` là feature target của mẫu `i` tại bước tương
lai `k`, và `ŷ_k^j = W_k(c_t^j)` là dự đoán từ context mẫu `j`. Similarity logits:

$$
s_{ij}^{(k)} = y_k^i \cdot \hat{y}_k^j.
$$

Mẫu cùng index trên đường chéo là positive; các mẫu còn lại trong batch là
negative. Với `B` mẫu và `K` bước dự đoán:

$$
\mathcal{L}_{TC}^{w\to s} =
-\frac{1}{BK}\sum_{k=1}^{K}\sum_{i=1}^{B}
\log\frac{\exp(s_{ii}^{(k)})}{\sum_{j=1}^{B}\exp(s_{ij}^{(k)})}.
$$

Code tính loss cho cả hai hướng và cộng chúng:

$$
\mathcal{L}_{TC}=\mathcal{L}_{TC}^{w\to s}+\mathcal{L}_{TC}^{s\to w}.
$$

### 4.2. Instance contextual loss (`L_CC`)

`NTXentLoss` nhận hai projection context `(B,32)`, chuẩn hóa L2, ghép thành
`2B` embeddings và tính ma trận cosine similarity chia cho temperature. Với mỗi
anchor, positive là view còn lại của cùng mẫu; negatives là embeddings từ các
mẫu khác trong batch. Self-similarity bị loại khỏi logits.

Đây là NT-Xent theo batch, **không** phải queue-based InfoNCE của PCL độc lập.
Mặc định `LAMBDA_CC=0.7`; đặt `--lambda_cc 0` sẽ tắt nhánh này (ablation).

### 4.3. Prototype loss (`L_PROTO`)

Với view `v ∈ {w,s}`, context projection `e_i^v`, mức clustering `m`, centroid
`p_j^m`, density `φ_j^m` và assignment target `a_i^m` của mẫu gốc, logits dự
kiến theo cấu trúc ProtoNCE trong repository là:

$$
u_{ij}^{v,m} = \frac{\operatorname{norm}(e_i^v)\cdot p_j^m}{\phi_j^m},
\qquad
\mathcal{L}_{proto}^{v,m}=\operatorname{CE}(u_i^{v,m}, a_i^m).
$$

Loss prototype được trung bình trên các mức clustering và hai view. Cả weak lẫn
strong view dự đoán **cùng assignment của mẫu gốc**, không tự phân cụm lại từng
view. Prototype/assignment được tính trong E-step và không học bằng gradient.

> Công thức trên mô tả mục tiêu mà model hybrid gọi đến; hiện tại lời gọi này
> chưa thực thi được vì thiếu hàm `prototype_nce`. `ProtoNCELoss` hiện có trong
> `losses/pcl_loss.py` có API nhận query/key/queue và không phải hàm cùng chữ ký
> được model hybrid gọi. Không nên xem phần này là xác nhận tích hợp đã chạy.

### 4.4. Tổng loss và warm-up

$$
\mathcal{L}_{total} =
\lambda_{TC}\mathcal{L}_{TC}+
\lambda_{CC}\mathcal{L}_{CC}+
\lambda_{proto}\mathcal{L}_{proto}.
$$

Trong các epoch warm-up, `L_PROTO=0`, nên model chỉ dùng TC và NT-Xent. Khi có
cluster, các trọng số mặc định là `λ_TC=1.0`, `λ_CC=0.7`, `λ_proto=1.0`.

## 5. E-step: phân cụm và density

Mỗi epoch sau warm-up:

1. Chuyển model sang `eval()` và tính context embedding đã chuẩn hóa cho toàn bộ
   mẫu gốc, theo đúng thứ tự dataset.
2. Chạy PyTorch k-means độc lập cho mỗi số cụm `K_m`, tối đa 20 vòng lặp Lloyd.
   Khởi tạo centroid từ các điểm ngẫu nhiên; cụm rỗng được khởi tạo lại bằng
   điểm dữ liệu ngẫu nhiên.
3. Tính assignment theo khoảng cách Euclidean tới centroid. Centroid được chuẩn
   hóa trước khi dùng trong loss.
4. Ước lượng density theo cluster size `Z_c` và khoảng cách trung bình tới
   centroid:

   $$
   \phi_c \propto
   \frac{\operatorname{mean}_{i\in c}\|x_i-\mu_c\|_2}
        {\log(Z_c+\alpha)}.
   $$

   Cụm có tối đa một điểm dùng giá trị density lớn nhất trong các cụm còn lại;
   với `K>2`, density được clip theo percentile 10–90. Cuối cùng scale để mean
   density của mỗi mức bằng `PROTO_TAU=0.2`.
5. Trong M-step, trainer dùng `idx` để lấy assignment của đúng mẫu trong batch.

### 5.1. Chọn số cụm

Mặc định `CLUSTER_SIZES=(200,100,50)`. Với `N` mẫu, các giá trị ứng viên là
`round(N / size)` cho từng size; sau đó clamp theo `MIN_CLUSTERS=2` và giới hạn
trên dựa trên `N//2`, loại trùng, rồi sắp xếp tăng dần. Có thể đặt trực tiếp
`--num_clusters K1 K2 ...` để dùng số cụm cố định; trainer vẫn chuẩn hóa danh
sách theo các giới hạn trên.

### 5.2. Không dùng nhãn hoạt động để train

Nếu file `.pt` có `labels`, trainer chỉ tính NMI giữa nhãn cụm và nhãn thật để
theo dõi. NMI không tham gia E-step, loss, optimizer hay chọn checkpoint. Nếu
không đọc được labels, pretraining vẫn được thiết kế để chạy và chỉ bỏ qua NMI.

## 6. Hyperparameter và mặc định

| Tham số | Mặc định | Ý nghĩa |
|---|---:|---|
| `backbone` | `standard` | Backbone qua `build_encoder`; phải trả `(B,128,T_out)`. |
| `epochs` | `60` | Số epoch pretraining cho mỗi dataset. |
| `batch_size` | `64` | Kích thước batch M-step. |
| `lr` | `3e-4` | Learning rate AdamW; không có schedule trong trainer này. |
| `weight_decay` | `3e-4` | Weight decay AdamW. |
| `TIMESTEPS` | `3` | Số bước tương lai trong TC. |
| `TC hidden/depth/heads/mlp` | `64/4/4/64` | Cấu hình Transformer trong TC. |
| `LAMBDA_TC` | `1.0` | Hệ số temporal contrast. |
| `LAMBDA_CC` | `0.7` | Hệ số NT-Xent; `--lambda_cc 0` để ablation. |
| `LAMBDA_PROTO` | `1.0` | Hệ số prototype loss; có thể ghi đè bằng `--lambda_proto`. |
| `CC_TEMPERATURE` | `0.2` | Temperature NT-Xent. |
| `PROTO_TAU` | `0.2` | Mean density mục tiêu cho từng mức prototype. |
| `ALPHA` | `10.0` | Làm mượt mẫu số `log(Z_c + alpha)` khi ước lượng density. |
| `CLUSTER_SIZES` | `(200,100,50)` | Mật độ cụm mục tiêu để suy ra nhiều giá trị `K`. |
| `KMEANS_ITERS` | `20` | Số vòng lặp tối đa cho k-means. |
| `WARMUP_EPOCHS` | `6` | Các epoch đầu chỉ chạy TS-TCC-style loss, chưa có prototype. |
| `MIN_T` | `0` | Mốc cắt nhỏ nhất của temporal context. |
| `GRAD_CLIP_MAX_NORM` | `2.0` | Giới hạn norm gradient sau backward. |
| `seed` | `42` | Seed cho PyTorch, NumPy và khởi tạo k-means theo epoch. |

Tham số CLI bổ sung gồm `--num_workers`, `--tag`, `--num_clusters`,
`--warmup_epochs`, `--min_t` và `--no_complexity`. Danh sách backbone cho phép
trong CLI hiện tại: `standard`, `tstcc`, `cnn_transformer`, `vit_1d`,
`cnn_lstm`, `cnn_lstm_il`, `tstcc_lstm`.

## 7. Huấn luyện và checkpoint

### 7.1. Một epoch

1. Nếu `epoch > warmup_epochs`, E-step cập nhật cluster từ model hiện tại.
2. Mỗi batch lấy weak/strong view và index, tính loss, backward, clip gradient
   theo norm tối đa 2.0, rồi cập nhật bằng AdamW.
3. DataLoader shuffle dữ liệu và bật `drop_last` khi số mẫu ít nhất bằng batch
   size. Nếu chạy CPU, CLI ép `num_workers=0`.
4. Trainer dừng nếu total loss có NaN/Inf.

Lưu ý: nếu `epochs <= warmup_epochs`, không có epoch prototype nào; kết quả sẽ
chỉ tương đương nhánh TC + NT-Xent. Muốn smoke-test cả E-step phải đặt
`epochs > warmup_epochs`.

### 7.2. Chọn checkpoint

Trainer lưu encoder ở **epoch cuối**, không chọn best theo training loss. Cluster
thay đổi giữa các epoch nên trainer chủ ý không dùng loss để chọn “best”. TC,
projection head và prototype không được lưu cho downstream.

```text
<output_root>/checkpoints/ssl_pretrain/tstcc_pcl/<dataset>/<backbone>[_<tag>]/
└── tstcc_pcl_<backbone>_encoder_pretrained_<dataset>.pt
```

`<output_root>` là thư mục repository trong lần chạy thông thường và
`/kaggle/working` khi script nhận diện Kaggle. Tag phải khớp giữa pretrain và
`--pretrain_tag` khi chạy few-shot.

### 7.3. Artifact được ghi

Trong cùng thư mục checkpoint, reporting tạo:

- `config.json`: dataset, backbone, `T_out`, khoảng `t`, hyperparameter, số cụm,
  optimizer, seed, device và phiên bản PyTorch.
- `training_log.csv`: loss từng epoch, thời gian E-step/epoch, thời gian chờ
  data, gradient norm, `proto_acc`, thống kê cụm và NMI nếu có nhãn.
- `loss_curve.png`: total/TC/NT-Xent/prototype loss, prototype accuracy,
  entropy ratio và NMI (nếu có).
- `pretrain_summary.json`: checkpoint, final metrics, thời gian train/E-step,
  data wait và peak VRAM (nếu CUDA).
- `complexity.json`: số tham số/MACs/latency nếu không truyền
  `--no_complexity`.

## 8. Few-shot cross-domain

Sau khi có encoder checkpoint hợp lệ, `run_few_shot.py` đọc method
`tstcc_pcl` và source checkpoint theo `--method`, `--backbone` và
`--pretrain_tag`. Các protocol:

- `full`: linear probing, đóng băng toàn bộ encoder;
- `partial:N`: mở `N` block cuối của encoder;
- `none`: full fine-tuning.

Downstream dùng dữ liệu `train`/`test` của target và bộ năm lớp chung. Output
được lưu dưới:

```text
outputs_evaluation/cross_k_shot/tstcc_pcl/<backbone>[_<tag>]/<source>_to_<target>/
```

Ví dụ cặp transfer một chiều sau khi pretrain `uci_har`:

```bash
python scripts/03_cross_domain/run_few_shot.py \
  --pairs uci_har:motion_sense \
  --method tstcc_pcl \
  --backbone standard \
  --pretrain_tag tstcc_pcl_full \
  --k_shots 10 30 50 100 150 \
  --epochs 40 \
  --seeds 42 100 2024 7 99 \
  --batch_size 16 \
  --freeze_modes full partial:1 none
```

Lệnh này phụ thuộc vào checkpoint pretrain đã tồn tại và blocker prototype-loss
đã được sửa.

## 9. Lệnh kiểm tra và benchmark

Các lệnh dùng chung từ thư mục gốc repository; cần cài dependencies và có dữ
liệu đã preprocess theo registry. Trong notebook, có thể chạy bằng cell
`%%bash` hoặc thêm `!` trước mỗi lệnh.

### 9.1. Self-test các primitive PCL

```bash
python losses/pcl_loss.py
python models/ssl/pcl/clustering.py
```

Các self-test này kiểm tra riêng `ProtoNCELoss` và k-means, **không** kiểm tra
model hybrid. Thành công của chúng không xử lý được import thiếu
`prototype_nce`.

### 9.2. Smoke test pretrain + downstream

Sau khi sửa blocker ở mục 12, smoke test sau kiểm tra warm-up, E-step ở epoch 2,
checkpoint và đường chạy few-shot:

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py \
  --backbone standard \
  --datasets uci_har \
  --epochs 2 \
  --warmup_epochs 1 \
  --batch_size 32 \
  --num_workers 0 \
  --tag tstcc_pcl_smoke

python scripts/03_cross_domain/run_few_shot.py \
  --pairs uci_har:motion_sense \
  --method tstcc_pcl \
  --backbone standard \
  --pretrain_tag tstcc_pcl_smoke \
  --k_shots 2 \
  --epochs 1 \
  --seeds 42 \
  --batch_size 10 \
  --freeze_modes full
```

Smoke test trên đây **chưa thể chạy với code nguyên trạng** do import `prototype_nce`
đang thiếu; đây không phải lệnh xác minh đã pass.

### 9.3. Pretrain đủ bốn dataset

Sau khi smoke test pass, pretrain độc lập theo từng source domain:

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py \
  --datasets uci_har motion_sense hhar_phone hhar_watch \
  --backbone standard \
  --epochs 60 \
  --warmup_epochs 6 \
  --batch_size 64 \
  --tag tstcc_pcl_full
```

Đảm bảo `dataset_all.pt` của cả bốn domain có sẵn. Nếu thiếu file, CLI hiện tại
in cảnh báo và bỏ qua dataset đó; cần kiểm tra log và checkpoint của từng domain,
không chỉ dựa vào dòng hoàn tất cuối script.

### 9.4. Toàn bộ 12 cặp chuyển giao có hướng

Bốn source × ba target khác source tạo 12 cặp. Chạy sau khi đã có đủ bốn
checkpoint cùng backbone/tag:

```bash
python scripts/03_cross_domain/run_few_shot.py \
  --pairs \
    uci_har:motion_sense uci_har:hhar_phone uci_har:hhar_watch \
    motion_sense:uci_har motion_sense:hhar_phone motion_sense:hhar_watch \
    hhar_phone:uci_har hhar_phone:motion_sense hhar_phone:hhar_watch \
    hhar_watch:uci_har hhar_watch:motion_sense hhar_watch:hhar_phone \
  --method tstcc_pcl \
  --backbone standard \
  --pretrain_tag tstcc_pcl_full \
  --k_shots 10 30 50 100 150 \
  --epochs 40 \
  --seeds 42 100 2024 7 99 \
  --batch_size 16 \
  --freeze_modes full partial:1 none
```

Benchmark này chạy mọi cặp, shot, seed và protocol đã liệt kê nên tốn tài
nguyên. Có thể giảm danh sách shot/seed/protocol để thử nghiệm nhỏ; nếu mục tiêu
là full benchmark thì giữ nguyên cả 12 cặp và bốn pretrain domain.

## 10. Cách đọc log và chẩn đoán

- `phase=warmup` và `loss_proto=0` là đúng trong các epoch đầu.
- Ở epoch `warmup_epochs+1` cần thấy E-step chạy, `phase=proto`, các cluster
  statistics và `proto_acc` có giá trị.
- `entropy_ratio_K*` là entropy kích thước cụm chia `ln(K)`; gần 1 thường có
  phân bố cụm đồng đều hơn, nhưng không tự nó chứng minh embedding tốt.
- `nmi_K*` chỉ xuất hiện định kỳ khi dữ liệu có labels; đây là metric chẩn đoán,
  không phải objective hoặc tiêu chí chọn checkpoint.
- `estep_time_sec` cho thời gian clustering/embedding, `data_time` cho thời gian
  chờ batch, `epoch_time_sec` cho thời gian epoch.
- `loss_total` là tổng có trọng số; không nên so sánh riêng giá trị prototype
  loss với cấu hình khác số mức cụm, density hoặc trọng số loss.

## 11. Checklist trước benchmark dài

1. Sửa và kiểm thử API prototype loss (mục 12) trước khi chạy script.
2. Kiểm tra đủ `dataset_all.pt` cho domain cần pretrain và đủ target
   `train`/`test` cho downstream.
3. Xác nhận `encoder_seq_len`, `t_samples_range`, `num_clusters` trong
   `config.json`; với `standard`, `T_out` hiện là 8.
4. Giữ `epochs > warmup_epochs` nếu muốn đánh giá prototype loss.
5. Dùng batch size lớn hơn 1; BatchNorm và NT-Xent không phù hợp smoke test với
   batch đơn mẫu.
6. Sau smoke pretrain, kiểm tra encoder checkpoint, `training_log.csv`,
   `pretrain_summary.json` và smoke downstream trước khi chạy toàn bộ benchmark.
7. Không nhầm checkpoint method `tstcc_pcl` với `tstcc`, `pcl` hoặc
   `tstcc_swav`; tag và backbone cũng phải trùng khi transfer.

## 12. Vấn đề cần xử lý trước khi chạy

### 12.1. Import `prototype_nce` chưa được định nghĩa

`models/ssl/hybrid/tstcc_pcl/tstcc_pcl_model.py` có:

```python
from losses.pcl_loss import prototype_nce
```

Nhưng `losses/pcl_loss.py` hiện định nghĩa class `ProtoNCELoss`, không định
nghĩa symbol cấp module `prototype_nce`. Tìm kiếm trong repository chỉ thấy
lời gọi từ `TSTCCPCLModel`, không thấy implementation của hàm đó. Khi có
dependency `torch`, import model/CLI vì vậy dự kiến dừng bằng `ImportError` trước
khi training bắt đầu. Runtime import không được xác nhận trong môi trường kiểm
tra hiện tại vì `torch` chưa cài.

Không thể sửa lỗi này chỉ bằng cách đổi tên `ProtoNCELoss`: API hiện tại của
class nhận `(q, k, queue, protos, cluster_ids, densities)` và tính cả instance
InfoNCE, trong khi model hybrid gọi `prototype_nce(q, protos, cluster_ids,
densities)` để nhận `(loss, accuracy)`. Hai interface/mục đích này khác nhau.
Trước benchmark, cần bổ sung/thiết kế hàm prototype-only phù hợp hoặc điều chỉnh
model để gọi API đúng, sau đó chạy test loss backward và end-to-end smoke test.

### 12.2. Trạng thái kiểm chứng

- Đã đối chiếu luồng và API bằng source; lệnh import model thất bại ở môi trường
  hiện tại trước khi tới kiểm tra symbol vì thiếu PyTorch.
- `python` không có trên `PATH` trong môi trường kiểm tra; `python3` có nhưng
  thiếu `torch`.
- Vì import blocker, chưa xác minh được smoke pretrain, checkpoint hoặc
  cross-domain cho `tstcc_pcl`. Không diễn giải lệnh trong mục 9 là đã chạy
  thành công.