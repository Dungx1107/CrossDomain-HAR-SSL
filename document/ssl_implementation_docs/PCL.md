# Tài liệu kỹ thuật: PCL (Prototypical Contrastive Learning)

> **Phạm vi.** Tài liệu mô tả implementation PCL hiện có trong repository
> `CrossDomain-HAR-SSL`, không khẳng định mọi chi tiết trùng khớp hoàn toàn với
> bài báo gốc. Runner hiện tại lấy split `train.pt` từ dataset registry; không
> mặc định dùng `dataset_all.pt` hay gộp train/val/test. Đường dẫn trong tài liệu
> tính từ thư mục gốc.

## 1. Tổng quan

### 1.1. Mục tiêu phương pháp

PCL trong dự án học biểu diễn cho chuỗi cảm biến không nhãn bằng cách kết hợp
hai tín hiệu tương phản:

- **Instance-level InfoNCE:** hai góc nhìn tăng cường của cùng một mẫu tạo thành
  cặp dương; các key được lưu trong hàng đợi là mẫu âm.
- **Prototype-level contrast:** biểu diễn được gán vào các cụm ở nhiều mức
  granularity. Mỗi cụm tạo một prototype và assignment của toàn bộ dữ liệu được
  dùng như pseudo-label trong mục tiêu ProtoNCE.

Các cụm được tính lại theo epoch bằng embedding của momentum encoder. Trong
`INSTANCE_WARMUP_EPOCHS` epoch đầu, trainer chỉ tối ưu InfoNCE để khởi tạo biểu
diễn trước khi dùng mục tiêu prototype.

### 1.2. Phạm vi và phân biệt lý thuyết với implementation

- **Tham chiếu lý thuyết:** PCL (Prototypical Contrastive Learning; config ghi
  Li et al., ICLR 2021), với ProtoNCE kết hợp instance contrast và prototype
  contrast.
- **Implementation đã xác minh:** backbone HAR, hai view weak/strong, momentum
  encoder, FIFO queue, PyTorch k-means nhiều mức và loss ProtoNCE. Sau pretrain,
  chỉ encoder được lưu để dùng downstream.
- **Khác với thiết lập bài báo được ghi nhận trong code:** trainer dùng AdamW và
  lịch learning rate warm-up/cosine; k-means viết bằng PyTorch thay vì FAISS;
  số cụm mặc định được suy ra từ kích thước dữ liệu HAR; và số negative prototype
  không vượt quá số cụm khả dụng. Đây là các lựa chọn của repository, không nên
  xem là mặc định của bài báo.
- **Nhãn hoạt động:** không tham gia tính loss, clustering hay cập nhật model.
  Nếu file dữ liệu có nhãn, nhãn chỉ được dùng để tính NMI theo dõi chất lượng
  cụm.

### 1.3. Pipeline tổng thể

```text
source/train.pt (samples; nhãn tùy chọn, chỉ phục vụ theo dõi NMI)
        |
        v
PCLDatasetWrapper: weak view, strong view, sample index
        |
        +--> query encoder + projection --> q (có gradient)
        `--> momentum encoder + projection --> k (không gradient)
                       |
                       +--> InfoNCE với positive k và negative queue
                       |
       sau warm-up: E-step trên toàn bộ mẫu gốc bằng momentum encoder
                       |
               multi-level PyTorch k-means
                       |
                       v
        ProtoNCE = InfoNCE + prototype cross-entropy trung bình
                       |
                AdamW cập nhật query encoder
                EMA cập nhật momentum encoder
                enqueue key vào FIFO queue
                       |
                       v
        lưu encoder cuối cùng để transfer / few-shot
```

## 2. Bản đồ mã nguồn

| Thành phần | File / symbol | Vai trò |
|---|---|---|
| CLI pretraining | `scripts/02_pretrain_ssl/run_pretrain_pcl.py::main` | Đọc tham số, tra dataset registry và gọi trainer cho từng dataset. |
| Cấu hình | `config/methods/pcl_config.py::PCLConfig` | Tham số mặc định cho embedding, ProtoNCE, clustering, momentum và training. |
| Dataset wrapper | `datasets/pcl_dataset.py::PCLDatasetWrapper` | Trả `(x_weak, x_strong, idx)`; cung cấp mẫu gốc cho E-step. |
| Sinh hai view | `datasets/contrastive_dataset.py::ContrastiveDatasetWrapper` | Đọc `samples`, bỏ nhãn khỏi dữ liệu train và gọi augmentation TS-TCC. |
| Augmentation | `models/ssl/tstcc/augmentations.py::TS_TCC_Augmentation` | Sinh weak/strong view cho mỗi mẫu. |
| Mô hình | `models/ssl/pcl/pcl_model.py::PCLModel` | Query encoder, momentum encoder, projection head và queue. |
| Clustering | `models/ssl/pcl/clustering.py::run_kmeans` | E-step: phân cụm nhiều mức, tính density và thống kê cụm. |
| Loss | `losses/pcl_loss.py::ProtoNCELoss` | Instance InfoNCE và prototype cross-entropy. |
| Trainer | `engines/pretrain_ssl/pcl/pcl_trainer.py::train_pcl_encoder` | E-step/M-step, optimizer, lịch học, checkpoint và metrics. |
| Báo cáo | `engines/pretrain_ssl/pcl/pcl_reporting.py` | Lưu config, summary, CSV, biểu đồ và complexity tùy chọn. |
| Checkpoint path | `utils/checkpoint_paths.py` | Tạo đường dẫn checkpoint dùng chung với downstream. |
| Few-shot downstream | `scripts/03_cross_domain/run_few_shot.py` | Nạp encoder PCL theo `--method pcl`, sau đó fine-tune/linear probing trên target. |

## 3. Luồng dữ liệu và các thành phần model

Với batch kích thước `B`, số kênh `C`, độ dài chuỗi `T`, chiều feature `F` và
chiều projection `D`:

1. **Nạp dữ liệu:** `run_pretrain_pcl.py` lấy `DATASETS[name]["train"]` từ
   `config/datasets/registry.py`; wrapper đọc tensor `samples` từ file `.pt` hoặc tensor đã
   truyền vào. `ContrastiveDatasetWrapper` sinh hai view `(x_weak, x_strong)`;
   `PCLDatasetWrapper` thêm `idx` để trainer tra assignment của đúng mẫu trong
   batch. Dạng input mà augmentation/backbone thường dùng là `(B, 6, 128)`.
2. **Query branch:** backbone trả `(B, F)` hoặc `(B, F, T')`. Nếu đầu ra 3D,
   `AdaptiveAvgPool1d(1)` gộp chiều thời gian. Projection head chuyển feature
   sang `(B, D)` và chuẩn hóa L2 để thu `q`.
3. **Momentum/key branch:** có kiến trúc ban đầu giống query, nhưng tham số được
   cập nhật bằng EMA và không nhận gradient. View thứ hai qua nhánh này tạo `k`
   có shape `(B, D)`.
4. **Queue:** buffer `(Q, D)` lưu key từ các batch trước làm mẫu âm cho
   InfoNCE. Sau mỗi bước optimizer, key mới được đưa vào queue FIFO; con trỏ
   quay vòng và ghi đè các key cũ nhất. Runner giới hạn `Q` theo số mẫu trong
   source train split (`N`), rồi làm
   tròn xuống bội số batch size (nhưng không nhỏ hơn một batch):
   `Q = max(B, floor(min(Q_requested,N)/B) * B)`.
5. **E-step:** ở đầu mỗi epoch sau warm-up, momentum encoder chạy ở chế độ eval
   trên toàn bộ mẫu gốc. Embedding được gom cụm riêng cho từng `K_m`; kết quả
   gồm centroid, assignment theo thứ tự dataset, density và kích thước cụm.
6. **M-step:** mỗi batch dùng `idx` để lấy pseudo-label tương ứng từ từng mức
   clustering, tính loss, cập nhật query branch rồi enqueue `k`.

> `raw_samples()` trong `PCLDatasetWrapper` đổi `(N, 128, 6)` thành `(N, 6,
> 128)` cho E-step. Phần sinh view của lớp cha lấy nguyên `samples[idx]`, nên dữ
> liệu đưa vào training augmentation cũng cần ở layout mà augmentation mong đợi
> (thông thường `(N, 6, 128)`). Kiểm tra layout của `.pt` nếu gặp lỗi shape.

### 3.1. Backbone được runner hỗ trợ

CLI PCL nhận bảy backbone; tất cả phải cho 128 feature channels theo
`PCLConfig.FEATURE_DIM`. Nếu encoder trả sequence `(B,F,T')`, PCL gộp trục thời
gian bằng `AdaptiveAvgPool1d(1)` trước projection head.

| `--backbone` | Encoder | Đặc điểm |
|---|---|---|
| `standard` | `StandardSensorEncoder1D` | CNN 1D chuẩn, mặc định. |
| `tstcc` | `TSTCCEncoder` | CNN 3 block của TS-TCC. |
| `cnn_transformer` | `CNNTransformerEncoder` | CNN + Transformer. |
| `vit_1d` | `ViT1DEncoder` | Patch embedding + Transformer 1D. |
| `cnn_lstm` | `CNNLSTMEncoder` | CNN rồi LSTM một chiều. |
| `cnn_lstm_il` | `InterleavedCNNLSTMEncoder` | LSTM một chiều đan sau các block CNN. |
| `tstcc_lstm` | `TSTCCLSTMEncoder` | CNN kiểu TS-TCC với LSTM một chiều sau mỗi block. |

Mọi lựa chọn đều dùng cùng PCL projection dimension `64`; chọn backbone không
đổi clustering, loss hay số epoch mặc định.

Query và momentum branches dùng projection head cùng kiến trúc:
`Linear(128,128) → BatchNorm1d → ReLU → Linear(128,64) → L2 normalize`.
Momentum encoder/head là bản deepcopy, không có gradient; mỗi batch cập nhật
trọng số bằng EMA `m=0.999` trước khi tính key.

### 3.2. Hai view dùng trong train

PCL gọi `TS_TCC_Augmentation` online cho từng sample:

| Branch | View | Augmentation |
|---|---|---|
| Query (mặc định) | Strong | Permutation ngẫu nhiên tối đa 5 segment, sau đó Gaussian jitter `sigma=0.8`. |
| Momentum key | Weak | Scaling mỗi timestep bởi factor `N(loc=2.0, sigma=1.1)`, dùng chung trên 6 channel tại timestep đó. |

`QUERY_VIEW="weak"` đảo hai nhánh. Các giá trị augmentation không được điều
khiển bởi CLI PCL hiện tại.

## 4. ProtoNCE và clustering

### 4.1. Instance-level InfoNCE

Gọi `q_i` là query của mẫu `i`, `k_i` là key dương cùng mẫu và `Q` là queue các
key âm. Các embedding đã chuẩn hóa L2 nên dot product là cosine similarity:

$$
L_{inst} = -\frac{1}{B}\sum_i \log
\frac{\exp(q_i^\top k_i / \tau)}
{\exp(q_i^\top k_i / \tau) + \sum_{u\in Q}\exp(q_i^\top u / \tau)}.
$$

Trong code, positive nằm ở cột đầu tiên của logits; các phần tử trong queue là
negative. `TAU` mặc định là `0.2`.

### 4.2. Prototype-level contrast

Ở mức clustering `m`, `c_j^m` là prototype thứ `j`, `s_i^m` là assignment của
mẫu `i`, và `φ_j^m` là density/temperature của prototype đó. Loss ở mỗi mức là
cross-entropy trên các cột được chọn. Mặc định `PROTO_MODE="reference"` theo [Salesforce](https://github.com/salesforce/PCL/blob/30682fe/pcl/builder.py): B cột đầu theo thứ tự mẫu, giữ cả ID trùng; lấy thêm tối đa `queue_size` cụm ngoài batch không hoàn lại. Target là chỉ số hàng i. Tổng theo j bên dưới tính cả cột trùng. Với `"full"`, mỗi cụm có một cột và target là ID cụm:

$$
L_{proto}^{m} = -\frac{1}{B}\sum_i \log
\frac{\exp(q_i^\top c_{s_i^m}^{m}/\phi_{s_i^m}^{m})}
{\sum_j \exp(q_i^\top c_j^{m}/\phi_j^{m})}.
$$

Với `M` mức clustering:

$$
L_{ProtoNCE} = L_{inst} + \frac{1}{M}\sum_{m=1}^{M} L_{proto}^{m}.
$$

Trong warm-up, chưa có prototype nên loss chỉ là `L_inst`.

### 4.3. E-step: multi-level k-means và density

- Số cụm được mặc định suy ra từ số mẫu `N` và kích thước cụm trung bình
  `CLUSTER_SIZES=(200, 100, 50)`: mỗi mức tính `round(N / size_m)`, giới hạn
  theo `MIN_CLUSTERS` và số mẫu, sau đó loại giá trị trùng và sắp xếp tăng dần.
  Có thể truyền `--num_clusters` để đặt trực tiếp `K` cho các mức.
- K-means Lloyd chạy `KMEANS_N_INIT=5` lần, mỗi lần `KMEANS_ITERS=20` vòng; chọn tổng bình phương khoảng cách nhỏ nhất. Khoảng cách gán cụm là L2; các
  centroid rỗng được khởi tạo lại từ điểm dữ liệu ngẫu nhiên.
- Density được tính từ khoảng cách L2 trung bình tới centroid chia cho
  `log(Z_c + ALPHA)`, với `Z_c` là kích thước cụm. Cụm có tối đa một điểm dùng
  density lớn nhất của cụm còn lại; density có thể được cắt theo percentile
  `(10, 90)` rồi chặn dưới bằng epsilon của dtype và chuẩn hóa để trung bình bằng `TAU`. Nếu mọi khoảng cách bằng 0, mọi density bằng `TAU`.
- Centroid được chuẩn hóa L2 trước khi dùng trong loss. `idx` đảm bảo assignment
  tính trên toàn dataset được tra đúng cho các batch đã shuffle.

## 5. Cấu hình mặc định

Các giá trị dưới đây được đọc từ `config/methods/pcl_config.py`; tham số CLI có
thể ghi đè một phần cấu hình:

| Tham số | Mặc định | Ý nghĩa |
|---|---:|---|
| `FEATURE_DIM` | `128` | Số chiều feature backbone; phải khớp output thực của encoder sau pooling. |
| `PROJECTION_DIM` | `64` | Chiều embedding dùng cho contrastive loss và prototype. |
| `TAU` | `0.2` | Nhiệt độ InfoNCE và mức density trung bình. |
| `ALPHA` | `10.0` | Làm trơn công thức density theo kích thước cụm. |
| `CLUSTER_SIZES` | `(200, 100, 50)` | Kích thước cụm trung bình tham chiếu để suy ra số cụm. |
| `MIN_CLUSTERS` | `2` | Số cụm nhỏ nhất; `K` còn bị chặn tối đa ở khoảng `N/2`. |
| `KMEANS_ITERS` | `20` | Số vòng Lloyd trong mỗi E-step. |
| `KMEANS_N_INIT` | `5` | Số khởi tạo; giữ nghiệm có tổng bình phương khoảng cách thấp nhất. |
| `DENSITY_CLAMP_PERCENTILES` | `(10, 90)` | Cắt density theo percentile trước chuẩn hóa. |
| `PROTO_MODE` | `"reference"` | Chọn các cột prototype theo cách tương thích reference; `"full"` là ablation dùng mọi centroid. |
| `MOMENTUM` | `0.999` | Hệ số EMA cho momentum encoder. |
| `QUEUE_SIZE` | `4096` | Kích thước queue trước khi điều chỉnh theo dataset/batch. |
| `EPOCHS`, `BATCH_SIZE` | `60`, `64` | Số epoch và batch size mặc định. |
| `LEARNING_RATE`, `WEIGHT_DECAY` | `3e-4`, `1e-4` | AdamW; bias và tham số norm không dùng weight decay. |
| `LR_WARMUP_EPOCHS` | `5` | Warm-up learning rate, độc lập với warm-up instance. |
| `INSTANCE_WARMUP_EPOCHS` | `6` | Số epoch chỉ dùng InfoNCE, chưa chạy E-step. |
| `QUERY_VIEW` | `strong` | View query; view còn lại đi qua momentum encoder. |
| `SEED` | `42` | Seed PyTorch, NumPy và khởi tạo k-means. |

`QUEUE_SIZE` sau khi điều chỉnh được dùng cả làm số key âm của InfoNCE và giới
hạn tối đa số negative prototypes trong `PROTO_MODE="reference"`. `K_m` thực tế,
queue size sau điều chỉnh và các tham số run đều được ghi vào `manifest.json`.

## 6. Chạy pretraining

Script lấy `DATASETS[name]["train"]` theo key trong
`config/datasets/registry.py`; mặc định chạy các key `uci_har`, `motion_sense`,
`hhar_phone`, `hhar_watch`. PCL hiện tại **không nạp `dataset_all.pt`** trong
runner chuẩn. Nhãn trong `train.pt` chỉ được dùng để tính NMI định kỳ; loss,
E-step và cập nhật model chỉ dùng samples. Vì vậy checkpoint PCL này dùng
source train split; không gộp cả train/validation/test vào SSL pretraining.

Ví dụ chạy một dataset với thiết lập mặc định:

```bash
python scripts/02_pretrain_ssl/run_pretrain_pcl.py \
  --datasets uci_har \
  --backbone standard
```

Ví dụ tùy chỉnh epoch, batch, warm-up, queue và tag để phân biệt lần chạy:

```bash
python scripts/02_pretrain_ssl/run_pretrain_pcl.py \
  --datasets uci_har motion_sense \
  --backbone standard \
  --epochs 60 \
  --batch_size 64 \
  --warmup_epochs 6 \
  --queue_size 4096 \
  --tag exp01 \
  --device cuda
```

`--backbone` nhận các lựa chọn được khai báo trong CLI: `tstcc`, `standard`,
`cnn_transformer`, `vit_1d`, `cnn_lstm`, `cnn_lstm_il`, `tstcc_lstm`. Có thể xem
toàn bộ tham số và lựa chọn hiện hành bằng:

```bash
python scripts/02_pretrain_ssl/run_pretrain_pcl.py --help
```

Lưu ý: nếu `epochs <= warmup_epochs`, toàn bộ run chỉ tối ưu InfoNCE và không có
pha prototype. `--num_clusters 50 100 200` đặt số cụm cố định cho các mức; nếu
bỏ qua tham số này, số cụm được suy từ `N` và `CLUSTER_SIZES`.

## 7. Checkpoint, artifacts và downstream

### 7.1. Artifacts pretraining

Đường dẫn checkpoint theo quy ước chung:

```text
checkpoints/ssl_pretrain/pcl/base/<backbone>/<dataset>/<tag-or-default>/encoder.pt
```

Ví dụ với `uci_har`, backbone `standard` và tag `exp01`:

```text
checkpoints/ssl_pretrain/pcl/base/standard/uci_har/exp01/encoder.pt
```

Thư mục run còn có thể chứa:

| File | Nội dung |
|---|---|
| `manifest.json` | Tham số run, số cụm thực tế, dữ liệu, thiết bị và seed. |
| `training_summary.json` | Checkpoint, loss cuối, thời gian train/E-step và peak VRAM nếu dùng CUDA. |
| `history.csv` | Loss, accuracy, thời gian, thống kê cụm và NMI nếu có nhãn. |
| `loss_curve.png` | Đồ thị loss, accuracy, entropy cụm và NMI (nếu khả dụng). |
| `complexity.json` | Độ phức tạp encoder nếu đo được. |

Checkpoint chỉ là `model.encoder.state_dict()` của epoch cuối. Momentum encoder,
projection head, queue, prototype và optimizer không được lưu trong checkpoint
này. Trainer không chọn checkpoint tốt nhất theo loss: assignment/prototype
được tính lại mỗi epoch nên loss giữa các epoch không trực tiếp tương đương.

### 7.2. Few-shot cross-domain

`scripts/03_cross_domain/run_few_shot.py` hỗ trợ `--method pcl`. Ví dụ dùng
checkpoint PCL của `uci_har` làm source cho `motion_sense`:

```bash
python scripts/03_cross_domain/run_few_shot.py \
  --pairs uci_har:motion_sense \
  --method pcl \
  --backbone standard \
  --pretrain_tag exp01 \
  --k_shots 10 30 50 \
  --freeze_modes full partial:1 none
```

`--pretrain_tag` phải trùng `--tag` lúc pretraining; nếu không dùng tag thì bỏ
tham số này. Downstream nạp encoder checkpoint, sau đó dùng target-domain labels
cho linear probing/fine-tuning theo `--freeze_modes`; đây là bước transfer có
giám sát, tách biệt với PCL pretraining.

## 8. Lệnh test nhanh và chạy toàn bộ benchmark

Các lệnh dưới đây dùng từ thư mục gốc repository, không phụ thuộc môi trường
chạy. Đảm bảo dependencies đã cài và dữ liệu đã preprocess theo đường dẫn trong
`config/datasets/registry.py` cùng cấu hình đường dẫn dữ liệu. Trong notebook,
có thể chạy các lệnh bằng cell `%%bash` hoặc thêm `!` trước mỗi lệnh.

### 8.1. Kiểm tra nhanh các thành phần PCL

Hai module có self-test độc lập:

```bash
python losses/pcl_loss.py
python models/ssl/pcl/clustering.py
```

### 8.2. Smoke test pretrain và cross-domain

Smoke test chạy pretrain ngắn trên `uci_har/train.pt`, sau đó kiểm tra chuyển
giao sang `motion_sense`. Epoch thứ hai bắt đầu sử dụng prototype loss:

```bash
python scripts/02_pretrain_ssl/run_pretrain_pcl.py \
  --datasets uci_har \
  --backbone standard \
  --epochs 2 \
  --warmup_epochs 1 \
  --batch_size 64 \
  --queue_size 128 \
  --num_clusters 2 \
  --num_workers 0 

python scripts/03_cross_domain/run_few_shot.py \
  --pairs uci_har:motion_sense \
  --method pcl \
  --backbone standard \
  --k_shots 2 \
  --epochs 1 \
  --batch_size 10 \
  --seeds 42 \
  --freeze_modes full
```

### 8.3. Chạy toàn bộ pretrain và 12 cặp chuyển giao

Full benchmark pretrain độc lập trên cả bốn domain rồi dùng từng checkpoint
source cho ba target còn lại. Bốn domain sinh `4 × 3 = 12` cặp chuyển giao có
hướng; tag trong `--pretrain_tag` phải trùng chính xác với `--tag` lúc pretrain.
Đảm bảo file `train.pt` của mỗi source domain đều khả dụng; downstream cần các
split target tương ứng theo protocol few-shot.

```bash
python scripts/02_pretrain_ssl/run_pretrain_pcl.py \
  --datasets uci_har motion_sense hhar_phone hhar_watch \
  --backbone standard \
  --epochs 60 \
  --batch_size 64 \
  --warmup_epochs 6 \

python scripts/03_cross_domain/run_few_shot.py \
  --pairs \
    uci_har:motion_sense uci_har:hhar_phone uci_har:hhar_watch \
    motion_sense:uci_har motion_sense:hhar_phone motion_sense:hhar_watch \
    hhar_phone:uci_har hhar_phone:motion_sense hhar_phone:hhar_watch \
    hhar_watch:uci_har hhar_watch:motion_sense hhar_watch:hhar_phone \
  --method pcl \
  --backbone standard \
  --k_shots 10 30 50 80 100 120 150 \
  --epochs 40 \
  --seeds 42 100 2024 7 99 \
  --batch_size 16 \
  --freeze_modes full none
```

Đây là benchmark tốn tài nguyên: pretrain thực hiện đủ 60 epoch cho từng domain;
cross-domain đánh giá mọi cặp theo từng số shot, seed và chế độ fine-tuning. Có
thể giảm `--k_shots`, `--seeds` hoặc `--freeze_modes` để chạy một benchmark nhỏ
hơn, nhưng cần giữ đủ danh sách `--datasets` và `--pairs` nếu mục tiêu là chạy
đầy đủ bốn pretrain và 12 cặp chuyển giao.

## 9. Theo dõi và lưu ý khi đọc kết quả

- `loss_total = loss_inst + loss_proto`; trong các epoch warm-up, `loss_proto`
  bằng 0. `inst_acc` đo tỷ lệ positive key đứng đầu InfoNCE logits; `proto_acc`
  là accuracy theo cột target, trung bình trên các mức. Ở chế độ reference, cột trùng có cùng điểm nên chỉ số này không phải accuracy theo ID cụm.
- `entropy_ratio_K*` là entropy phân phối kích thước cụm chia `ln(K)`; giá trị
  gần 1 biểu thị kích thước cụm tương đối đều, thấp hơn có thể cho thấy phân bố
  lệch hoặc cụm bị collapse. Xem thêm `size_min`, `size_max`, `num_empty`.
- `nmi_K*` chỉ được tính định kỳ (mặc định mỗi 5 epoch, cùng epoch đầu tiên có
  prototype và epoch cuối) khi file dữ liệu có nhãn đúng số lượng mẫu. NMI là
  metric theo dõi, không phải tiêu chí tối ưu hay chọn checkpoint.
- E-step trích embedding toàn dataset mỗi epoch sau warm-up nên tăng chi phí
  thời gian; log có `estep_time_sec` để tách phần thời gian này khỏi M-step.
- PCL dùng một GPU/process theo implementation hiện tại; momentum branch không
  có shuffle BatchNorm như một số biến thể MoCo. Khi thay backbone hoặc layout
  dữ liệu, kiểm tra `FEATURE_DIM`, shape đầu vào và thống kê `inst_acc`.

## 10. Tham chiếu trong repository

- [Tài liệu TS-TCC × SwAV](TSTCC_SWAV.md)
- [Tài liệu CrossHAR](CROSSHAR.md)
- Cấu hình: `config/methods/pcl_config.py`
- Trainer: `engines/pretrain_ssl/pcl/pcl_trainer.py`
- Loss: `losses/pcl_loss.py`