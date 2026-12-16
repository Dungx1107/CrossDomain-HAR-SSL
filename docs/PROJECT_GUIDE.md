# Thiết kế và triển khai CrossDomain-HAR-SSL

Tài liệu mô tả code hiện có, quan hệ giữa các thành phần và cách đọc kết quả.
Các tham số là cấu hình hiện tại, không thay thế snapshot của run lịch sử.
Lệnh thực thi nằm trong [EXPERIMENTS](EXPERIMENTS.md); số liệu đã chạy nằm
trong [RESULTS](RESULTS.md).

## 1. Mục tiêu nghiên cứu

Dữ liệu cảm biến thay đổi theo người, vị trí đeo, hướng trục, phần cứng và
tiền xử lý. Mô hình nhận dạng hoạt động học ở một dataset không mặc nhiên
giữ hiệu năng khi sang dataset khác. Dự án khảo sát cách học encoder từ tín
hiệu nguồn, sau đó điều chỉnh nó bằng ít nhãn đích.

Các trục khảo sát gồm:

1. Objective SSL: temporal/contextual contrast, clustering, prototype hoặc masking.
2. Backbone: Standard CNN và các kiến trúc temporal bổ sung.
3. Mức cập nhật encoder: linear probing, partial FT, full FT.
4. Lượng nhãn đích: K mẫu cho từng lớp, không phải K mẫu tổng cộng.
5. Hướng source→target: các hướng được đánh giá riêng, không giả định đối xứng.
6. Mốc supervised: huấn luyện từ đầu với toàn bộ train của từng miền.

Dự án triển khai và kết hợp các cơ chế đã có; không mặc định mọi nhánh là
tái lập nguyên bản paper hoặc một thuật toán mới.

## 2. Dữ liệu và hợp đồng đầu vào

### 2.1. Bốn miền, năm lớp

Registry [DATASETS](../config/datasets/registry.py) đăng ký:

| Key | Cấu hình | Phân tách miền |
|---|---|---|
| `uci_har` | [UCIHARConfig](../config/datasets/uci_har_config.py) | Smartphone ở eo |
| `motion_sense` | [MotionSenseConfig](../config/datasets/motionsense_config.py) | iPhone, nhiều người và activity recording |
| `hhar_phone` | [HHARConfig](../config/datasets/hhar_config.py) | Nhánh điện thoại HHAR |
| `hhar_watch` | [HHARConfig](../config/datasets/hhar_config.py) | Nhánh đồng hồ HHAR |

Classifier downstream sử dụng nhãn `0 Walking`, `1 Upstairs`, `2 Downstairs`,
`3 Sitting`, `4 Standing`. Lớp thứ sáu của UCI/MS được giữ trong dữ liệu xử lý
nếu có nhưng bị loại khi downstream dùng 5 lớp. Một số objective SSL vẫn có
thể học từ các cửa sổ lớp thứ sáu; không đồng nhất taxonomy tiền huấn luyện
với taxonomy classifier.

### 2.2. File split

Mỗi miền có `train.pt`, `val.pt`, `test.pt`, `dataset_all.pt`, lưu dictionary:

| Trường | Ý nghĩa |
|---|---|
| `samples` | Cửa sổ tín hiệu; downstream chuyển về float32 `(N,6,128)` |
| `labels` | Nhãn nguyên theo cấu hình dataset, downstream giữ 0–4 |
| `subjects` | ID người dùng để kiểm tra giao subject, khi file có metadata này |

[load_data](../utils/data_io.py) lọc lớp, chuyển dtype và chuyển layout
`(N,128,6)` thành `(N,6,128)` khi cần. Hàm **không fit z-score/scaler chung**.

### 2.3. Tiền xử lý theo dataset

- **UCI-HAR:** [preprocess_uci_har](../scripts/00_preprocess/preprocess_uci_har.py)
  đọc các inertial signal đã được nguồn dữ liệu chia cửa sổ 128 mẫu; không
  tạo một chuỗi raw liên tục rồi window lại. Giữ test gốc và tách người 27–30
  từ train gốc làm val.
- **MotionSense:** [preprocess_motionsense](../scripts/00_preprocess/preprocess_motionsense.py)
  ghép `userAcceleration + gravity` với `rotationRate`; window 128, stride
  64 trên recording. Train người 1–14, val 15–18, test 19–24.
- **HHAR:** [preprocess_hhar](../scripts/00_preprocess/preprocess_hhar.py)
  xử lý hai stream acc/gyro, giới hạn khoảng thời gian giao, xử lý khoảng
  trống, low-pass Butterworth 10 Hz bậc 4 khi phù hợp, nội suy về 50 Hz,
  window 128/64. Train a,b,d,e,h; val f,g; test c,i. Xử lý phone/watch riêng.

Không mô tả toàn bộ dataset là đã được chuẩn hóa bằng cùng thống kê train.
Nhánh CrossHAR-style còn có normalization riêng trong dataset wrapper.
Chất lượng đồng bộ, cửa sổ qua ranh giới segment và khác biệt biên độ giữa
dataset cần được kiểm tra trước khi quy một mức suy giảm cho thuật toán.

### 2.4. Số mẫu downstream đã kiểm tra

Các số dưới đây sau lọc năm lớp, là snapshot của dữ liệu đã dùng cho supervised:

| Miền | Train | Val | Test |
|---|---:|---:|---:|
| UCI-HAR | 4.753 | 1.192 | 2.410 |
| MotionSense | 11.212 | 3.377 | 4.925 |
| HHAR-Phone | 25.345 | 9.650 | 10.404 |
| HHAR-Watch | 6.327 | 1.761 | 1.468 |

Các checksum và subject thực tế được lưu vào config của từng lượt supervised.
Nếu tiền xử lý lại hoặc thay đầu vào thì số mẫu có thể đổi; không tái sử dụng
output cũ như thể cùng thí nghiệm.

## 3. Kiến trúc encoder và classifier

### 3.1. Standard

[StandardSensorEncoder1D](../models/encoders/cnn1d.py) gồm:

| Block | Conv channels | Kernel | Sau MaxPool với input 128 timestep |
|---|---|---:|---|
| 1 | 6→32 | 7 | `(B,32,64)` |
| 2 | 32→64 | 5 | `(B,64,32)` |
| 3 | 64→96 | 5 | `(B,96,16)` |
| 4 | 96→128 | 3 | `(B,128,8)` |

Mỗi Conv dùng padding giữ chiều dài trước pooling, BatchNorm và ReLU.
Encoder trả **feature map**, không phải vector đã pooling.
[ClassifierHead](../models/heads/classifier.py) áp dụng dropout 0,2, lấy mean
theo thời gian khi input 3 chiều và linear `128→5`.
[HARClassifier](../models/har_classifier.py) ghép hai phần này. Tổng tham số
encoder + classifier supervised là **80.453**, không bao gồm module phụ SSL.

### 3.2. Backbone khảo sát

[build_encoder](../models/encoders/builder.py) còn hỗ trợ:

- `tstcc`: TS-TCC CNN ba block, khác Standard bốn block.
- `cnn_transformer`: tích chập kết hợp Transformer.
- `vit_1d`: patch embedding và Transformer một chiều.
- `cnn_lstm`: CNN rồi LSTM.
- `cnn_lstm_il`: LSTM xen vào các block CNN.
- `tstcc_lstm`: các stage Conv-LSTM theo nhánh khảo sát TS-TCC-LSTM.

Backbone LSTM và **TC-LSTM** là hai lựa chọn độc lập: một thay encoder, một
thay bộ tổng hợp context của temporal objective. Tag không tự chứng minh
module nào được bật; cần đọc config và CLI.

## 4. Các mục tiêu SSL

### 4.1. TS-TCC

Hai view weak/strong đi qua encoder dùng chung. Temporal Contrasting dự đoán
đặc trưng tương lai của view kia từ context quá khứ; Contextual Contrasting
phân biệt context tương ứng bằng NT-Xent. Dạng objective:

```text
L = lambda1 * L_temporal + lambda2 * L_contextual
```

[TSTCCConfig](../config/methods/tstcc_config.py) hiện dùng K dự đoán = 3,
hidden context 64, Transformer depth 4, 4 head, temperature 0,2,
`lambda1=1`, `lambda2=0.7`. Runner hỗ trợ TC Transformer, TC-LSTM hoặc
contrastive Transformer và augmentation original/FFT. Không thay K dự đoán
temporal bằng K-shot; đây là hai đại lượng khác nhau.

### 4.2. SwAV

Encoder và projection tạo embedding cho hai view. Similarity với prototype
được chuyển thành balanced assignment bằng Sinkhorn. Assignment của một
view làm mục tiêu dự đoán cho view kia. Bản standalone của dự án là hai
view/single-process, không mặc định multi-crop/distributed như mọi thiết lập
trong paper. Xem [SwAV](../document/ssl_implementation_docs/SWAV.md).

### 4.3. PCL

[PCL](../document/ssl_implementation_docs/PCL.md) kết hợp instance contrast với
ProtoNCE. Momentum encoder/queue hỗ trợ instance objective; E-step trích
embedding và phân cụm nhiều mức; M-step dùng prototype/density tương ứng.
Warm-up và cách suy số cụm nằm trong [PCLConfig](../config/methods/pcl_config.py).
Nhãn phục vụ NMI nếu có chỉ dùng theo dõi, không phải loss phân loại activity.

### 4.4. CrossHAR-style

Nhánh [crosshar](../models/ssl/hybrid/crosshar/) học bằng masked reconstruction
và contrastive regularization với các view cảm biến. Runner có thể mở rộng
theo hoán vị trục. Đây là implementation CrossHAR-style trong repository,
không phải cam kết triển khai đầy đủ teacher–student self-training của paper.
Runner lọc năm lớp bằng nhãn trước objective, nên cần ghi rõ nhãn đã được
dùng để chọn tập cửa sổ, dù không có supervised activity loss trong SSL.

### 4.5. Hai cấu hình lai

| Cấu hình | Giữ lại | Bổ sung/thay đổi |
|---|---|---|
| TS-TCC × SwAV | Encoder và Temporal Contrasting | Swapped prototype objective trên context; NT-Xent tùy trọng số |
| TS-TCC × PCL | Encoder, Temporal Contrasting và NT-Xent | Multi-level clustering và ProtoNCE trên context |

PCL context hybrid không đồng nhất với PCL standalone: không mặc định có
momentum encoder/queue giống nhánh standalone. Prototype trên context cũng
không đồng nghĩa thay classifier downstream bằng nearest-prototype.

## 5. Split pretraining: code hiện tại và run lịch sử

| Runner hiện tại | File nguồn đang đọc |
|---|---|
| [TS-TCC](../scripts/02_pretrain_ssl/run_pretrain_tstcc.py) | `DATASETS[name]["train"]` |
| [SwAV](../scripts/02_pretrain_ssl/run_pretrain_swav.py) | `ds_info["train"]` |
| [CrossHAR-style](../scripts/02_pretrain_ssl/run_pretrain_crosshar.py) | `DATASETS[name]["train"]` |
| [PCL](../scripts/02_pretrain_ssl/run_pretrain_pcl.py) | `DATASETS[name]["all"]` |
| [TS-TCC × SwAV](../scripts/02_pretrain_ssl/run_pretrain_tstcc_swav.py) | `DATASETS[name]["all"]` |
| [TS-TCC × PCL](../scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py) | `DATASETS[name]["all"]` |

Không có cờ chung `--split` cho cả sáu runner. Không thêm `--split all` vào
lệnh rồi giả định nó được hỗ trợ. Khi thiết kế đối chứng mới phải thống nhất
đầu vào rõ ràng; tài liệu này không thay đổi code hoặc tái gán ý nghĩa cho
checkpoint cũ. Kết quả lịch sử có nhóm train-source và all-source; snapshot
của chính checkpoint mới là căn cứ xác định điều kiện đã chạy.

## 6. Downstream K-shot

[run_few_shot](../scripts/03_cross_domain/run_few_shot.py) đọc target-train/test,
nạp encoder SSL của **nguồn**, khởi tạo classifier mới và lấy K mẫu/lớp bằng
[sample_k_shot](../utils/sampling.py). Với 5 lớp, K=100 thường là 500 cửa sổ
hỗ trợ; phải kiểm tra số mẫu thực tế nếu lớp không đủ.

| CLI freeze mode | Tên protocol trong output | Tham số encoder |
|---|---|---|
| `full` | `linear_probing` | Đóng băng |
| `partial:N` | `partial_Nblocks` | Mở N block cuối |
| `none` | `full_finetuning` | Mở toàn bộ |

Tên `full` mô tả mức **đóng băng**, không phải full fine-tuning. LP giữ
`requires_grad=False` nhưng trainer vẫn gọi train mode, nên BatchNorm có thể
cập nhật running statistics. Không gọi đây là frozen-feature tuyệt đối.

[Transfer trainer](../engines/transfer/finetune_trainer.py) dùng Adam, backbone
LR 1e-4, head LR 1e-3, weight decay 1e-4. Runner K-shot truyền `val_loader=None`:
không chọn epoch theo target-test, giữ epoch cuối. Diagnostic có val là một
thí nghiệm khác, không tự thay thế quy tắc lịch sử.

## 7. Supervised in-domain

[Runner supervised](../experiments/supervised_in_domain/run.py) dùng cùng
Standard + classifier nhưng khởi tạo ngẫu nhiên. Không nạp checkpoint SSL,
không lấy mẫu K-shot, không dùng dataset_all. Mỗi miền có train/val/test riêng.

- AdamW, LR 1e-3, WD 1e-4, batch 64, tối đa 100 epoch.
- Scheduler ReduceLROnPlateau theo val macro-F1, factor 0,5, patience 5.
- Best checkpoint: val macro-F1 cải thiện nghiêm ngặt; early stopping patience 15.
- Sau khi chọn checkpoint mới đánh giá test ở eval mode.
- Năm seed `42,100,2024,7,99`; split cố định, thay khởi tạo/shuffle/dropout.
- Preflight kiểm tra đủ split, shape, finite value, đủ 5 lớp và subject overlap.
- Config giữ checksum đầu vào/code. Không trộn output khi cấu hình đổi.
- Lượt đã hoàn tất được bỏ qua; lượt bị ngắt khởi động lại từ đầu, không resume optimizer.

Không dùng [baseline runner cũ](../scripts/01_baseline/run_train_baseline.py)
làm entry point chính: import config và trainer trong đó chưa khớp cấu trúc
hiện tại. Runner trong `experiments/supervised_in_domain` là đường chạy đã
được kiểm tra và dùng cho bảng năm seed.

## 8. Direct transfer source-only

[Runner direct](../experiments/direct_transfer/run.py) nạp SSL encoder, học
classifier/encoder bằng nhãn nguồn (mặc định 100/lớp hoặc toàn bộ train), rồi
giữ nguyên cả encoder và head để suy luận trên ba miền còn lại. Không học
target-train hoặc chọn epoch bằng target-val/test; mặc định 40 epoch cuối.

`source_test` là phép đo cùng miền nguồn, không phải kết quả cross-domain.
Công cụ so sánh direct/cross phải bỏ thư mục này và mọi cặp source=target.
Ngân sách 100/lớp ở **nguồn** khác 100/lớp ở **đích** trong K-shot.

## 9. Kết quả, provenance và đơn vị

- Summary JSON là nguồn chuẩn cho metric tổng hợp.
- Detailed seed hoặc predictions dùng xác minh và phân tích phân phối.
- Supervised summary/history dùng %, classification report sklearn dùng 0–1.
- SD tổng thể qua seed có `ddof=0`; SD không phải confidence interval.
- Với nhiều nguồn, tính một trung bình nguồn cho mỗi seed rồi lấy SD trên
  các trung bình đó; không lấy trung bình SD từng cặp.
- Trọng số encoder-only SSL khác checkpoint encoder+head supervised/direct.

Không đưa raw data, checkpoint và output lớn vào mã nguồn. Những số liệu
trình bày trong tài liệu là snapshot đã chạy, không bảo đảm một bản clone
chưa có dữ liệu/trọng số có thể tái tạo ngay các kết quả đó.
