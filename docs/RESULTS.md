# Kết quả thực nghiệm và quy tắc đối chiếu

Số liệu dưới đây là snapshot các kết quả đã lưu trong workspace, không phải
cam kết hiệu năng cho mọi môi trường hoặc mọi split. Dataset, checkpoint
và file output lớn được cung cấp riêng với mã nguồn.

## 1. Supervised in-domain: Standard, full labels

**20 mô hình = 4 miền × 5 seed**: `42, 100, 2024, 7, 99`.
Khởi tạo toàn bộ encoder/head ngẫu nhiên; học toàn bộ train cùng miền;
chọn checkpoint theo val macro-F1; suy luận test sau khi chọn checkpoint.
Không SSL checkpoint, không lấy mẫu K-shot và không gộp train với val/test.

### 1.1. Mean ± SD qua năm seed

Tất cả metric dùng %, SD tổng thể `ddof=0`, không phải standard error hoặc CI.

| Miền | Macro-F1 test | Accuracy test |
|---|---:|---:|
| UCI-HAR | **92.32 ± 0.84** | 92.09 ± 0.86 |
| MotionSense | **83.33 ± 4.07** | 86.51 ± 2.96 |
| HHAR-Phone | **83.15 ± 3.16** | 83.57 ± 3.06 |
| HHAR-Watch | **45.26 ± 5.64** | 49.33 ± 3.81 |

### 1.2. Giá trị từng seed

| Miền | 42 | 100 | 2024 | 7 | 99 |
|---|---:|---:|---:|---:|---:|
| UCI-HAR | 93.06 | 92.47 | 91.56 | 91.16 | 93.34 |
| MotionSense | 84.73 | 85.09 | 84.90 | 86.62 | 75.31 |
| HHAR-Phone | 80.08 | 80.85 | 87.11 | 80.78 | 86.89 |
| HHAR-Watch | 43.53 | 37.32 | 53.64 | 42.57 | 49.21 |

Seed 99 của MotionSense không bị loại khỏi mean vì thấp hơn các seed còn
lại. HHAR-Watch có SD >5 điểm phần trăm; một lượt đơn lẻ không đại diện tốt
cho độ biến thiên của miền này. SD phản ánh điều kiện ngẫu nhiên của training
trên **split cố định**, không phản ánh biến thiên do chia lại người dùng.

### 1.3. Cấu hình và thời gian

Standard + classifier có 80.453 tham số có thể học. Optimizer AdamW, LR 1e-3,
weight decay 1e-4, batch 64; tối đa 100 epoch, early stopping patience 15;
scheduler val F1 factor 0,5/patience 5. GPU của đợt này là RTX 2050.

| Miền | Epoch thực chạy qua 5 seed | Train + val trung bình (giây) |
|---|---:|---:|
| UCI-HAR | 19–38 | 6.75 |
| MotionSense | 19–53 | 16.77 |
| HHAR-Phone | 18–31 | 35.41 |
| HHAR-Watch | 19–30 | 7.62 |

Timer training bao gồm vòng train/val và ghi best checkpoint; không bao gồm
preprocessing, đọc/kiểm tra toàn bộ dữ liệu, import môi trường hay vẽ hình
sau training. Không xem các số này là thời gian end-to-end hoặc so tốc độ
với tiền huấn luyện SSL trên phần cứng khác.

Chạy nhanh là phù hợp với mô hình nhỏ, cửa sổ 6×128, dữ liệu xử lý sẵn,
GPU và dừng sớm; không phải vì bỏ qua val/test.

### 1.4. Nguồn và kiểm chứng

Nguồn gốc theo miền/seed:

```text
outputs_evaluation/supervised_in_domain/standard/<domain>/seed_<seed>/
  config.json
  training_history.csv
  test_predictions.npz
  test_summary.json
```

`test_summary.json` giữ metric chưa làm tròn. Mean/std tính từ năm giá trị
này, không từ bảng hai chữ số. Đã kiểm tra epoch được chọn có val F1 cao
nhất, F1 từ saved predictions khớp summary, số mẫu đúng và config/checksum
nhất quán giữa seed.

Tái tạo bảng và hình không train lại:

```bash
python experiments/supervised_in_domain/aggregate.py
```

Xem [runner và hướng dẫn](../experiments/supervised_in_domain/README.md).

## 2. So với SSL cross-domain 100-shot

### 2.1. Điều kiện đối chiếu

- Sáu cấu hình **Standard**, `full_finetuning`, K=100 mẫu/lớp ở target-train.
- Tag lịch sử: `tstcc/standard_ts3`, `swav/standard_bs64`; bốn method còn
  lại dùng `standard`.
- Mỗi ô SSL dùng **3/3 nguồn đối ứng** với miền đích, chung giữa sáu method.
- Cùng năm mã seed; đây không phải thiết kế statistical paired test vì
  supervised và K-shot có các nguồn biến thiên khác nhau.
- Mean SSL: trung bình đều các mean nguồn từ summary. SD: với mỗi seed
  tính trung bình ba nguồn rồi lấy SD trên năm trung bình đó.
- Supervised được tính một lần theo đích, không sao chép thành ba lượt
  độc lập để khớp số nguồn.

### 2.2. Macro-F1 (%)

| Cấu hình | UCI-HAR | MotionSense | HHAR-Phone | HHAR-Watch |
|---|---:|---:|---:|---:|
| **Supervised full-label** | **92.32 ± 0.84** | **83.33 ± 4.07** | **83.15 ± 3.16** | **45.26 ± 5.64** |
| TS-TCC | 91.79 ± 0.51 | 82.95 ± 1.60 | 72.82 ± 2.85 | 40.10 ± 2.70 |
| SwAV | 90.83 ± 0.46 | 82.57 ± 2.07 | 72.39 ± 2.59 | 35.34 ± 2.48 |
| PCL | 91.70 ± 0.56 | 81.49 ± 2.37 | 71.03 ± 3.13 | 37.94 ± 3.32 |
| CrossHAR-style | 91.27 ± 0.67 | 77.45 ± 1.87 | 71.50 ± 1.31 | 39.80 ± 2.09 |
| TS-TCC × SwAV | 91.61 ± 0.55 | 82.98 ± 1.61 | 71.92 ± 1.86 | 38.35 ± 3.61 |
| TS-TCC × PCL | 91.42 ± 0.56 | 81.62 ± 2.24 | 73.64 ± 3.37 | 37.39 ± 2.91 |

Ở UCI/MS, một số cấu hình SSL 100-shot có mean gần mốc supervised full-label.
Ở HP, khoảng cách vẫn lớn hơn. Đây là **mô tả mức điểm quan sát**, không
phải chứng minh ngang hiệu năng có ý nghĩa thống kê hoặc hiệu quả nhãn đã
được cô lập.

### 2.3. Không diễn giải bảng thành trần hoặc đối chứng công bằng tuyệt đối

Supervised dùng toàn bộ train có nhãn và chọn epoch bằng val. K-shot dùng
ít nhãn đích, có dữ liệu SSL nguồn và giữ epoch cuối theo protocol lịch sử.
Khác biệt mean vì vậy có thể do nhiều yếu tố đồng thời. Baseline full-label
không bảo đảm là giới hạn trên; không suy ra mọi chuyển giao phải thấp hơn
nó. Scratch K-shot cùng tập hỗ trợ và cùng checkpoint selection chưa được
thực hiện trong đợt này.

Nguồn SSL vẫn có giới hạn: snapshot all-source có thể gồm train/val/test
của nguồn; HP/HW có thể chung người hoặc phiên. Không đồng nhất chuyển
thiết bị với kiểm định người mới hoàn toàn độc lập.

## 3. HHAR-Watch và phân tích lỗi

Giữ HW thành nhóm riêng, không gộp vào mean nhóm đích điện thoại/eo.
Trong supervised, val F1 tốt nhất trung bình là 78.39% nhưng test F1 chỉ
45.26%; val/test khác subject nên một split không đại diện tự động cho split kia.

Ma trận số đếm gộp năm seed, chuẩn hóa theo lớp thật, cho thấy:

- 71.40% Sitting bị dự đoán thành Standing.
- 62.31% Upstairs bị dự đoán thành Downstairs.
- 33.13% Walking bị dự đoán thành Upstairs.

Các lỗi vẫn hiện diện ở supervised cùng miền thiết bị. Điều này không
chứng minh nguyên nhân cụ thể, nhưng không ủng hộ việc quy toàn bộ mức thấp
cho riêng bước chuyển giao giữa hai vị trí cảm biến. Cần phân biệt bất định
do khởi tạo, khái quát subject và khác biệt dữ liệu/tiền xử lý.

## 4. Direct transfer

Direct transfer giữ nguyên source-trained head khi sang đích; K-shot tạo
head và học bằng nhãn đích. Không dùng điểm direct thấp để kết luận toàn
bộ SSL vô ích. Khi trình bày direct, giữ bảng riêng và loại `source_test`.
Không gộp budget `all_source_train` thành một K giả; không xem 100 nhãn/lớp
nguồn tương đương 100 nhãn/lớp đích.

## 5. Quy tắc cập nhật số liệu

1. Lưu summary và detailed/predictions, không chỉ ảnh hoặc CSV đã làm tròn.
2. Chốt tập cặp, K, protocol, backbone/tag và seeds trước khi lấy trung bình.
3. Dùng N/A cho dữ liệu thiếu, không điền 0 hoặc bỏ seed thấp tùy ý.
4. Không lấy trung bình SD từng cặp làm error bar của mean nhiều nguồn.
5. Ghi rõ khi hình là best-method hậu nghiệm thay vì một mô hình chọn trước.
6. Không dùng target-test để chọn epoch, learning rate hoặc seed đại diện.
7. Khi đổi đầu vào/cấu hình, tạo run mới và cập nhật cả bảng lẫn nhận xét.

Các kết quả trong tài liệu có thể trích dẫn để mô tả snapshot triển khai;
không diễn giải như benchmark chính thức của các paper gốc.
