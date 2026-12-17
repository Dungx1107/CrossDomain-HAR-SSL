# CrossDomain-HAR-SSL

Nghiên cứu **học biểu diễn tự giám sát và chuyển giao ít nhãn cho nhận dạng
hoạt động con người (HAR)** từ accelerometer và gyroscope. Dự án sử dụng
UCI-HAR, MotionSense và HHAR, với HHAR được tách thành hai miền điện thoại
và đồng hồ; tổng cộng **4 miền dữ liệu, 5 lớp hoạt động chung**.

Repository cung cấp tiền xử lý, sáu cấu hình SSL, đánh giá cross-domain
K-shot và supervised in-domain đầy đủ nhãn. Backbone tập trung là
**Standard 1D-CNN 4 block**, dùng chung giữa các thí nghiệm chính.

## Đọc tài liệu

| Tài liệu | Nội dung |
|---|---|
| [Kiến trúc và thiết kế dự án](docs/PROJECT_GUIDE.md) | Dữ liệu, tensor, backbone, loss, thành phần code và giới hạn |
| [Quy trình chạy thực nghiệm](docs/EXPERIMENTS.md) | Cài đặt, preprocessing, SSL, K-shot, supervised, direct transfer và Kaggle |
| [Kết quả và cách so sánh](docs/RESULTS.md) | Supervised 5 seed, đối chiếu 6 phương pháp SSL, metric và phạm vi kết luận |
| [Chỉ mục tài liệu phương pháp](document/ssl_implementation_docs/README.md) | TS-TCC, SwAV, PCL, CrossHAR-style và hai cấu hình lai |
| [Tổng quan nghiên cứu](document/research_report.md) | Lý thuyết, implementation và phân tích thực nghiệm |

## 1. Các bài toán thực nghiệm

| Kịch bản | Khởi tạo | Nhãn dùng để học classifier | Đánh giá |
|---|---|---|---|
| Cross-domain K-shot | Encoder SSL từ nguồn | K mẫu/lớp của target-train | Target-test |
| Supervised in-domain | Encoder và head ngẫu nhiên | Toàn bộ train cùng miền | Test cùng miền; chọn checkpoint bằng val |
| Source-only direct transfer | Encoder SSL từ nguồn | Source-train; không dùng nhãn đích để tối ưu | Test của các miền khác, giữ nguyên encoder và head |

Cross-domain K-shot là **thích nghi có giám sát với ít nhãn đích**, không phải
zero-shot hay unsupervised domain adaptation. Direct transfer là thí nghiệm
riêng, không được gộp nhầm với K-shot chỉ vì có cùng con số 100 mẫu/lớp.

## 2. Dữ liệu

- Input downstream: **`(B, 6, 128)`**, gồm 3 trục gia tốc và 3 trục vận tốc góc.
- Mỗi cửa sổ tương ứng khoảng 2,56 giây ở 50 Hz.
- Nhãn chung: `0 Walking`, `1 Upstairs`, `2 Downstairs`, `3 Sitting`, `4 Standing`.
- Laying của UCI-HAR và Jogging của MotionSense không tham gia downstream 5 lớp.
- Train/val/test được chia theo subject; giữ nguyên split qua các seed.

| Key miền | Train subjects | Validation subjects | Test subjects |
|---|---|---|---|
| `uci_har` | Phần train gốc còn lại sau khi tách val | 27–30 | Test gốc |
| `motion_sense` | 1–14 | 15–18 | 19–24 |
| `hhar_phone` | a,b,d,e,h | f,g | c,i |
| `hhar_watch` | a,b,d,e,h | f,g | c,i |

Nguồn cấu hình: [dataset registry](config/datasets/registry.py) và
[cấu hình từng dataset](config/datasets/). Chi tiết tiền xử lý và phạm vi
chuẩn hóa nằm trong [hướng dẫn kỹ thuật](docs/PROJECT_GUIDE.md).

## 3. Backbone và phương pháp

Standard encoder gồm các block `Conv1d → BatchNorm → ReLU → MaxPool` với số
kênh `6 → 32 → 64 → 96 → 128`. Encoder trả feature map `(B,128,8)`;
classifier lấy trung bình theo thời gian rồi phân loại 5 lớp. Toàn bộ
encoder và classifier supervised có **80.453 tham số có thể học**.

| Method | Thành phần chính |
|---|---|
| `tstcc` | Temporal Contrasting và Contextual Contrasting |
| `swav` | Prototype, Sinkhorn assignment và swapped prediction |
| `pcl` | Momentum encoder, queue, k-means và ProtoNCE |
| `crosshar` | Masked sensor reconstruction và contrastive regularization; CrossHAR-style |
| `tstcc_swav` | Temporal Contrasting kết hợp SwAV trên context |
| `tstcc_pcl` | Temporal Contrasting, NT-Xent và prototype context |

Các backbone khảo sát khác gồm `tstcc`, `cnn_transformer`, `vit_1d`,
`cnn_lstm`, `cnn_lstm_il`, `tstcc_lstm`. Tập lựa chọn phụ thuộc từng CLI;
không trộn trọng số giữa backbone hoặc run tag khác nhau.

## 4. Cấu trúc repository

```text
config/                 Dataset registry, đường dẫn và hyperparameter SSL
datasets/               Dataset wrapper và augmentation
models/                 Encoder, head và mô hình SSL
losses/                 NT-Xent, SwAV, ProtoNCE
engines/                Trainer, transfer model builder và evaluator
scripts/
  00_preprocess/        Chuẩn bị và kiểm tra dữ liệu
  01_baseline/          Entry point baseline cũ
  02_pretrain_ssl/      Các runner pretraining
  03_cross_domain/      K-shot transfer và validation diagnostic
  04_results/           Tổng hợp, biểu đồ và báo cáo kết quả
  05_analysis/          Notebook và phân tích bổ sung
experiments/
  supervised_in_domain/ Baseline Standard full-label, 1 hoặc 5 seed
  direct_transfer/      Source-only transfer và chuẩn bị Kaggle
docs/                   Hướng dẫn dự án, quy trình và kết quả
document/               Tài liệu nghiên cứu và mô tả phương pháp
data/processed/         Dữ liệu đã xử lý, lưu riêng
checkpoints/            Trọng số, lưu riêng
outputs_evaluation/     JSON, CSV, predictions và hình, lưu riêng
```

## 5. Cài đặt

Khuyến nghị Linux, Python 3.11 và PyTorch có CUDA phù hợp với GPU. Phiên bản
dependency chưa được khóa hoàn toàn; cần lưu môi trường thực tế khi chạy.

```bash
git clone https://github.com/Dungx1107/CrossDomain-HAR-SSL.git
cd CrossDomain-HAR-SSL
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 6. Chuẩn bị dữ liệu

Đặt raw data theo [dataset config](config/datasets/), sau đó:

```bash
python scripts/00_preprocess/preprocess_uci_har.py
python scripts/00_preprocess/preprocess_motionsense.py
python scripts/00_preprocess/preprocess_hhar.py
python scripts/00_preprocess/check_data_quality.py
```

Đầu ra:

```text
data/processed/
  uci_har/{train,val,test,dataset_all}.pt
  motion_sense/{train,val,test,dataset_all}.pt
  hhar/hhar_phone/{train,val,test,dataset_all}.pt
  hhar/hhar_watch/{train,val,test,dataset_all}.pt
```

**Không mặc định mọi runner đều đọc `dataset_all.pt`:** code hiện tại của
TS-TCC, SwAV và CrossHAR-style đọc `train.pt`; PCL và hai hybrid đọc
`dataset_all.pt`. Kết quả lịch sử có các nhóm train-source và all-source
khác nhau; phải kiểm tra config của checkpoint trước khi đối chiếu.

## 7. Chạy nhanh

### SSL và cross-domain K-shot

Để chạy benchmark với smoke test và full tách riêng, xem
[README chạy Kaggle và local](scripts/kaggle/README.md).

Ví dụ tạo một run TS-TCC train-source trên Standard rồi chuyển giao UCI→MS:

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py \
  --datasets uci_har --backbone standard --epochs 60 --batch_size 64 --tag train_demo

python scripts/03_cross_domain/run_few_shot.py \
  --method tstcc --backbone standard --pretrain_tag train_demo \
  --pairs uci_har:motion_sense --k_shots 10 20 30 50 80 100 \
  --seeds 42 100 2024 7 99 --epochs 40 --batch_size 16 \
  --freeze_modes none --eval_run main
```

`full` là **đóng băng toàn encoder / linear probing**; `none` là **full
fine-tuning**. Runner mặc định full fine-tune, không dùng val và giữ epoch cuối.
K-shot được lấy từ train của miền đích; test miền đích chỉ dùng để chấm.

Cấu trúc các lượt chạy mới:

```text
checkpoints/ssl_pretrain/<method>/<variant>/<backbone>/<source>/<pretrain_run>/
  encoder.pt, manifest.json, history.csv
outputs_evaluation/cross_k_shot/<source>_to_<target>/<method>/<variant>/<backbone>/<eval_run>/
  manifest.json
  k010/full_ft/summary.json
  k010/full_ft/confusion_matrix.png
  k010/full_ft/seeds/42/{model_last.pt,metrics.json}
```

Ví dụ các cặp method/variant là `tstcc/base`, `tstcc/tc_lstm`,
`tstcc/swav`, `tstcc/pcl` và `crosshar/base`. CLI giữ nguyên ID
`--method tstcc_swav` hoặc `--method tstcc_pcl`. Với TC-LSTM, thêm
`--tc_type lstm` khi pretrain TS-TCC và `--variant tc_lstm` khi fine-tune.
Dùng `--tag` lúc pretrain, `--pretrain_tag` khi đọc, và `--eval_run`
cho lượt đánh giá; mặc định đều là `default`. Chọn ID mới để không ghi đè.
Kết quả lịch sử không cần di chuyển. Script tổng hợp đọc được cả hai bố cục;
dùng `--eval-run` để chỉ chọn một lượt benchmark. Không dùng tag `clean_train` cho run mới.

### Supervised in-domain đầy đủ nhãn

```bash
PYTHON_BIN=.venv/bin/python bash experiments/supervised_in_domain/run.sh --dry-run
PYTHON_BIN=.venv/bin/python bash experiments/supervised_in_domain/run_five_seeds.sh --device cuda
.venv/bin/python experiments/supervised_in_domain/aggregate.py
```

Chạy 4 miền × 5 seed; tự bỏ qua lượt đã hoàn tất nếu cấu hình, code và dữ liệu
không đổi. Để chạy một seed, dùng `run.sh --seed 42`. Các cell Kaggle và cấu
trúc đầu ra nằm trong [hướng dẫn supervised](experiments/supervised_in_domain/README.md).

### Tổng hợp kết quả

```bash
# Tất cả run và kết quả lịch sử; không ghi đè CSV mà các notebook cũ đang dùng.
python scripts/04_results/aggregate_k_shot.py
python scripts/05_analysis/print_k_shot_table.py \
  --output-dir outputs_evaluation/comparison_all_runs

# Riêng một lượt mới (đổi bench_v1 thành ID đã chạy).
python scripts/04_results/aggregate_k_shot.py --eval-run bench_v1
python scripts/05_analysis/print_k_shot_table.py \
  --input outputs_evaluation/aggregated_k_shot_detailed_bench_v1.csv \
  --output-dir outputs_evaluation/comparison_bench_v1
```

Nếu tải ZIP từ Kaggle/Colab, giải nén và trỏ `--input` của script tổng hợp vào
`cross_k_shot/` trong cây đã giải nén; dùng `--output` để chọn nơi ghi CSV.
Bảng CSV chi tiết giữ một dòng cho mỗi method/variant/backbone/run × cặp có hướng
× shot × protocol. Pivot của script tổng hợp mô tả dữ liệu hiện có theo từng cấu hình;
không dùng pivot đó để xếp hạng khi độ phủ khác nhau.

Script so sánh mặc định giữ nguyên backbone, run và protocol. Dùng
`--axis backbone` để so kiến trúc trong cùng phương pháp/biến thể, hoặc
`--configs tstcc/base/standard/bench_v1 swav/base/standard/bench_v1` để tự chọn nhóm.
Các bảng so sánh dùng giao cặp × shot, báo số case đã dùng trên số case quan sát
được; trung bình mọi shot cho mỗi case trọng số bằng nhau. Đường học giữ cùng
tập cặp miền qua các shot có đối chiếu; dữ liệu thiếu là `N/A`. Kết quả có
`hhar_watch` tách theo chiều chuyển giao, không gộp vào nhóm pocket-to-pocket.

Direct transfer có [runner và hướng dẫn riêng](experiments/direct_transfer/README.md).
Không cần chạy lại SSL khi đã có checkpoint đúng cấu hình.

## 8. Kết quả supervised đã chạy

Standard, toàn bộ train, best validation macro-F1, năm seed
`42, 100, 2024, 7, 99`. Mean ± SD tổng thể (`ddof=0`), đơn vị %:

| Miền | Test macro-F1 | Test accuracy |
|---|---:|---:|
| UCI-HAR | **92.32 ± 0.84** | 92.09 ± 0.86 |
| MotionSense | **83.33 ± 4.07** | 86.51 ± 2.96 |
| HHAR-Phone | **83.15 ± 3.16** | 83.57 ± 3.06 |
| HHAR-Watch | **45.26 ± 5.64** | 49.33 ± 3.81 |

Đây là mốc full-label của cấu hình đã chạy, **không phải trần tuyệt đối**.
[Bảng đối chiếu SSL và nguồn số liệu](docs/RESULTS.md) giữ rõ khác biệt ngân
sách nhãn, source, checkpoint selection và loại biến thiên seed.

## 9. Tái lập và giới hạn

- Lưu commit, lệnh CLI, config, phiên bản Python/PyTorch/CUDA và GPU thực tế.
- Giữ đúng method, backbone, tag, split và seeds; không suy cấu hình lịch sử từ default hiện tại.
- So sánh SSL trên giao source→target, K và protocol; dữ liệu thiếu là N/A, không phải 0.
- Tách HHAR-Watch khỏi trung bình nhóm đích điện thoại/eo.
- Full-label supervised và SSL K-shot khác ngân sách nhãn, không phải đối chứng ngang điều kiện.
- HHAR Phone/Watch có thể chung người/phiên trong SSL all-source; khác thiết bị không tự động là độc lập subject.
- Raw data, trọng số và output không nằm trong bản clone mã nguồn; cần cung cấp riêng để tái tạo số liệu.

Khi sử dụng kết quả, giữ trích dẫn các bộ dữ liệu và phương pháp gốc; nhánh
CrossHAR-style không được diễn giải thành tái lập đầy đủ paper CrossHAR.
