# Hướng dẫn chạy và tái lập thực nghiệm

Tất cả lệnh dưới đây chạy từ root repository. Xem [thiết kế dự án](PROJECT_GUIDE.md)
để phân biệt split, objective và protocol; xem [kết quả](RESULTS.md) để đọc
đúng ý nghĩa các con số đã lưu.

## 1. Môi trường

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__); print("CUDA:", torch.cuda.is_available())'
```

Cài bản PyTorch phù hợp với driver/CUDA của máy. Requirements chưa khóa toàn
bộ phiên bản; mỗi đợt chạy nên lưu môi trường và commit:

```bash
python -m pip freeze > environment_run.txt
git rev-parse HEAD
```

File môi trường là metadata của đợt chạy, không phải bằng chứng rằng mọi
checkpoint lịch sử đều dùng cùng dependency.

## 2. Dữ liệu và preflight

### 2.1. Từ raw data

Đọc đường dẫn raw trong [config dataset](../config/datasets/) trước khi chạy:

```bash
python scripts/00_preprocess/preprocess_uci_har.py
python scripts/00_preprocess/preprocess_motionsense.py
python scripts/00_preprocess/preprocess_hhar.py
python scripts/00_preprocess/check_data_quality.py
```

Không chạy lại preprocessing lên dữ liệu đang dùng cho một run đã ghi
checksum rồi coi đầu ra là cùng dữ liệu. Giữ bản processed và config của đợt
cũ nếu muốn tiếp tục hoặc đối chiếu.

### 2.2. Khi đã có processed

```text
processed/
  uci_har/{train,val,test,dataset_all}.pt
  motion_sense/{train,val,test,dataset_all}.pt
  hhar/hhar_phone/{train,val,test,dataset_all}.pt
  hhar/hhar_watch/{train,val,test,dataset_all}.pt
```

Supervised chỉ cần 12 file train/val/test. SSL tùy runner cần train hoặc all;
không thay một file bằng file khác chỉ để vượt qua lỗi thiếu đường dẫn.

```bash
PYTHON_BIN=.venv/bin/python bash experiments/supervised_in_domain/run.sh \
  --processed-root data/processed --dry-run
```

Dry-run này xác minh split, shape, nhãn, finite values và subject separation
nếu có metadata, cùng một forward pass Standard; không train hoặc tạo output.

## 3. SSL pretraining

### 3.1. Quy tắc chung

- Đặt `--backbone standard` khi muốn đối chiếu nhóm backbone chính.
- Dùng tag riêng cho mỗi cấu hình; không ghi đè checkpoint một run khác.
- Cùng số epoch không bảo đảm cùng compute hoặc cùng lượng tín hiệu nguồn.
- Các lệnh dưới đây tạo **run mới**, không khôi phục tự động cấu hình lịch sử.
- TS-TCC/SwAV/CrossHAR hiện đọc train; PCL/hai hybrid đọc all. Muốn thiết kế
  đối chứng ngang điều kiện phải kiểm soát khác biệt này trước khi chạy.

### 3.2. TS-TCC

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py \
  --datasets uci_har motion_sense hhar_phone hhar_watch \
  --backbone standard --epochs 60 --batch_size 64 --tag train_reference
```

Biến thể dùng `--tc_type lstm` hoặc `--tc_type contrastive_transformer`,
augmentation dùng `--aug original` hoặc `--aug fft`. Runner tự nối hậu tố
TC/augmentation vào tag. Xem [hướng dẫn TS-TCC](../document/ssl_implementation_docs/TS_TCC.md).

### 3.3. SwAV

```bash
python scripts/02_pretrain_ssl/run_pretrain_swav.py \
  --datasets uci_har motion_sense hhar_phone hhar_watch \
  --backbone standard --epochs 40 --batch_size 64 \
  --lr 3e-4 --device cuda --tag train_reference
```

### 3.4. PCL

```bash
python scripts/02_pretrain_ssl/run_pretrain_pcl.py \
  --datasets uci_har motion_sense hhar_phone hhar_watch \
  --backbone standard --epochs 60 --batch_size 64 \
  --lr 3e-4 --seed 42 --tag all_reference
```

### 3.5. CrossHAR-style

```bash
python scripts/02_pretrain_ssl/run_pretrain_crosshar.py \
  --datasets uci_har motion_sense hhar_phone hhar_watch \
  --backbone standard --epochs 60 --warmup_msm_epochs 15 \
  --batch_size 64 --seed 42 --tag train_reference
```

Runner mặc định bật mở rộng 6 phép hoán vị; `--expand_6x` không phải cờ tắt.
Nhánh này có normalization riêng và không phải teacher–student đầy đủ.

### 3.6. Hai hybrid

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc_swav.py \
  --datasets uci_har motion_sense hhar_phone hhar_watch \
  --backbone standard --epochs 60 --batch_size 64 \
  --lr 3e-4 --weight_decay 3e-4 --tag all_reference

python scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py \
  --datasets uci_har motion_sense hhar_phone hhar_watch \
  --backbone standard --epochs 60 --batch_size 64 \
  --lr 3e-4 --weight_decay 3e-4 --seed 42 --tag all_reference
```

Với SwAV hybrid, ưu tiên `--tag` để tách run ablation. `--variant` đổi method
directory, trong khi CLI downstream chỉ chấp nhận sáu method cố định; không
giả định tên method tùy ý sẽ được K-shot runner nhận.

## 4. Cross-domain K-shot

Ví dụ dùng encoder UCI của TS-TCC ở bước trên:

```bash
python scripts/03_cross_domain/run_few_shot.py \
  --method tstcc --backbone standard --pretrain_tag train_reference \
  --pairs uci_har:motion_sense uci_har:hhar_phone uci_har:hhar_watch \
  --k_shots 10 30 50 80 100 120 150 \
  --seeds 42 100 2024 7 99 --epochs 40 --batch_size 16 \
  --freeze_modes full none
```

`--pretrain_tag` phải khớp tag thực tế của checkpoint. Ví dụ trên chỉ cần
encoder nguồn UCI; nếu thêm `motion_sense:uci_har` thì cần encoder nguồn MS.

| Giá trị | Ý nghĩa |
|---|---|
| `--freeze_modes full` | LP, encoder không cập nhật trọng số |
| `--freeze_modes none` | FT, encoder và head cùng học |
| `--freeze_modes partial:2` | Mở 2 block cuối |

Runner sử dụng target-train và target-test, không target-val. Chọn epoch
cuối; không điều chỉnh cấu hình theo test. K=100 là 100 mẫu mỗi lớp, không
phải tỷ lệ phần trăm hoặc 100 mẫu toàn tập.

## 5. Supervised in-domain

### 5.1. Một seed

```bash
PYTHON_BIN=.venv/bin/python bash experiments/supervised_in_domain/run.sh \
  --seed 42 --device cuda
```

Chạy cả bốn miền. Có thể dùng `--domains uci_har` khi kiểm tra riêng, không
đổi backbone. Thử 2 epoch phải dùng output riêng:

```bash
PYTHON_BIN=.venv/bin/python bash experiments/supervised_in_domain/run.sh \
  --domains uci_har --epochs 2 --device cuda \
  --output /tmp/supervised_in_domain_smoke
```

### 5.2. Năm seed và tổng hợp

```bash
PYTHON_BIN=.venv/bin/python bash experiments/supervised_in_domain/run_five_seeds.sh \
  --device cuda
python experiments/supervised_in_domain/aggregate.py
```

Đủ 20 lượt thì aggregator ghi `summary_five_seeds.csv/json/png` và
`all_seed_results.csv/json`. Nếu dùng output riêng, truyền cùng đường dẫn
cho cả runner và aggregator. Không đổi `run.py` giữa các seed trong một đợt:
config lưu hash code và sẽ từ chối trộn cấu hình không khớp.

File `.sh` lặp tuần tự năm seed; lượt đã hoàn tất được bỏ qua. Miền bị ngắt
sẽ train lại từ đầu với cùng cấu hình, không khôi phục optimizer giữa epoch.

### 5.3. Kaggle

[Hướng dẫn supervised](../experiments/supervised_in_domain/README.md) có đủ
cell: chuẩn bị code, tìm processed, dry-run, train có log, xem bảng/hình và
đóng gói output. Bản cập nhật hướng dẫn dùng `run_five_seeds.sh` và
`aggregate.py` cho đủ năm seed.

Supervised hỗ trợ `--processed-root` hoặc `PROCESSED_ROOT`, không phụ thuộc
đường dẫn Input hard-code trong registry. Code có thể ở Working; dữ liệu
Input giữ read-only; output phải ở Working. Lưu Notebook Version hoặc tải
ZIP trước khi kết thúc phiên, không xem Working là bản sao lưu tự động.

Các runner SSL cũ dùng [config/data_paths.py](../config/data_paths.py), trong
đó nhánh Kaggle có đường dẫn Input cụ thể. Cần đối chiếu Input và cấu hình
đó; không mặc định biến `PROCESSED_ROOT` của supervised cũng đổi đường dẫn
cho tất cả runner SSL.

## 6. Source-only direct transfer

```bash
PYTHON_BIN=.venv/bin/python bash experiments/direct_transfer/run.sh --dry-run
```

Dry-run kiểm tra kế hoạch và đường dẫn, không chứng minh tensor/checkpoint
đều hợp lệ như helper preflight Kaggle. Trước khi chạy chính thức, làm theo
[hướng dẫn direct transfer](../experiments/direct_transfer/README.md).
Mặc định output direct là đường dẫn Kaggle; chạy local phải đặt `RESULT_DIR`:

```bash
PYTHON_BIN=.venv/bin/python \
RESULT_DIR=outputs_evaluation/direct_transfer \
bash experiments/direct_transfer/run.sh
```

Checkpoint source-only chứa encoder và classifier đã học bằng nhãn nguồn.
Không thay nó bằng encoder-only SSL khi đánh giá target.

## 7. Tổng hợp và biểu đồ

```bash
python scripts/04_results/aggregate_k_shot.py
python scripts/04_results/cross_domain_har_reporter.py \
  --input outputs_evaluation/cross_k_shot \
  --output outputs_evaluation/cross_domain_report.md

python scripts/04_results/compare_direct_vs_cross.py \
  --direct-root outputs_evaluation/direct_transfer \
  --cross-root outputs_evaluation/cross_k_shot \
  --output outputs_evaluation/direct_vs_cross \
  --compare-shot 100 --protocol full_finetuning
```

Aggregate CSV thuận tiện cho notebook nhưng cần giữ JSON gốc để kiểm toán.
Một số công cụ biểu đồ cũ chỉ dành cho nhóm/tag cố định; kiểm tra bộ lọc
trước khi dùng. Learning curve trung bình trên các tập cặp thay đổi không
được diễn giải thành ảnh hưởng riêng của số shot. Muốn bảng chính phải dùng
giao cặp cố định và tính lại SD đúng theo seed.

## 8. Sơ đồ output và khôi phục

```text
checkpoints/ssl_pretrain/<method>/<source>/<backbone>[_<tag>]/
  <method>_<backbone>_encoder_pretrained_<source>.pt

outputs_evaluation/cross_k_shot/<method>/<backbone>[_<tag>]/
  <source>_to_<target>/<K>_shot/<protocol>/
    summary_*.json
    detailed_all_seeds.json
    aggregated_confusion_matrix.png

outputs_evaluation/supervised_in_domain/standard/<domain>/seed_<seed>/
  config.json
  best_model.pt
  training_history.csv
  training_curves.png
  test_predictions.npz
  classification_report.json
  confusion_matrix.png
  test_summary.json
```

Giữ nguyên provenance và cả model/head cần thiết khi chuyển kết quả qua máy
khác. Summary không đủ để resume training; SSL encoder-only không đủ để
khôi phục source-trained classifier. Nếu thiếu checksum hoặc metadata cũ,
ghi giới hạn đó thay vì suy đoán cấu hình từ tên tag.

## 9. Các lỗi thường gặp

| Hiện tượng | Kiểm tra |
|---|---|
| Thiếu split | Root processed, nhánh `hhar/hhar_phone` và `hhar/hhar_watch` |
| Thiếu checkpoint | Method, source, backbone, tag và output root local/Kaggle |
| State dict không khớp | Đúng kiến trúc và loại encoder-only/full classifier |
| Config changed ở supervised | Dùng output mới khi đổi seed-independent settings, code hoặc dữ liệu |
| Không có CUDA | Driver/PyTorch/GPU hoặc dùng CPU rõ ràng |
| Aggregate thiếu seed | Hoàn tất seed còn thiếu, không thay bằng số 0 |
| LP cao hơn FT | Đối chiếu cùng cặp; xem LR, BN, overfitting và epoch |
| HHAR-Watch thấp | Kiểm tra split, lớp và confusion matrix; chưa suy nguyên nhân chỉ từ mean |

Không dùng `scripts/01_baseline` hoặc các tên script fraction đã loại bỏ từ
tài liệu cũ như đường chạy chính. Lệnh trong hướng dẫn này chỉ trỏ tới entry
point đang tồn tại; không tự động tải dữ liệu hoặc chạy lại preprocessing.
