# Chạy TS-TCC, SwAV và CrossHAR trên Kaggle hoặc local

Ba script chạy độc lập. Mỗi script kiểm tra dữ liệu và chạy một smoke test
end-to-end trước. Nếu test đạt, script pretrain từng backbone trên từng miền
nguồn, rồi dùng ngay checkpoint đó để chạy sang các miền đích còn lại.
Không có vòng sàng lọc và không xóa checkpoint hay kết quả cũ.

## Chuẩn bị

- Dùng repository có các thay đổi mới nhất, Bash trên Linux/macOS hoặc WSL
  trên Windows, và môi trường Python đã cài các gói trong
  [requirements.txt](../requirements.txt). Trên Kaggle, dùng Python của notebook;
  nếu thiếu gói, cài phần thiếu trong notebook, không cần cài lại PyTorch/CUDA
  đang chạy ổn.
- Dữ liệu phải là dữ liệu đã tiền xử lý: `processed/uci_har/{train,test}.pt`,
  `processed/motion_sense/{train,test}.pt`, và các split tương tự dưới
  `processed/hhar/hhar_phone/` và `processed/hhar/hhar_watch/`.
  CrossHAR cần thêm `val.pt` ở mỗi miền nguồn. Không cần `dataset_all.pt`.
- Local mặc định đọc `data/`; Kaggle đọc dataset được cấu hình trong
  [data_paths.py](../config/data_paths.py). Đặt `HAR_DATA_ROOT` nếu dữ liệu
  ở chỗ khác. Đây là **thư mục chứa `processed/`**, không phải chính `processed/`.
- Script chọn CUDA nếu PyTorch thấy GPU, nếu không chọn CPU. Có thể chỉ định
  `--device cuda` để báo lỗi ngay nếu GPU chưa bật. Trên local, launcher ưu tiên
  interpreter `.venv/bin/python`, sau đó `python3`; đặt `HAR_PYTHON` để ghi đè.

## Local

Từ thư mục gốc repository, chạy một dòng cho mỗi terminal:

```bash
bash scripts/kaggle/run_tstcc.sh --run-id bench_v1
bash scripts/kaggle/run_swav.sh --run-id bench_v1
bash scripts/kaggle/run_crosshar.sh --run-id bench_v1
```

`--smoke-only` dừng sau test nhanh. Không cần chạy lệnh này trước lệnh full:
mỗi lệnh full đã tự chạy smoke trước khi bắt đầu huấn luyện đầy đủ.

```bash
bash scripts/kaggle/run_crosshar.sh --smoke-only --device cpu
```

## Kaggle: mỗi phương pháp một notebook/tab

Mở **ba notebook hoặc session độc lập**, bật GPU, đính kèm cùng dataset đã tiền
xử lý và đặt repo vào `/kaggle/working/CrossDomain-HAR-SSL` (hoặc sửa dòng
`cd` theo vị trí thực tế). Mỗi tab chỉ chạy **một** cell tương ứng:

**Tab TS-TCC**

```bash
%%bash
cd /kaggle/working/CrossDomain-HAR-SSL
bash scripts/kaggle/run_tstcc.sh --run-id bench_v1 --device cuda
```

**Tab SwAV**

```bash
%%bash
cd /kaggle/working/CrossDomain-HAR-SSL
bash scripts/kaggle/run_swav.sh --run-id bench_v1 --device cuda
```

**Tab CrossHAR**

```bash
%%bash
cd /kaggle/working/CrossDomain-HAR-SSL
bash scripts/kaggle/run_crosshar.sh --run-id bench_v1 --device cuda
```

Nếu Kaggle mount dataset ở đường dẫn khác, thêm ngay trước lệnh `bash`:

```bash
export HAR_DATA_ROOT=/kaggle/input/<slug-thuc-te>
```

Mặc định output Kaggle nằm trong `/kaggle/working`; local nằm ở thư mục gốc
repository. Có thể đặt `HAR_OUTPUT_ROOT` để chọn thư mục ghi khác.
Dùng chung `bench_v1` giữa ba phương pháp không đụng file: checkpoint, kết quả
và log đều có cấp tên phương pháp. Kết quả của mỗi notebook cần được lưu hoặc
tải về riêng nếu các notebook không dùng chung vùng lưu trữ.

## Phạm vi chạy và tiếp tục

| Nội dung | Mặc định |
|---|---|
| Backbone, theo thứ tự | `standard`, `tstcc`, `cnn_transformer`, `cnn_lstm`, `vit_1d` |
| Miền | UCI-HAR, MotionSense, HHAR Phone, HHAR Watch |
| Pretrain | Batch 64, seed 42; TS-TCC 60 epoch, SwAV 40, CrossHAR 60 (15 epoch warm-up) |
| Fine-tune | 40 epoch, batch 16, cập nhật toàn mô hình, lấy epoch cuối |
| K-shot | 10, 20, 30, 50, 80, 100 mẫu/lớp từ train miền đích |
| Seed fine-tune | 42, 100, 2024, 7, 99 |
| Test | Tập test miền đích, không dùng chọn epoch |

Smoke dùng lát nhỏ từ dữ liệu thật, một backbone, một cặp, 10-shot, một seed,
fine-tune một epoch. TS-TCC/SwAV pretrain một epoch; CrossHAR chạy hai epoch
để kiểm tra cả reconstruction và joint training. Chỉ giữ log smoke; trọng số
và báo cáo tạm không đi vào cây kết quả benchmark.

Có thể chia ma trận thành các lượt nhỏ khi cần. Ví dụ:

```bash
bash scripts/kaggle/run_swav.sh --run-id bench_standard --backbones standard
```

Xem `--help` ở mỗi script để đặt backbone, miền, số epoch, batch, shot hoặc seed.
Các tuỳ chọn khác mặc định tương ứng với benchmark đầy đủ. **Dùng cùng các tuỳ
chọn giữa ba phương pháp** nếu muốn so sánh trực tiếp, trừ lịch pretrain riêng
nêu trong bảng.

Chạy lại cùng lệnh và cùng run ID để tiếp tục trên **cùng vùng lưu trữ**:
script kiểm tra cấu hình và fingerprint dữ liệu, chạy lại smoke, rồi bỏ qua
job đã hoàn thành và kiểm tra được. Output của job dở dang do chính script này
tạo được chuyển sang `benchmark_logs/<method>/<run-id>/jobs/interrupted-*/`
trước khi chạy lại job đó. Output không thuộc script không bị động tới.
Nếu đổi cấu hình hoặc dữ liệu, dùng run ID mới.

## Output chính

- Checkpoint: `checkpoints/ssl_pretrain/<method>/base/<backbone>/<source>/<run-id>/encoder.pt`.
- Kết quả: `outputs_evaluation/cross_k_shot/<source>_to_<target>/<method>/base/<backbone>/<run-id>/`.
- Log và dấu hoàn tất: `benchmark_logs/<method>/<run-id>/`.
  Nếu cần mang một lượt đang chạy sang máy/session khác, giữ các thư mục này
  dưới cùng output root mới.
- Sau khi gom output từ ba notebook, chạy trình
  [aggregate_k_shot.py](../scripts/04_results/aggregate_k_shot.py) với
  `--eval_run bench_v1` để lấy riêng kết quả của đợt đó.
