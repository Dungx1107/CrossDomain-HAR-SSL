# Benchmark HAR — Kaggle, Colab và local

**Notebook import trực tiếp:** [HAR_Benchmark.ipynb](HAR_Benchmark.ipynb) dùng
chung cho Kaggle và Colab. Smoke, full và ZIP đều tắt mặc định trong notebook;
bật cờ ở đúng cell cần chạy. Không cần copy các ví dụ bên dưới nếu đã import.

Mỗi workflow có launcher `scripts/kaggle/<workflow>/run.sh`. Có hai chế độ độc lập:

- **Test:** thêm `--smoke-only`. Chạy pretrain và fine-tune ngắn trên một
  backbone, một cặp miền rồi dừng. CrossHAR chạy hai epoch để kiểm tra cả
  reconstruction và joint training. Log hiện trực tiếp; checkpoint và kết quả
  của smoke là dữ liệu tạm, không trộn vào benchmark.
- **Full:** chạy **không có** `--smoke-only`. Bắt đầu pretrain ngay, **không
  tự chạy lại smoke**, kể cả khi tiếp tục một lượt cũ. Có encoder nguồn nào
  thì đánh giá sang các miền đích còn lại ngay.

## Workflow có sẵn

| Workflow (`METHOD` trong notebook) | Cấu hình | Backbone mặc định |
|---|---|---|
| [`tstcc`](tstcc/run.sh), [`swav`](swav/run.sh) | Baseline quét backbone chung | 5 backbone chung |
| [`crosshar`](crosshar/run.sh) | So Transformer pretrain của tác giả với CNN chuẩn của dự án | `crosshar_original`, `standard` |
| [`tstcc_tc_lstm`](tstcc_tc_lstm/run.sh) | Chỉ thay mô-đun temporal contrasting bằng LSTM | `standard` |
| [`tstcc_fft`](tstcc_fft/run.sh) | Chỉ thay augmentation sang FFT; giữ TC gốc | `standard` |
| [`tstcc_tcct`](tstcc_tcct/run.sh) | Chỉ thay TC bằng Contrastive Transformer; giữ augmentation gốc | `standard` |
| [`tstcc_zou`](tstcc_zou/run.sh) | Đủ Conv–LSTM + FFT + Contrastive Transformer; 100 epoch, batch 128 | `tstcc_lstm` |
| [`tstcc_swav`](tstcc_swav/run.sh), [`tstcc_pcl`](tstcc_pcl/run.sh) | Hai hybrid | `standard` |
| [`pcl`](pcl/run.sh) | PCL độc lập, để so với TS-TCC–PCL | `standard` |

Sau khi chốt backbone, truyền `--backbones <tên>` cho hybrid và các ablation.
Riêng `tstcc_zou` luôn dùng `tstcc_lstm` để chạy đủ bộ cải tiến. Ví dụ local:

```bash
bash scripts/kaggle/tstcc_zou/run.sh --smoke-only
bash scripts/kaggle/tstcc_zou/run.sh --run-id bench_v1
bash scripts/kaggle/tstcc_pcl/run.sh --run-id bench_v1 --backbones standard
```

## Kaggle — một phương pháp mỗi notebook

Bật **Settings → Accelerator → GPU** và gắn dataset đã tiền xử lý. Nếu bạn dùng
ba notebook, giữ chung `RUN_ID` để gom kết quả, nhưng chọn `METHOD` khác nhau.
Các checkpoint và log không ghi đè giữa các phương pháp.

### Cell 1 — clone hoặc cập nhật repo

```python
from pathlib import Path
import subprocess

REPO = Path("/kaggle/working/CrossDomain-HAR-SSL")
if REPO.is_dir():
    subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only"], check=True)
else:
    subprocess.run([
        "git", "clone",
        "https://github.com/Dungx1107/CrossDomain-HAR-SSL.git", str(REPO),
    ], check=True)
```

### Cell 2 — chọn phương pháp và kiểm tra GPU

```python
import os
import sys
import torch

METHOD = "tstcc"  # Hoặc tên workflow trong bảng, ví dụ "tstcc_zou"
RUN_ID = "bench_v1"
DATA_ROOT = Path("/kaggle/input/datasets/nguyendung009/har-data")  # Thư mục chứa processed/
OUTPUT_ROOT = Path("/kaggle/working")

subprocess.run(["nvidia-smi", "-L"], check=True)
print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda, flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("Bật GPU và dùng bản PyTorch có CUDA trong notebook Kaggle.")

env = {
    **os.environ,
    "HAR_PYTHON": sys.executable,
    "HAR_DATA_ROOT": str(DATA_ROOT),
    "HAR_OUTPUT_ROOT": str(OUTPUT_ROOT),
}
cmd = ["bash", f"scripts/kaggle/{METHOD}/run.sh", "--run-id", RUN_ID, "--device", "cuda"]

def run_live(*flags):
    command = [*cmd, *flags]
    with subprocess.Popen(command, cwd=REPO, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        status = process.wait()
        if status:
            raise subprocess.CalledProcessError(status, command)
```

Đổi `DATA_ROOT` nếu Kaggle mount dataset ở đường dẫn khác. Nếu có GPU nhưng
PyTorch báo `+cpu` hoặc `torch.version.cuda is None`, dùng session GPU sạch
trước khi cài thêm gói. Chỉ cài dependency còn thiếu từ
[requirements.txt](../../requirements.txt), không cài đè Torch đang chạy tốt.
Không dùng `pip install -q` nếu cần xem tiến độ cài gói.

### Cell 3 — chỉ chạy test

```python
run_live("--smoke-only")
```

Chạy cell này riêng và kiểm tra thấy `SMOKE PASS`. Nếu đã kiểm tra trước đó,
bỏ qua cell này. **Khi dùng Save & Run All chỉ để chạy full, xóa hoặc comment
lời gọi trong Cell 3**; nếu giữ lời gọi thì Kaggle vẫn chạy cell test như một
cell độc lập.

### Cell 4 — full, không smoke

```python
run_live()
```

Hoặc chỉ chạy một backbone:

```python
run_live("--backbones", "standard")
```

Chọn một trong hai lệnh. Đổi cấu hình benchmark thì đổi `RUN_ID`; nếu chỉ tiếp
tục, dùng lại đúng cấu hình và output root. Lệnh bỏ qua job đã hoàn tất và
xác minh được; không xóa kết quả cũ. Khi đang chạy, `RUNNING` chỉ báo tiến
trình còn sống; `FULL PASS` xác nhận toàn bộ job đã qua.

### Cell 5 — zip checkpoint, kết quả và log để tải về

Chạy sau khi full hoàn tất, hoặc sau khi đã dừng để lưu các job đã có.
Cell chỉ gom đúng `METHOD` và `RUN_ID` đã chọn ở Cell 2; không xóa dữ liệu gốc.

```python
from datetime import datetime, timezone
from runpy import run_path
from zipfile import ZIP_DEFLATED, ZipFile

family, variant = run_path(str(REPO / "scripts" / "kaggle" / "_recipes.py"))["RECIPES"][METHOD].output_family
checkpoint_root = OUTPUT_ROOT / "checkpoints" / "ssl_pretrain" / family / variant
evaluation_root = OUTPUT_ROOT / "outputs_evaluation" / "cross_k_shot"
checkpoint_dirs = sorted(p for p in checkpoint_root.glob(f"*/*/{RUN_ID}") if p.is_dir())
result_dirs = sorted(p for p in evaluation_root.glob(f"*/{family}/{variant}/*/{RUN_ID}") if p.is_dir())
if not checkpoint_dirs and not result_dirs:
    raise FileNotFoundError(f"No checkpoint or result for {METHOD}/{RUN_ID}; smoke outputs are temporary.")

log_dir = OUTPUT_ROOT / "benchmark_logs" / METHOD / RUN_ID
tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
archive = Path("/kaggle/working") / f"{METHOD}_{RUN_ID}_{tag}.zip"
with ZipFile(archive, mode="x", compression=ZIP_DEFLATED, compresslevel=3) as z:
    for folder in [*checkpoint_dirs, *result_dirs, log_dir]:
        for path in sorted(folder.rglob("*")):
            relative = path.relative_to(OUTPUT_ROOT)
            if not path.is_file() or path.name == ".lock":
                continue
            if any(part.startswith(("interrupted-", "smoke-")) for part in relative.parts):
                continue
            z.write(path, relative.as_posix())

print(f"ZIP: {archive} | {len(checkpoint_dirs)} checkpoint dirs, {len(result_dirs)} result dirs", flush=True)
```

File ZIP luôn được ghi vào `/kaggle/working` để tải ở tab **Output**, kể cả khi
`OUTPUT_ROOT` trỏ sang thư mục khác. Bên trong giữ nguyên cây đường dẫn
`checkpoints/`, `outputs_evaluation/` và `benchmark_logs/`; nếu muốn tiếp tục
trên môi trường khác, giải nén dưới cùng output root và giữ cùng dữ liệu, run ID
và tham số.

## Colab — dùng notebook mẫu

1. Tải [HAR_Benchmark.ipynb](HAR_Benchmark.ipynb), rồi dùng **File → Upload
   notebook** trên Colab. Chọn **Runtime → Change runtime type → GPU**.
   Xem [tài liệu Colab](https://research.google.com/colaboratory/faq.html).
2. Ở cell cấu hình, chọn `METHOD` từ bảng workflow và đặt `RUN_ID`.
   Colab mặc định clone vào `/content/CrossDomain-HAR-SSL`, đọc dữ liệu từ
   `/content/drive/MyDrive/har-data` và ghi vào `/content/har_outputs`.
3. Chạy cell mount Drive và đặt `DATA_ROOT` tới **thư mục chứa `processed/`**.
   Bố cục split giống Kaggle: `processed/uci_har/`, `processed/motion_sense/`,
   `processed/hhar/hhar_phone/` và `processed/hhar/hhar_watch/`.
   Pretrain/cross-domain cần `train.pt` và `test.pt`; CrossHAR cần thêm `val.pt`.
   Nếu đã copy dữ liệu vào `/content`, đổi `DATA_ROOT` tương ứng rồi tắt `MOUNT_DRIVE`.
4. Chạy cell chuẩn bị repo. Bật `RUN_SMOKE` nếu muốn test riêng; bật `RUN_FULL`
   ở cell full khi đã sẵn sàng. Full không tự gọi smoke. Có thể đặt
   `FULL_ARGS = ["--backbones", "standard"]` để chỉ chạy Standard.
5. Bật `MAKE_ZIP` sau khi chạy để gom checkpoint, kết quả và log. Tải ZIP từ
   bảng **Files** hoặc bật `COPY_ZIP_TO_DRIVE` để chép sang `MyDrive/har_exports/`.
   `/content` không bền vững sau khi runtime bị thu hồi; nếu cần tiếp tục ở phiên
   khác, lưu ZIP rồi khôi phục đúng cây thư mục xuống output root, hoặc chủ động
   đặt `OUTPUT_ROOT` trên Drive trước khi chạy.

Nếu đã clone repo và mount Drive, có thể gọi launcher trực tiếp trong một
cell Python của Colab. Ví dụ một smoke test TS-TCC:

```python
%cd /content/CrossDomain-HAR-SSL
!HAR_DATA_ROOT=/content/drive/MyDrive/har-data HAR_OUTPUT_ROOT=/content/har_outputs bash scripts/kaggle/tstcc/run.sh --device cuda --smoke-only
```

Khi chạy full, bỏ `--smoke-only` và thêm `--run-id bench_v1`. Đổi `tstcc`
trong đường dẫn thành `swav` hoặc `crosshar` cho phương pháp khác.

## Local — chạy từ thư mục gốc repository

Chạy test riêng cho từng phương pháp cần kiểm tra:

```bash
bash scripts/kaggle/tstcc/run.sh --smoke-only --device cpu
bash scripts/kaggle/swav/run.sh --smoke-only --device cpu
bash scripts/kaggle/crosshar/run.sh --smoke-only --device cpu
```

Chạy full trực tiếp (tự chọn CUDA nếu có, nếu không dùng CPU):

```bash
bash scripts/kaggle/tstcc/run.sh --run-id bench_v1
bash scripts/kaggle/swav/run.sh --run-id bench_v1
bash scripts/kaggle/crosshar/run.sh --run-id crosshar_two_backbones_v1
```

CrossHAR mặc định chạy đúng hai backbone. Trên Kaggle/Colab, chọn
`METHOD = "crosshar"`, đặt `RUN_ID = "crosshar_two_backbones_v1"` và để
`FULL_ARGS = []` trong notebook. Dùng run ID mới nếu lượt trước đã dùng cấu
hình 5 backbone. Smoke mặc định chỉ kiểm tra `crosshar_original`; để kiểm tra
CNN chuẩn, thêm `--backbones standard` vào lệnh smoke.

Local mặc định đọc `data/processed/`; notebook đặt `HAR_DATA_ROOT` rõ ràng
cho cả Kaggle và Colab.
Có thể đặt `HAR_PYTHON` để chọn interpreter; nếu không, launcher ưu tiên
`.venv/bin/python` rồi `python3`. Bash chạy trên Linux/macOS hoặc WSL.

### Biến thể TS-TCC và PCL — chỉ backbone Standard

Chạy từng lệnh từ thư mục gốc repo. Mỗi workflow pretrain trên 4 miền nguồn
rồi đánh giá đủ 12 cặp có hướng, với cả linear probing và full fine-tuning.

```bash
bash scripts/kaggle/tstcc_tc_lstm/run.sh --run-id bench_v1 --backbones standard
bash scripts/kaggle/tstcc_fft/run.sh     --run-id bench_v1 --backbones standard
bash scripts/kaggle/tstcc_tcct/run.sh    --run-id bench_v1 --backbones standard
bash scripts/kaggle/tstcc_swav/run.sh    --run-id bench_v1 --backbones standard
bash scripts/kaggle/tstcc_pcl/run.sh     --run-id bench_v1 --backbones standard
bash scripts/kaggle/pcl/run.sh          --run-id bench_v1 --backbones standard
```

Trên Kaggle/Colab, dùng notebook với code runner đã cập nhật: đặt `METHOD`
bằng một tên workflow ở trên, `RUN_ID = "bench_v1"`, `RUN_FULL = True` và
`FULL_ARGS = ["--backbones", "standard"]`. Bản Zou đầy đủ không thuộc nhóm
Standard: dùng `METHOD = "tstcc_zou"` và `FULL_ARGS = []` để chọn `tstcc_lstm`.

### Bổ sung linear probing cho lượt cũ chỉ có full FT

Sau khi tải và giải nén ZIP checkpoint **và** kết quả Kaggle vào cây thư mục
của repo local, chạy lệnh dưới đây. Không chạy lại pretrain hoặc full FT.
Ví dụ cho một backbone của TS-TCC; đổi `method` thành `crosshar` hoặc `swav`,
và đặt đúng backbone, run ID và tham số của lượt cũ nếu khác mặc định.

```bash
method=tstcc
backbone=standard
run_id=bench_v1
OMP_NUM_THREADS=4 MPLBACKEND=Agg .venv/bin/python -u scripts/03_cross_domain/run_few_shot.py \
  --method "$method" --backbone "$backbone" \
  --pretrain_tag "$run_id" --eval_run "$run_id" --append_protocols --freeze_modes full \
  --pairs uci_har:motion_sense uci_har:hhar_phone uci_har:hhar_watch \
          motion_sense:uci_har motion_sense:hhar_phone motion_sense:hhar_watch \
          hhar_phone:uci_har hhar_phone:motion_sense hhar_phone:hhar_watch \
          hhar_watch:uci_har hhar_watch:motion_sense hhar_watch:hhar_phone \
  --k_shots 10 20 30 50 80 100 --epochs 40 --batch_size 16 \
  --seeds 42 100 2024 7 99
```

`--append_protocols` đối chiếu cấu hình và SHA-256 của checkpoint, target
train/test với manifest cũ. Kết quả `linear_probe/` nằm cùng cấp với
`full_ft/` trong từng mức shot, không tạo run ID khác.

## Mặc định benchmark và output

- TS-TCC và SwAV quét `standard`, `tstcc`, `cnn_transformer`, `cnn_lstm`, `vit_1d`.
  CrossHAR chỉ quét `crosshar_original` và `standard` mặc định. Vẫn có thể
  chọn backbone cũ của CrossHAR bằng `--backbones` để tiếp tục lượt trước.
- Miền: UCI-HAR, MotionSense, HHAR Phone và HHAR Watch. Mỗi checkpoint nguồn
  chạy ngay với ba miền đích còn lại, không có vòng sàng lọc.
- Pretrain trên source train; CrossHAR cần thêm source val độc lập. Không cần
  `dataset_all.pt`.
- Chạy full fine-tuning (`full_ft/`) và linear probing (`linear_probe/`)
  với 10, 20, 30, 50, 80, 100 mẫu/lớp từ target train, 5 seed, giữ epoch cuối
  và chấm trên target test. Mỗi protocol lưu `seeds/<seed>/metrics.json` và
  `detailed_all_seeds.json` với confusion matrix từng seed (hàng là nhãn thật,
  cột là nhãn dự đoán).
- Checkpoint: `checkpoints/ssl_pretrain/<method>/<variant>/<backbone>/<source>/<run-id>/`.
- Kết quả: `outputs_evaluation/cross_k_shot/<source>_to_<target>/<method>/<variant>/<backbone>/<run-id>/`.
- Log: `benchmark_logs/<workflow>/<run-id>/`. File log ghi ngay theo dòng,
  có thể dùng `tail -f` từ terminal khác. `HAR_HEARTBEAT_SECONDS=0` tắt heartbeat,
  không tắt log huấn luyện.
- Tổng hợp sau khi gom output:
  `python3 scripts/04_results/aggregate_k_shot.py --eval_run bench_v1`.
