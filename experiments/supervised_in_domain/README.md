# Supervised in-domain — Standard, full labels

## Cập nhật: chạy đủ 5 seed

Đợt báo cáo hiện dùng **42, 100, 2024, 7, 99**, tức 20 lượt cho bốn miền.
Mọi seed dùng nguyên tập train/val/test; chỉ đổi khởi tạo, shuffle và dropout.
Runner không đổi cấu hình, nên seed 42 hoàn tất trước đó được giữ nguyên.

```bash
PYTHON_BIN=.venv/bin/python bash experiments/supervised_in_domain/run_five_seeds.sh --device cuda
.venv/bin/python experiments/supervised_in_domain/aggregate.py
```

Tổng hợp ghi `summary_five_seeds.{csv,json,png}` và `all_seed_results.{csv,json}`;
SD dùng mẫu số 5 (`ddof=0`), thống nhất với SSL hiện có. Thiếu seed hoặc khác
cấu hình/đầu vào giữa seed sẽ báo lỗi, không giả lập kết quả còn thiếu.

**Kaggle:** ở Cell 3 dưới đây, thay `run.sh` bằng `run_five_seeds.sh`. Sau khi
hoàn tất, thêm cell này trước Cell 4:

```python
subprocess.run([sys.executable, str(PROJECT / 'experiments/supervised_in_domain/aggregate.py'),
                '--output', str(OUTPUT)], cwd=PROJECT, check=True)
```

Ở Cell 4, xem `summary_five_seeds.csv` và `summary_five_seeds.png` thay cho
`summary_seed_42.csv/png`. Lệnh đóng gói ZIP giữ nguyên, chứa đủ 20 lượt.

## Chạy một seed riêng lẻ

**4 miền × seed 42 = 4 lần huấn luyện từ đầu.** Không SSL checkpoint, không
K-shot, không gộp train với val/test. Cùng Standard encoder 128 chiều, classifier
và 5 lớp chung với thí nghiệm SSL: Walking, Upstairs, Downstairs, Sitting, Standing.
Các lớp ngoài 0–4 (nếu có) được loại và số lượng được ghi trong config.

## Quy trình cố định

- Train: toàn bộ train của từng miền, không augmentation/chuẩn hóa bổ sung.
- Val: chọn best checkpoint bằng macro-F1, không dùng test để chọn epoch/cấu hình.
- Test: đánh giá một lần sau khi nạp best checkpoint, inference ở eval mode.
- AdamW, LR 1e-3, weight decay 1e-4, batch 64, tối đa 100 epoch.
- ReduceLROnPlateau theo val F1, factor 0.5, patience 5; early stopping patience 15.
- Đơn vị metric trong summary/history là %, classification report sklearn là 0–1.
- Một seed không có ước lượng std; đây là mốc supervised đầy đủ nhãn của Standard,
  không phải trần tuyệt đối và không phải so sánh ngang ngân sách nhãn với SSL K-shot.

Trước khi train, runner kiểm tra đủ 12 split, shape, giá trị hữu hạn, đủ năm lớp,
checksum đầu vào và subject không giao nhau nếu có metadata `subjects`. Không tự
tạo val hoặc chia lại dữ liệu. Nếu thiếu metadata subject, runner thông báo không
xác minh được phân tách subject; shape/checksum không chứng minh độc lập phiên.

## Chạy local

Từ root repository, dùng Python environment có torch, numpy, scikit-learn, matplotlib:

```bash
PYTHON_BIN=.venv/bin/python bash experiments/supervised_in_domain/run.sh --dry-run
PYTHON_BIN=.venv/bin/python bash experiments/supervised_in_domain/run.sh --device cuda
```

Không có GPU có thể dùng `--device cpu`. Mặc định `auto` chọn CUDA nếu có.
File `.sh` chạy lần lượt cả bốn miền; `--domains` chỉ cần khi kiểm tra riêng.

Smoke test (không dùng số liệu này làm kết quả chính):

```bash
PYTHON_BIN=.venv/bin/python bash experiments/supervised_in_domain/run.sh \
  --domains uci_har --epochs 2 --output /tmp/supervised_in_domain_smoke
```

## Dữ liệu Kaggle

Upload code **phiên bản có thư mục này**, cùng dữ liệu processed đã giải nén.
Không cần checkpoint SSL hay raw data. Cấu trúc dữ liệu:

```text
processed/
  uci_har/{train,val,test}.pt
  motion_sense/{train,val,test}.pt
  hhar/hhar_phone/{train,val,test}.pt
  hhar/hhar_watch/{train,val,test}.pt
```

### Cell 1 — clone code (nếu chưa có), kiểm tra phiên bản

Nếu clone đã tồn tại thì cell không pull hoặc sửa thay đổi đang có. Cần đưa
runner mới lên GitHub hoặc upload code vào clone trước khi chạy các cell.

```python
from pathlib import Path
import subprocess
import sys

PROJECT = Path('/kaggle/working/CrossDomain-HAR-SSL')
if not PROJECT.exists():
    subprocess.run(['git', 'clone', 'https://github.com/Dungx1107/CrossDomain-HAR-SSL.git', str(PROJECT)], check=True)
assert (PROJECT / 'experiments/supervised_in_domain/run.sh').is_file(), 'Clone chưa có runner mới; cập nhật code trước.'
# Kaggle thường đã có các package này. Chỉ cài nếu môi trường của bạn thiếu:
# %pip install numpy scikit-learn matplotlib
```

### Cell 2 — tự tìm processed, kiểm tra đủ split + GPU (không train)

Chạy các cell theo thứ tự. Nếu Input có nhiều bộ processed, đặt PROCESSED_OVERRIDE
thành đường dẫn processed chính xác, không tự chọn ngẫu nhiên một bộ.

```python
import os
import torch

PROCESSED_OVERRIDE = None  # ví dụ '/kaggle/input/my-data/processed'
def complete_root(root):
    folders = ['uci_har', 'motion_sense', 'hhar/hhar_phone', 'hhar/hhar_watch']
    return all((root / folder / f'{split}.pt').is_file()
               for folder in folders for split in ['train', 'val', 'test'])

if PROCESSED_OVERRIDE:
    processed = Path(PROCESSED_OVERRIDE)
    assert complete_root(processed), 'Thiếu train/val/test của một trong bốn miền.'
else:
    candidates = {p.parent.parent.resolve()
                  for p in Path('/kaggle/input').rglob('train.pt')
                  if p.parent.name == 'uci_har' and complete_root(p.parent.parent)}
    assert len(candidates) == 1, f'Tìm thấy {len(candidates)} bộ dữ liệu: {sorted(map(str, candidates))}; đặt PROCESSED_OVERRIDE.'
    processed = next(iter(candidates))
assert torch.cuda.is_available(), 'Bật GPU trong Kaggle Settings trước khi chạy.'
OUTPUT = Path('/kaggle/working/outputs_evaluation/supervised_in_domain')
RUN_ENV = dict(os.environ, PYTHON_BIN=sys.executable, PROCESSED_ROOT=str(processed), RESULT_DIR=str(OUTPUT))
subprocess.run(['bash', str(PROJECT / 'experiments/supervised_in_domain/run.sh'),
                '--device', 'cuda', '--dry-run'], cwd=PROJECT, env=RUN_ENV, check=True)
```

### Cell 3 — chạy chính thức bốn miền, lưu log

```python
OUTPUT.mkdir(parents=True, exist_ok=True)
with (OUTPUT / 'run.log').open('a') as log:
    with subprocess.Popen(
        ['bash', str(PROJECT / 'experiments/supervised_in_domain/run.sh'), '--device', 'cuda'],
        cwd=PROJECT, env=RUN_ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    ) as process:
        for line in process.stdout:
            print(line, end='')
            log.write(line)
            log.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Runner thất bại, exit code {code}; xem run.log')
```

### Cell 4 — xem kết quả và đóng gói tải về

```python
import pandas as pd
import shutil
from IPython.display import display, Image, FileLink

display(pd.read_csv(OUTPUT / 'summary_seed_42.csv'))
display(Image(filename=str(OUTPUT / 'summary_seed_42.png')))
archive = shutil.make_archive('/kaggle/working/supervised_in_domain_results', 'zip',
                              root_dir=OUTPUT.parent, base_dir=OUTPUT.name)
display(FileLink(archive))
```

## Đầu ra và chạy lại

```text
outputs_evaluation/supervised_in_domain/
  summary_seed_42.{csv,json,png}
  standard/<domain>/seed_42/
    config.json                 # cấu hình, counts/subjects/checksum từng split, code hash
    best_model.pt               # encoder + classifier, khởi tạo scratch
    training_history.csv
    training_curves.png
    classification_report.json
    confusion_matrix.png
    test_predictions.npz
    test_summary.json           # ghi cuối cùng, đánh dấu hoàn tất
```

Chạy lại đúng cấu hình bỏ qua miền đã hoàn tất. Miền bị ngắt **khởi động lại từ
đầu**, không resume optimizer giữa epoch. Khi thay đổi cấu hình/dữ liệu/code,
hãy dùng thư mục output mới; không trộn smoke test với run chính thức. Để tiếp
tục ở phiên Kaggle mới, giữ toàn bộ output cũ, khôi phục vào Working và giữ
cùng đường dẫn Input; Working không tự động là bản sao lưu.

Khi so sánh SSL, dùng supervised của chính miền đích làm mốc tham chiếu; không
đếm lặp mốc này như nhiều lần huấn luyện độc lập cho mỗi nguồn SSL.
