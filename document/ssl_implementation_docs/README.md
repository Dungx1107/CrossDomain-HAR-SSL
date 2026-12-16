# Hướng dẫn cài đặt, cấu hình và chạy SSL

Tài liệu này là điểm vào cho các hướng dẫn chi tiết trong thư mục. Các giá trị
ở đây được đọc từ CLI, config và trainer của repository; chúng mô tả **mặc định
hiện tại**, không chứng minh rằng một lần chạy lịch sử đã dùng đúng cấu hình đó.

Tài liệu tổng thể bổ sung: [thiết kế dự án](../../docs/PROJECT_GUIDE.md),
[quy trình thực nghiệm](../../docs/EXPERIMENTS.md) và
[kết quả supervised/SSL](../../docs/RESULTS.md). Baseline supervised hiện dùng
[runner độc lập](../../experiments/supervised_in_domain/README.md), đã chạy
4 miền × 5 seed, không dùng entry point baseline cũ.

> **Cách xác nhận cấu hình của một run đã chạy:** lưu nguyên lệnh CLI và kiểm
> tra `config.json` trong thư mục checkpoint. Một số runner hiện không ghi mọi
> lựa chọn như `tc_type`/augmentation vào cùng một file; TS-TCC ghi thêm
> `tc_config.json`, còn command line cần được lưu riêng để khôi phục những
> lựa chọn không nằm trong snapshot. Repository không có log CLI đầy đủ cho
> mọi checkpoint cũ, vì vậy không thể suy ra các tham số lịch sử chỉ từ default.

## 1. Tài liệu theo phương pháp

| Tài liệu | Phạm vi |
|---|---|
| [TS-TCC](TS_TCC.md) | Temporal/Contextual Contrasting, dữ liệu, loss và transfer |
| [TS-TCC: các biến thể LSTM/TCCT/FFT](TSTCC_LSTM_LCT_TCCT_FFT.md) | Tách riêng backbone LSTM, TC-LSTM, TCCT, FFT và cách đặt tag |
| [SwAV](SWAV.md) | SwAV độc lập cho HAR |
| [PCL](PCL.md) | PCL độc lập, momentum/queue, E-step và ProtoNCE |
| [CrossHAR](CROSSHAR.md) | Pipeline pretraining CrossHAR trong repository và các giới hạn |
| [TS-TCC × SwAV](TSTCC_SWAV.md) | Hybrid TC + SwAV |
| [TS-TCC × PCL](TSTCC_PCL.md) | Hybrid TC + NT-Xent + ProtoNCE |
| [Đối chiếu paper gốc](paper_comparison/README.md) | Khác biệt paper/repository và các hướng thay đổi có thể cân nhắc |

## 2. Môi trường và cài đặt

Các lệnh sau chạy từ thư mục gốc repository. README dự án khuyến nghị Linux,
Python 3.11 và PyTorch 2.x; `requirements.txt` không khóa phiên bản Python,
CUDA hoặc mọi phiên bản package nên cần lưu lại phiên bản thực tế của máy chạy.

```bash
git clone https://github.com/Dungx1107/CrossDomain-HAR-SSL.git
cd CrossDomain-HAR-SSL

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Hoặc dùng `uv`:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

Kiểm tra PyTorch/CUDA trước khi chạy dài:

```bash
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

Danh sách package trực tiếp nằm trong [`requirements.txt`](../../requirements.txt).
Các phương pháp dùng `--device cuda` cần cài bản PyTorch phù hợp với CUDA của
máy; nếu chạy CPU, dùng `--device cpu` khi runner có tùy chọn đó. TSTCC, PCL và
các hybrid tự chọn CUDA nếu khả dụng; runner SwAV độc lập mặc định yêu cầu CUDA.

## 3. Chuẩn bị dữ liệu

Đặt dữ liệu thô ở các đường dẫn mà `config/datasets/` mong đợi, sau đó chạy
preprocessing:

```bash
python scripts/00_preprocess/preprocess_uci_har.py
python scripts/00_preprocess/preprocess_motionsense.py
python scripts/00_preprocess/preprocess_hhar.py
python scripts/00_preprocess/check_data_quality.py
```

Đầu ra và đường dẫn chính xác do
[`config/datasets/registry.py`](../../config/datasets/registry.py) cùng từng
dataset config quyết định. **Runner hiện tại** của TS-TCC, SwAV và CrossHAR-style
đọc `train.pt`; PCL và hai hybrid đọc `DATASETS[key]["all"]` (`dataset_all.pt`).
K-shot downstream đọc `train`/`test`, supervised in-domain đọc đủ
`train`/`val`/`test`. Các key là `uci_har`, `motion_sense`, `hhar_phone`,
`hhar_watch`. Checkpoint lịch sử có thể thuộc run all-source hoặc train-source;
xác định theo snapshot của run, không theo default đang có trong code.

Trước khi chạy, xác nhận file nguồn mà runner thực sự đọc và file split của
target tồn tại. Kiểm tra shape input tương thích với `(N, 6, 128)` và nhãn
được mã hóa theo quy ước preprocessing. Riêng CrossHAR lọc nhãn 0–4 trong
runner trước khi huấn luyện; các phương pháp SSL khác không dùng nhãn loss.

## 4. Tham số mặc định và lệnh pretraining

Mỗi lệnh dưới đây là lệnh CLI thực tế của runner hiện tại. Tất cả tham số
không nêu trong lệnh giữ giá trị mặc định ở config/trainer tương ứng. Chạy
`--help` để xem flags được expose; một vài tham số bên dưới chỉ sửa được trong
config Python.

### 4.1. TS-TCC và các biến thể

**Mặc định:** 60 epoch, batch 64, AdamW `lr=3e-4`, `weight_decay=3e-4`,
`TIMESTEPS=3`, `lambda1=1.0`, `lambda2=0.7`, NT-Xent temperature `0.2`,
TC hidden/depth/heads/MLP `64/4/4/64`, gradient clip `2.0`. Default backbone
`standard`; TC mặc định Transformer; augmentation mặc định `original`.
Augmentation `original`: weak view scale với `loc=2.0`, `sigma=1.1`; strong
view permutation tối đa 5 đoạn rồi Gaussian jitter `sigma=0.8`. Worker mặc
định là 2 trên CUDA và 0 trên CPU; thiết bị tự chọn CUDA nếu có. CLI không có
seed flag.

```bash
# TS-TCC mặc định trên 4 domain
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py \
  --backbone standard --epochs 60 --batch_size 64 \
  --datasets uci_har motion_sense hhar_phone hhar_watch --tag ts_default

# Thay temporal-context Transformer bằng TC-LSTM (không đổi backbone)
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py \
  --backbone standard --tc_type lstm --epochs 60 --batch_size 64 \
  --datasets uci_har --tag tc_lstm

# Dùng Conv-LSTM backbone cùng TC Transformer mặc định
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py \
  --backbone tstcc_lstm --epochs 60 --batch_size 64 \
  --datasets uci_har --tag encoder_lstm

# Kết hợp Conv-LSTM backbone + Contrastive Transformer TC + FFT augmentation
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py \
  --backbone tstcc_lstm --tc_type contrastive_transformer --aug fft \
  --epochs 60 --batch_size 64 --datasets uci_har --tag lstm_tcct_fft
```

`--tc_type` nhận `transformer`, `lstm`, `contrastive_transformer`; `--aug`
nhận `original`, `fft`. Runner tự thêm hậu tố `tclstm`, `tcct`, `fft` vào tag
theo lựa chọn, nên tên thư mục cuối có thể dài hơn `--tag`. Các lựa chọn
`--backbone` hợp lệ trong runner này: `tstcc`, `standard`, `cnn_transformer`,
`vit_1d`, `cnn_lstm`, `cnn_lstm_il`, `tstcc_lstm`.

**Phân biệt hai loại LSTM:** `--backbone tstcc_lstm` đặt LSTM sau các tầng CNN
của encoder; `--tc_type lstm` thay Transformer dùng tạo context trong nhánh TC.
Có thể bật cả hai. `lct` trong tag thí nghiệm không phải option/module trong
source hiện tại.

Các tham số không có CLI flag trong runner TS-TCC (ví dụ learning rate,
weight decay, lambda, số layer TC) dùng giá trị của trainer/config. Ghi rõ
chúng trong `config.json`/`tc_config.json` hoặc sửa config khi muốn ablation.
Xem [tài liệu biến thể](TSTCC_LSTM_LCT_TCCT_FFT.md).

### 4.2. SwAV độc lập

**Default cấu hình:** 40 epoch, batch 64, AdamW `lr=3e-4`,
`weight_decay=1e-4`, 45 prototype, projection dim 64, `tau=0.1`,
`epsilon=0.05`, 3 vòng Sinkhorn, warm-up learning-rate 5 epoch, đóng băng
prototype epoch đầu, entropy collapse warning ở `0.3 × ln(45)`. Input 6 kênh
× 128 timestep, feature dim 128. `run_pretrain_swav.py` yêu cầu `--datasets`;
mặc định device là `cuda`, `num_workers=4`.

```bash
python scripts/02_pretrain_ssl/run_pretrain_swav.py \
  --datasets uci_har motion_sense hhar_phone hhar_watch \
  --backbone standard --epochs 40 --batch_size 64 --lr 3e-4 \
  --device cuda --tag swav_default
```

Runner hỗ trợ backbone `tstcc`, `standard`, `cnn_transformer`, `vit_1d`,
`cnn_lstm`. Trainer dùng 2 view yếu/mạnh, không có multi-crop/queue và chọn
encoder có loss thấp nhất sau warm-up; khác biệt paper được mô tả ở
[đối chiếu SwAV](paper_comparison/README.md#3-swav).

### 4.3. PCL độc lập

**Default:** 60 epoch, batch 64, AdamW `lr=3e-4`, `weight_decay=1e-4`,
embedding/projection `128/64`, temperature `0.2`, EMA momentum `0.999`,
queue cấu hình `4096` (giới hạn theo số mẫu, làm tròn xuống bội số batch nhưng
tối thiểu một batch),
k-means PyTorch 20 vòng, cluster-size references `(200,100,50)`, density
smoothing `alpha=10`, clamp percentile `(10,90)`, warm-up 6 epoch chỉ với instance InfoNCE,
LR warm-up 5 epoch, seed 42. Số cụm mặc định suy ra từ `N` và
`CLUSTER_SIZES=(200,100,50)`; có thể cố định bằng `--num_clusters`.
Query mặc định là strong view; key dùng momentum encoder. DataLoader mặc
định có 4 workers và device tự chọn CUDA nếu khả dụng.

```bash
python scripts/02_pretrain_ssl/run_pretrain_pcl.py \
  --datasets uci_har --backbone standard \
  --epochs 60 --batch_size 64 --lr 3e-4 \
  --warmup_epochs 6 --queue_size 4096 --seed 42 --tag pcl_default
```

CLI backbone: `tstcc`, `standard`, `cnn_transformer`, `vit_1d`, `cnn_lstm`,
`cnn_lstm_il`, `tstcc_lstm`. Xem [PCL](PCL.md) để biết các cluster size thực
tế và cấu trúc checkpoint.

### 4.4. CrossHAR

**Default:** 60 epoch tổng; Stage A chỉ MSM trong 15 epoch đầu, Stage B joint
loss các epoch còn lại; batch 64; AdamW `lr=5e-4`, `weight_decay=1e-4`,
`alpha=6`, `beta=1` ở Stage B, NT-Xent temperature `0.2`, mask ratio `0.15`,
gradient clip `2.0`, cosine LR floor `1e-6`, seed 42. Runner mặc định
`backbone=cnn_transformer`, dataset `motion_sense`; ví dụ dưới ghi rõ
`standard`. Mở rộng 6 hoán vị 3D bật mặc định.

```bash
python scripts/02_pretrain_ssl/run_pretrain_crosshar.py \
  --backbone standard --datasets motion_sense \
  --epochs 60 --warmup_msm_epochs 15 --batch_size 64 \
  --lr 5e-4 --seed 42 --tag crosshar_default
```

`--expand_6x` được khai báo `store_true` nhưng đồng thời `default=True`, nên
CLI hiện không có cách tắt mở rộng này. Đọc
[CrossHAR](CROSSHAR.md) trước khi diễn giải split/validation: validation
pretraining hiện lấy lại các mẫu gốc source đã dùng trong training.

Input window dài 128; runner chỉ giữ nhãn ID 0–4. DataLoader dùng mặc định
`num_workers=0`; không có worker-count option trên CLI.

### 4.5. Hybrid TS-TCC × SwAV

**Default:** 60 epoch, batch 64, AdamW `lr=3e-4`, `weight_decay=3e-4`,
`TIMESTEPS=3`, TC `64/4/4/64`, 45 prototype, `tau=0.1`, `epsilon=0.05`,
3 Sinkhorn iterations, `lambda_tc=1`, `lambda_swav=1`, `lambda_cc=0`,
warm-up 5 epoch không chọn best, gradient clip `2.0`, 2 workers trên CUDA và
0 trên CPU. Không có LR scheduler; thiết bị tự chọn CUDA nếu khả dụng.

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc_swav.py \
  --backbone standard --datasets uci_har \
  --epochs 60 --batch_size 64 --lr 3e-4 --weight_decay 3e-4

# Ablation: thêm NT-Xent với trọng số 0.7, lưu namespace riêng
python scripts/02_pretrain_ssl/run_pretrain_tstcc_swav.py \
  --backbone standard --datasets uci_har \
  --epochs 60 --variant cc --lambda_cc 0.7
```

Các CLI override khác: `--num_prototypes`, `--lambda_swav`, `--min_t`,
`--warmup_epochs`, `--complexity`. TC dùng chung config TS-TCC; xem
[TS-TCC × SwAV](TSTCC_SWAV.md).
Runner này không expose `--tc_type` hoặc `--aug`; các biến thể TC-LSTM,
TCCT và FFT hiện là tùy chọn của runner TS-TCC độc lập, không phải
`tstcc_swav`.

### 4.6. Hybrid TS-TCC × PCL

**Default:** 60 epoch, batch 64, AdamW `lr=3e-4`, `weight_decay=3e-4`,
`TIMESTEPS=3`, `lambda_tc=1`, `lambda_cc=0.7`, `lambda_proto=1`,
temperature NT-Xent `0.2`, warm-up 6 epoch, `min_t=0`, k-means 20 vòng,
cluster sizes `(200,100,50)`, density `alpha=10`, target mean density
`0.2`, seed 42, clip norm `2.0`. Pha đầu chỉ TC+NT-Xent; prototype thêm
từ epoch 7 nếu warm-up giữ mặc định. Trainer dùng 2 workers trên CUDA, 0
trên CPU, và tự chọn thiết bị.

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py \
  --backbone standard --datasets uci_har \
  --epochs 60 --batch_size 64 --lr 3e-4 --weight_decay 3e-4 \
  --warmup_epochs 6 --seed 42 --tag tstcc_pcl_default

# Ablation bỏ nhánh NT-Xent
python scripts/02_pretrain_ssl/run_pretrain_tstcc_pcl.py \
  --backbone standard --datasets uci_har \
  --epochs 60 --lambda_cc 0 --tag no_cc
```

Model hiện có `prototype_nce()` trong
[`losses/pcl_loss.py`](../../losses/pcl_loss.py); các ghi chú cũ nói symbol
này còn thiếu đã lỗi thời. Điều đó chỉ xác nhận import/API trong source, không
thay thế smoke-test run trên môi trường có PyTorch và dữ liệu. Xem
[TS-TCC × PCL](TSTCC_PCL.md).
Runner hybrid cũng không expose `--tc_type` hoặc `--aug`.

## 5. Đọc outputs và tái lập

- TSTCC lưu `config.json`, `tc_config.json`, `loss_history.csv`, encoder
  checkpoint tốt nhất theo train loss và có thể có `complexity.json`.
- SwAV lưu config, log/summary, checkpoint encoder tốt nhất sau warm-up và
  complexity nếu bật.
- TSTCC×SwAV lưu `config.json`, `training_log.csv`, best encoder sau warm-up
  và encoder epoch cuối.
- PCL/TSTCC×PCL lưu config, log, summary, cluster metrics và encoder epoch
  cuối; clustering thay đổi mỗi epoch nên không được suy diễn checkpoint best
  theo training loss.
- CrossHAR lưu config, train/validation log, summary và encoder có tiêu chí
  validation riêng cho từng stage.

Để một thí nghiệm có thể so sánh với paper, ghi cả: commit/version code,
dataset version và preprocessing, source split/protocol, backbone, augmentation,
toàn bộ optimizer/scheduler/loss params, số epoch thực chạy, batch size,
seed, số GPU/device, lệnh terminal đầy đủ, checkpoint selection rule và metric
downstream. Không dùng kết quả downstream few-shot để kết luận pretraining đã
theo đúng protocol paper nếu split hoặc tập nhãn khác nhau.
