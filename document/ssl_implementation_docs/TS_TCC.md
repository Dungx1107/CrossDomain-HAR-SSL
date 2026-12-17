# TS-TCC trong CrossDomain-HAR-SSL

> Tài liệu này mô tả code hiện có, không đồng nhất mọi cấu hình với paper
> Eldele et al. (IJCAI 2021). Runner mặc định pretrain trên source `train.pt`;
> chỉ encoder của epoch cuối được xuất để dùng cho downstream.

## 1. Pipeline và dữ liệu

Entry point `scripts/02_pretrain_ssl/run_pretrain_tstcc.py` lấy
`DATASETS[name]["train"]` từ `config/datasets/registry.py`. Mặc định chạy
`uci_har` và `motion_sense`; cũng hỗ trợ `hhar_phone`, `hhar_watch`. Không dùng
nhãn, validation hay test trong loss pretraining. `ContrastiveDatasetWrapper`
đọc `samples`, ép `float32`, không áp dụng normalization bổ sung, rồi online
tạo hai view cùng shape `(6,128)`.

```text
train.pt: samples (N,6,128)
   └─ weak/strong hoặc weak/FFT views (B,6,128)
        └─ shared encoder → z_w, z_s (B,128,T_out)
             ├─ Temporal Contrasting hai chiều → L_TC
             └─ context vectors → NT-Xent → L_CC
                  L = lambda1*L_TC + lambda2*L_CC
```

Batch sampler shuffle; `drop_last=True` khi dataset có ít nhất một batch đầy.
Seed mặc định 42. Runner dùng 2 workers khi CUDA sẵn có, nếu không thì 0.

## 2. Backbone và horizon TC

CLI hỗ trợ bảy backbone; tất cả phải trả feature map `(B,128,T_out)` vì TC
cần trục thời gian. Backbone được tạo bởi `models/encoders/builder.py`.

| CLI `--backbone` | Encoder | Ghi chú |
|---|---|---|
| `standard` | `StandardSensorEncoder1D` | CNN sensor 1D; horizon mặc định `K=3`. |
| `tstcc` | `TSTCCEncoder` | CNN ba block kiểu TS-TCC; với input `(6,128)` trả `(B,128,18)`, `K=6`. |
| `cnn_transformer` | `CNNTransformerEncoder` | CNN + Transformer. |
| `vit_1d` | `ViT1DEncoder` | Transformer 1D theo patch. |
| `cnn_lstm` | `CNNLSTMEncoder` | CNN + LSTM một chiều. |
| `cnn_lstm_il` | `InterleavedCNNLSTMEncoder` | LSTM một chiều đan sau các block CNN. |
| `tstcc_lstm` | `TSTCCLSTMEncoder` | CNN kiểu TS-TCC + LSTM sau mỗi block; encoder dùng trong recipe Zou hoàn chỉnh. |

Các tham số kiến trúc do `build_encoder()` đặt:

| Backbone | Cấu hình trong factory |
|---|---|
| `standard` | Conv blocks `6→32 (k7) →64 (k5) →96 (k5) →128 (k3)`; mỗi block BN/ReLU/MaxPool2; input 128 cho ra `(B,128,8)`. |
| `tstcc` | Conv `6→32→64→128`, kernel 8, stride 1, padding 4; MaxPool2/padding1; dropout `0.35` ở block đầu; output `(B,128,18)`. |
| `cnn_transformer` | `d_model=128`, `nhead=4`, 2 Transformer layers, FFN=256, dropout=0.1. |
| `vit_1d` | Patch size 16, `d_model=128`, 4 heads, 2 layers, FFN=256, dropout=0.1. |
| `cnn_lstm` | Feature 128, một LSTM layer, unidirectional. |
| `cnn_lstm_il` | LSTM unidirectional tại block `(1,2,3,4)`, không residual. |
| `tstcc_lstm` | CNN kiểu TS-TCC ba block, LSTM unidirectional sau mỗi block, dropout 0.35. |

`TIMESTEPS=None` nghĩa là suy horizon từ **output thật** của encoder:
`standard=3`, `tstcc=6`, backbone khác `max(1, floor(0.4*T_out))`. `--timesteps`
ghi đè luật này; model yêu cầu `1 <= K < T_out`. Việc probe output chạy ở eval
và giữ nguyên mode/RNG/buffer của encoder.

## 3. Hai biến thể module Temporal Contrasting

### 3.1. `tc_type=transformer` — TS-TCC gốc trong repo

Sau encoder, mỗi feature map được L2-normalize theo chiều feature. Với mỗi
hướng, `TC.forward()` tự lấy một cutoff `t` độc lập trong
`[0, T_out-K-1]`. Prefix của view nguồn `z_a[:, :t+1]` vào Seq_Transformer;
view đích cung cấp K latent tương lai `z_b[t+1:t+K+1]`.

Seq_Transformer dùng projection `128→64`, learnable CLS token và 4 Transformer
layer (`hidden=64`, `heads=4`, `MLP=64`). Hai hướng tạo context `c_t`; mỗi
context qua `Linear(64,64) → BatchNorm1d → ReLU → Linear(64,32)`. Mỗi horizon
có một linear `W_k: 64→128`. Temporal InfoNCE chấm target tương lai với dự đoán
của các mẫu trong batch; positive là cùng mẫu (đường chéo).

### 3.2. `tc_type=lstm` — thay context Transformer bằng LSTM

Giữ cách lấy horizon target, `W_k`, temporal InfoNCE và projection head của
biến thể trên; thay Seq_Transformer bằng LSTM một chiều `input=128`,
`hidden=64`, mặc định một layer. `c_t` là hidden state cuối của prefix.
Đây là lựa chọn kiến trúc của repository, không phải TS-TCC nguyên bản.

### 3.3. `tc_type=contrastive_transformer` — TCCT trong Zou et al.

Với TCCT, model **không** L2-normalize feature maps trước TC; cutoff `t` được
lấy một lần và dùng chung cho hai hướng. Mỗi hướng đưa `[CLS, prefix view A]`
qua Transformer encoder (`depth=4`, `hidden=64`, `heads=4`, `FFN=64`), dùng
future của view B làm decoder target (`decoder depth=4`, dropout `0.1`,
sinusoidal positional encoding), rồi project decoder output về 128 chiều.
Các dự đoán được đối chiếu với K latent tương lai của view A bằng cross-entropy
trên các candidate timestep của chính cửa sổ đó. Context CLS vẫn đi qua
projection head `64→64→32` cho contextual loss.

Đây là triển khai cụ thể của bài báo trong repo; cách diễn giải candidate
future-window và positional encoding là các lựa chọn thể hiện trong code, không
phải khẳng định mọi chi tiết đều được paper quy định.

## 4. Augmentation

CLI chọn `--aug original` (mặc định) hoặc `--aug fft`. Tạo view mỗi lần
`__getitem__`, không materialize cố định.

| Mode / view | Thao tác hiện tại |
|---|---|
| `original`, weak | Scaling theo timestep: factor `N(loc=2.0, sigma=1.1)`, dùng chung cho sáu channel tại timestep đó. |
| `original`, strong | Permutation ngẫu nhiên tối đa 5 segment, sau đó Gaussian jitter `sigma=0.8`. |
| `fft`, weak | Gaussian jitter `N(0,0.8)`. |
| `fft`, second view | Permutation tối đa 8 segment không rỗng; `rFFT`; scale từng frequency bin bằng `N(2.0,1.1)` (mỗi mẫu, shared across channels); monotonic frequency warp với bước `Beta(0.5,0.5)` và giữ hai đầu phổ; `irFFT`. |

Với `original`, implementation lấy split candidates từ `T-2`, như phép
permutation trong code TS-TCC tham chiếu; vì vậy cách sinh boundaries không
được ép thành các đoạn không rỗng. Với `fft`, cờ `nonempty_segments=True`
đảm bảo các đoạn không rỗng. Input `(128,6)` tự được transpose về `(6,128)`.

## 5. Loss và hyperparameters

```text
L_TC = L_TC(weak → strong) + L_TC(strong → weak)
L_CC = NT-Xent(context_weak, context_strong)
L_total = 1.0 * L_TC + 0.7 * L_CC
```

`NTXentLoss` L2-normalize contexts, dùng cosine similarity, temperature `0.2`
và positives là hai context cùng mẫu; các mẫu khác trong batch là negatives.

| Hyperparameter | Giá trị mặc định | Nguồn / ghi chú |
|---|---:|---|
| `in_channels`, `feature_dim`, `seq_len` | `6`, `128`, `128` | Dataset configs |
| `timesteps` | Tự suy theo backbone | Có thể đặt `--timesteps` |
| `TC_HIDDEN_DIM`, `TC_DEPTH`, `TC_HEADS`, `TC_MLP_DIM` | `64`, `4`, `4`, `64` | `TSTCCConfig` |
| TSTCC backbone kernel/dropout | `8`, `0.35` | `TSTCCEncoder` |
| `LAMBDA1`, `LAMBDA2`, `TEMPERATURE` | `1.0`, `0.7`, `0.2` | `TSTCCConfig` |
| `EPOCHS`, `BATCH_SIZE` | `60`, `64` | Không thuộc recipe Zou đầy đủ |
| Learning rate, weight decay | `3e-4`, `3e-4` | Trainer defaults |
| Optimizer thường | AdamW, betas `(0.9,0.999)` | Cả encoder và TC |
| Gradient clipping | norm `2.0` | Sau backward, trước step |
| LR scheduler | Không có | LR cố định |
| Seed | `42` | CLI |

**Recipe Zou đầy đủ** chỉ được nhận diện khi cả ba tùy chọn đồng thời là
`backbone=tstcc_lstm`, `tc_type=contrastive_transformer`, `aug=fft`. Khi thỏa
đúng bộ này, CLI mặc định `100` epoch và batch `128`, optimizer là Adam với
betas `(0.9,0.99)`. Khi người dùng truyền `--epochs` hoặc `--batch_size`, giá
trị CLI được dùng. Một ablation riêng lẻ không tự kích hoạt recipe này.

## 6. Train, checkpoint và artifacts

`train_tstcc_encoder()` tối ưu toàn model mỗi batch, ghi train loss và gradient
norm. Không có source validation/checkpoint selection theo loss. Sau epoch
cuối, chỉ `ssl_model.encoder.state_dict()` được lưu; TC, projection/context
heads và optimizer không nằm trong checkpoint. Thư mục run không được ghi đè
(`exist_ok=False`).

```text
checkpoints/ssl_pretrain/tstcc/<variant>/<backbone>/<dataset>/<tag-or-default>/
    encoder.pt
    manifest.json
    tc_config.json
    history.csv
    loss_curve.png
    complexity.json                 # nếu đo được
```

`<variant>` là `base` cho transformer + original; `tc_lstm`, `tcct`, `fft` hoặc
kết hợp như `tcct_fft` cho cấu hình khác. Path được tạo bởi
`utils/checkpoint_paths.py`; `manifest.json` lưu data path, batch, LR, optimizer,
seed, augmentation, TC type, horizon đã resolve, cutoff policy và normalization.

## 7. Paper alignment và khác biệt cần nêu khi báo cáo

| Phần | Mã gốc TS-TCC | Repo hiện tại |
|---|---|---|
| Dữ liệu | Paper/repository dùng cấu hình HAR của họ | 6-channel windows `(6,128)` và source `train.pt` của dự án |
| Backbone | CNN TS-TCC | Có 7 lựa chọn; mặc định CLI `standard`, không phải mặc định tự động chọn `tstcc` |
| Horizon | Giá trị cấu hình theo benchmark gốc | Tự suy theo encoder (`standard=3`, `tstcc=6`, khác `floor(0.4*T_out)`) |
| TC | Seq_Transformer + K future predictors | Default giữ cấu trúc này; thêm LSTM và TCCT variants |
| Optimizer | Adam, betas `(0.9,0.99)` trong recipe paper | Mặc định AdamW; chỉ bộ recipe Zou đầy đủ chuyển sang Adam |
| Augmentation | Scaling/permutation/jitter của TS-TCC | `original` dùng scaling `N(2,1.1)` / permutation+noise `0.8`; `fft` là biến thể bổ sung |
| Checkpoint | Encoder phục vụ downstream | Lưu encoder epoch cuối, không chọn best |

Vì vậy chỉ cấu hình `tstcc_lstm + contrastive_transformer + fft` mới kích hoạt
các default epoch/batch và optimizer của Zou. Các cấu hình mặc định khác là
implementation/adaptation của dự án; không mô tả chung chúng là reproduction
đầy đủ paper.

## 8. Lệnh chạy

```bash
# Default TS-TCC trên source train split
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py \
  --datasets uci_har --backbone tstcc --epochs 60 --batch_size 64

# Recipe Zou đầy đủ (epochs=100, batch=128 nếu không override)
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py \
  --datasets uci_har --backbone tstcc_lstm \
  --tc_type contrastive_transformer --aug fft
```

### File triển khai liên quan

- `scripts/02_pretrain_ssl/run_pretrain_tstcc.py`
- `config/methods/tstcc_config.py`
- `engines/pretrain_ssl/tstcc/tstcc_trainer.py`
- `models/ssl/tstcc/{settings.py,augmentations.py,tc.py,tc_lstm.py,tc_contrastive.py,ts_tcc_model.py}`
- `models/encoders/builder.py`
- `losses/nt_xent.py`
