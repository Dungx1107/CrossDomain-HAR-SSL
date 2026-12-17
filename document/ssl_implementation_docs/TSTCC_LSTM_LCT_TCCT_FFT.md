# Tài liệu kỹ thuật: TS-TCC + LSTM + Contrastive Transformer + FFT

## Cấu hình hiện hành theo Zou et al. (2022)

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py --datasets uci_har \
  --backbone tstcc_lstm --tc_type contrastive_transformer --aug fft --tag zou22
```

- Đủ ba thành phần mặc định 100 epoch, batch 128 và Adam (β₁=0.9, β₂=0.99).
- TCCT lấy một mốc `t` chung theo Algorithm 1. TS-TCC gốc và TC-LSTM giữ hai mốc độc lập.
- Conv–LSTM giảm `128 → 64 → 32 → 16`. Horizon mặc định là 6 theo heuristic của dự án, không phải giá trị xác nhận từ paper; có thể đặt bằng `--timesteps`.
- TCCT tính Eq. (3) bằng raw latent. Dự đoán là query; các bước của cửa sổ tương lai cùng mẫu là ứng viên, bước tương ứng là positive. Tập ứng viên là cách diễn giải của repo.
- FFT giữ scale phổ theo bin và Beta warp đơn điệu (chi tiết chưa được paper đặc tả); các đoạn hoán vị không rỗng.
- Checkpoint: `checkpoints/ssl_pretrain/tstcc/tcct_fft/tstcc_lstm/uci_har/zou22/encoder.pt`. Khi fine-tune, dùng `--method tstcc --backbone tstcc_lstm --variant tcct_fft --pretrain_tag zou22`.

Các ví dụ tag `lct_tcct_fft` và thư mục cũ bên dưới dùng để tra cứu kết quả lịch sử.

> **Phạm vi và cách đọc:** Tài liệu mô tả implementation hiện có trong
> repository và cách cấu hình để tạo run/tag `tstcc_lstm_lct_tcct_fft`. Đây là
> tổ hợp các lựa chọn của TS-TCC, không phải một method ID riêng. `lct` chưa có
> định nghĩa/module tương ứng trong source; xem mục [2](#2-giải-mã-tên-thí-nghiệm-và-giới-hạn).
> Các nhận xét về kiến trúc bên dưới ưu tiên code thực tế, không mặc định code
> tái hiện chính xác từng chi tiết của bài báo.

## 1. Tổng quan

### 1.1. Ý tưởng

Bài báo *Self-Supervised Time Series Classification Based on LSTM and
Contrastive Transformer* đề xuất cải tiến TS-TCC bằng FFT augmentation, encoder
Conv-LSTM và Contrastive Transformer có Encoder–Decoder. Trong repository, các
thành phần tương ứng nằm trong pipeline TS-TCC hiện có:

1. **Encoder `tstcc_lstm`:** ba khối convolution của TS-TCC, mỗi khối theo sau
   bởi một LSTM một chiều.
2. **Hai view augmentation:** weak view chỉ thêm Gaussian jitter; view còn lại
   hoán vị đoạn thời gian, sau đó scale và warp tín hiệu trong miền tần số.
3. **Temporal Contrasting (`tcct`):** thay module TC chuẩn bằng Transformer
   Encoder–Decoder để kết hợp context quá khứ và các token latent tương lai từ
   hai view.
4. **Contextual Contrasting:** giữ NT-Xent trên hai context projection.
5. **Transfer:** chỉ lưu encoder đã pretrain; dùng encoder này trong pipeline
   few-shot cross-domain hiện có.

Tên “LSTM” có thể chỉ encoder hoặc nhánh TC. Đây là hai lựa chọn khác nhau:
encoder `tstcc_lstm` có thể ghép với `tc_type=contrastive_transformer`; còn
`tc_type=lstm` là một TC thay thế và không chạy đồng thời với `tc_type` TCCT.

### 1.2. Luồng tổng quát

```text
dataset_all.pt (samples; nhãn không đi vào loss SSL)
        │
        ├── weak view: Gaussian jitter
        └── FFT view: permutation → rFFT → scale/warp → irFFT
                      │
                      ▼
        shared TSTCCLSTMEncoder (Conv + LSTM × 3)
        (B, 6, 128) → (B, 128, 16)
                      │
                      ├── TCCT weak → FFT
                      ├── TCCT FFT → weak
                      └── projection contexts → NT-Xent
                               │
                               ▼
              L_total = λ1·L_TC + λ2·L_CC
                               │
                               ▼
                AdamW; lưu encoder min train loss
                               │
                               ▼
            few-shot adaptation trên target domain
```

## 2. Giải mã tên thí nghiệm và giới hạn

Notebook [`compare_tstcc_lstm_lct_tcct_fft.ipynb`](../../scripts/05_analysis/compare/compare_tstcc_lstm_lct_tcct_fft.ipynb)
đọc bảng kết quả đã tổng hợp và vẽ so sánh cấu hình; notebook đó **không** chạy
pretraining. Chuỗi `tstcc/standard_ts3` hoặc
`tstcc/tstcc_lstm_lct_tcct_fft` được dùng như nhãn cấu hình khi lọc kết quả.

| Phần tên | Ánh xạ vào code | Ghi chú |
|---|---|---|
| `tstcc` | `--method tstcc` ở downstream | Đây vẫn là method ID và namespace checkpoint. Không truyền tên hybrid vào `--method`. |
| `tstcc_lstm` | `--backbone tstcc_lstm` | Backbone Conv-LSTM được `build_encoder()` hỗ trợ. |
| `lct` | Không tìm thấy module hay CLI option tên `lct` | Có thể dùng như một đoạn tag để tạo đường dẫn checkpoint; source không cho biết chính xác chữ viết tắt này có ý nghĩa gì. |
| `tcct` | `--tc_type contrastive_transformer` | Dùng `TCContrastiveTransformer`; không đồng nghĩa với `tc_type=lstm`. |
| `fft` | `--aug fft` | Chọn `TS_TCC_FFT_Augmentation`. |

Để có thư mục/tag hiển thị đúng `tstcc_lstm_lct_tcct_fft`, truyền backbone
`tstcc_lstm` và tag ban đầu `lct`. Runner tự nối `tcct` và `fft`, tạo tag cuối
`lct_tcct_fft`. Có thể truyền trực tiếp `--tag lct_tcct_fft`; runner không nối
lặp các hậu tố đã có.

> Nếu `lct` được dùng với ý nghĩa “LSTM làm temporal-context module”, cần xác
> nhận lại ý nghĩa tên: code có `tc_type=lstm`, nhưng đây là lựa chọn thay thế
> cho TCCT, không phải một thành phần chạy song song với TCCT. LSTM trong
> `backbone=tstcc_lstm` vẫn có thể chạy cùng TCCT.

## 3. Bản đồ mã nguồn

Các đường dẫn trong bảng tính từ thư mục gốc repository.

| Thành phần | File / symbol | Vai trò |
|---|---|---|
| CLI pretraining | [`scripts/02_pretrain_ssl/run_pretrain_tstcc.py`](../../scripts/02_pretrain_ssl/run_pretrain_tstcc.py) | Chọn dataset, backbone, TC, augmentation và tag. |
| Cấu hình TS-TCC | [`config/methods/tstcc_config.py`](../../config/methods/tstcc_config.py) | Loss weights, timestep, FFT và Transformer hyperparameters. |
| Dataset views | [`datasets/contrastive_dataset.py`](../../datasets/contrastive_dataset.py) | Đọc `samples`, tạo `(x_weak, x_strong)`; không trả nhãn. |
| Augmentation | [`models/ssl/tstcc/augmentations.py`](../../models/ssl/tstcc/augmentations.py) | Weak/strong chuẩn, FFT scale-warp, permutation và factory. |
| Encoder Conv-LSTM | [`models/encoders/tstcc_lstm_encoder.py`](../../models/encoders/tstcc_lstm_encoder.py) | Ba stage Conv-LSTM, đầu ra `(B,128,T_out)`. |
| Encoder factory | [`models/encoders/builder.py`](../../models/encoders/builder.py) | Ánh xạ `tstcc_lstm` sang encoder trên. |
| Model TS-TCC | [`models/ssl/tstcc/ts_tcc_model.py`](../../models/ssl/tstcc/ts_tcc_model.py) | Ghép encoder, chọn TC theo `tc_type`, NT-Xent và tổng loss. |
| TC Transformer gốc | [`models/ssl/tstcc/tc.py`](../../models/ssl/tstcc/tc.py) | Nhánh mặc định `tc_type=transformer`. |
| TC LSTM thay thế | [`models/ssl/tstcc/tc_lstm.py`](../../models/ssl/tstcc/tc_lstm.py) | Thay Seq Transformer của TC bằng LSTM; không phải TCCT. |
| TC Encoder–Decoder | [`models/ssl/tstcc/tc_contrastive.py`](../../models/ssl/tstcc/tc_contrastive.py) | `TCContrastiveTransformer`, lựa chọn `tc_type=contrastive_transformer`. |
| Instance loss | [`losses/nt_xent.py`](../../losses/nt_xent.py) | Contextual Contrasting trên hai projection context. |
| Training engine | [`engines/pretrain_ssl/tstcc/tstcc_trainer.py`](../../engines/pretrain_ssl/tstcc/tstcc_trainer.py) | Tạo loader/model, AdamW, train loop và lưu checkpoint. |
| Reporting | [`engines/pretrain_ssl/tstcc/tstcc_reporting.py`](../../engines/pretrain_ssl/tstcc/tstcc_reporting.py) | Config JSON, loss CSV/plot và complexity. |
| Checkpoint path | [`utils/checkpoint_paths.py`](../../utils/checkpoint_paths.py) | Định dạng thư mục và tên checkpoint. |
| Few-shot downstream | [`scripts/03_cross_domain/run_few_shot.py`](../../scripts/03_cross_domain/run_few_shot.py) | Nạp checkpoint theo method/backbone/tag và chạy transfer. |

## 4. Dữ liệu và luồng tensor

### 4.1. Dữ liệu

- CLI lấy file `all` của mỗi dataset từ
  [`config/datasets/registry.py`](../../config/datasets/registry.py), thường là
  `dataset_all.pt`.
- Model nhận cửa sổ cảm biến có dạng `(B, 6, 128)`: sáu kênh acc/gyro và 128
  timestep. Dataset wrapper lấy `samples` nếu file là dictionary; nhãn không
  được trả ra cho model.
- Pretraining dùng `dataset_all.pt`, không phải chỉ split train. Các cửa sổ gộp
  từ source domain có thể bao gồm dữ liệu thuộc source validation/test split;
  cần ghi rõ điều này khi mô tả protocol thực nghiệm.
- Augmentation chạy bằng NumPy trên từng mẫu; đầu ra được đổi về float tensor
  trước khi đưa vào DataLoader.

### 4.2. Encoder Conv-LSTM

`TSTCCLSTMEncoder` tái sử dụng ba conv block của `TSTCCEncoder`; sau mỗi block,
tensor được transpose thành `(B,T,C)` cho LSTM một chiều rồi transpose về
`(B,C,T)`.

| Stage | Đầu ra conv / LSTM | Hidden size |
|---|---|---:|
| `stage1` | `(B,6,128) → (B,32,64)` | 32 |
| `stage2` | `(B,32,64) → (B,64,32)` | 64 |
| `stage3` | `(B,64,32) → (B,128,16)` | 128 |

Các LSTM đều một chiều (`bidirectional=False`) để không đưa thông tin tương lai
vào biểu diễn của từng vị trí. `stage1..stage3` là ba child modules của encoder;
downstream `partial:N` có thể mở N stage cuối, với N không vượt quá 3.

### 4.3. Hai view và FFT augmentation

Ở `--aug fft`, hai view được tạo từ cùng mẫu gốc:

- **Weak:** `x_weak = x + ε`, với `ε ~ Normal(0, 0.8)` theo từng giá trị tín
  hiệu.
- **FFT view:** hoán vị ngẫu nhiên tối đa 8 đoạn theo thời gian trên tất cả kênh
  cùng lúc; sau đó tính `rFFT`, scale và warp trục tần số, rồi dùng `irFFT` để
  đưa tín hiệu về chiều dài ban đầu.

Trong `fft_scale_warp()`:

1. `rFFT` hoạt động dọc trục thời gian; với 128 điểm, phổ có 65 bin.
2. Phổ của mỗi mẫu được nhân với hệ số Gaussian có `loc=2.0`, `sigma=1.1` cho
   từng bin; hệ số được dùng chung giữa các kênh của mẫu.
3. Nếu có ít nhất ba bin, lấy bước warp từ `Beta(α,α)`, mặc định `α=0.5`, cộng
   dồn và chuẩn hóa để giữ hai đầu trục tần số. Nội suy riêng phần thực và phần
   ảo trên cùng ánh xạ cho mọi kênh.
4. `irFFT(..., n=T)` khôi phục chiều dài thời gian ban đầu.

Trong code, thứ tự của FFT view là **permutation trước, sau đó scale/warp phổ**.
Đây là chi tiết cần giữ khi so với mô tả paper hoặc tái lập phép biến đổi.
`--aug original` mới là pipeline cũ: weak scaling, strong permutation+jitter.

## 5. Temporal Contrasting bằng Contrastive Transformer

### 5.1. Chọn mốc thời gian và encoder context

Với `z_a,z_b ∈ R^{B×T×C}` (trong đó `T=16`, `C=128` cho backbone này), model
lấy một mốc ngẫu nhiên chung cho hai hướng weak→FFT và FFT→weak.
Với horizon `K` theo backbone, source chọn `t` từ `[0, T-K-1]`; K vị trí sau
`t` là các target tương lai.

Ở mỗi hướng, module:

1. chiếu feature từ `C=128` xuống `H=64`;
2. ghép một learnable context token `c_token` vào đầu chuỗi quá khứ
   `{z^A_0,…,z^A_t}`;
3. cộng sinusoidal positional encoding (mặc định bật) và chạy 4 lớp Transformer
   Encoder;
4. lấy hidden state của token đầu làm `c_t`, sau đó projection thành context
   vector 32 chiều cho NT-Xent.

### 5.2. Decoder và loss temporal theo đúng implementation

Trong `TCContrastiveTransformer.forward(features_aug1, features_aug2)`:

- `features_aug1` là view A, được dùng làm chuỗi quá khứ cho Encoder và làm
  target tương lai `z_A[t+1:t+K+1]` trong loss;
- `features_aug2` là view B; latent tương lai của B được embed làm `tgt` cho
  Transformer Decoder;
- Decoder cross-attend tới hidden sequence của A, sau đó `out_proj` đưa kết quả
  về 128 chiều;
- với mỗi prediction, logits là tích vô hướng với các latent tương lai của **cùng mẫu**.
  Đường chéo theo hai trục thời gian là positive. Loss trung bình qua `B×K`.

Viết gọn theo phép tính trong code:

$$
P^A = W_o\,\mathrm{Decoder}(\mathrm{Embed}(Z^B_{t+1:t+K}),H_A),
\qquad
S_i = P^A_i(Z^A_{i,t+1:t+K})^\top,
$$

$$
\mathcal{L}^{A,B}_{TC}
=-\frac{1}{BK}\sum_{k=1}^{K}\sum_{i=1}^{B}
\log\mathrm{softmax}(S_i)_{kk}.
$$

`TSTCCModel` gọi module hai lần, đổi vai trò A/B, rồi cộng hai loss. Ký hiệu
dưới đây ghi thứ tự input A/B, không ngụ ý Decoder chỉ dự đoán tương lai từ quá
khứ:

$$
\mathcal{L}_{TC}=\mathcal{L}^{A=W,B=F}_{TC}
+\mathcal{L}^{A=F,B=W}_{TC}.
$$

Không dùng temperature hay cosine normalization cho Eq. (3); đây là raw dot product của latent/prediction.

### 5.3. Contextual Contrasting và tổng loss

Projection head của mỗi nhánh biến `c_t` thành vector 32 chiều. `NTXentLoss`
L2-normalize hai context, ghép thành `2B` embeddings, chia cosine similarity
cho temperature `0.2`, loại self-similarity và dùng view còn lại của cùng mẫu
làm positive; view của mẫu khác trong batch là negative.

$$
\mathcal{L}_{total}=\lambda_1\mathcal{L}_{TC}
+\lambda_2\mathcal{L}_{CC},
\qquad \lambda_1=1.0,\;\lambda_2=0.7.
$$

Batch size 1 không cung cấp mẫu âm hữu ích cho hai objective tương phản; nên
dùng batch lớn hơn 1. Với benchmark chính, lệnh dưới dùng batch 128.

## 6. Hyperparameter và mặc định

| Tham số | Mặc định trong source | Phạm vi |
|---|---:|---|
| `backbone` | CLI: `standard` | Cấu hình thí nghiệm: `tstcc_lstm`. |
| `tc_type` | CLI: `transformer` | Cấu hình thí nghiệm: `contrastive_transformer`. |
| `aug` | `original` | Cấu hình thí nghiệm: `fft`. |
| `--timesteps` | Tự suy ra (6 cho `tstcc_lstm`) | Horizon K, không được cố định từ paper. |
| TC hidden/depth/heads/MLP | 64 / 4 / 4 / 64 | Hidden size, Transformer Encoder, attention heads, FFN. |
| Decoder depth | 4 | `TC_DEC_DEPTH`; không có CLI flag riêng. |
| TC dropout | 0.1 | Dùng trong Transformer Encoder/Decoder TCCT. |
| Positional encoding | Bật | Sinusoidal; `TC_USE_POS_ENC=True`. |
| `LAMBDA1`, `LAMBDA2` | 1.0, 0.7 | Temporal loss và contextual NT-Xent. |
| NT-Xent temperature | 0.2 | Contextual loss. |
| FFT `max_seg`, `alpha` | 8, 0.5 | CLI có `--fft_max_seg`, `--fft_alpha`. |
| FFT scale `loc`, `sigma` | 2.0, 1.1 | Lấy từ `TSTCCConfig`, không có CLI flag. |
| Weak-view jitter sigma | 0.8 | Lấy từ `TSTCCConfig`. |
| Epochs / batch size | 100 / 128 cho đủ bộ Zou | Cấu hình khác mặc định 60 / 64. Có thể ghi đè bằng CLI. |
| Learning rate / weight decay | `3e-4` / `3e-4` | Mặc định hàm `train_tstcc_encoder()`; CLI không expose hai flag này. |
| Gradient clipping | max norm 2.0 | Áp dụng sau backward. |

`run_pretrain_tstcc.py` có cờ `--seed`. Augmentation, lấy mốc `t` và model
khởi tạo có thành phần ngẫu nhiên, do đó không nên kỳ vọng run lặp lại bitwise
giống nhau chỉ dựa trên cùng lệnh.

## 7. Huấn luyện, checkpoint và artifacts

### 7.1. Vòng huấn luyện

Mỗi batch lấy weak/FFT view, chuyển lên device, tính tổng loss, backward, clip
gradient và cập nhật toàn bộ model bằng AdamW. `drop_last` bật nếu dataset có ít
nhất một batch đầy đủ. Trainer lưu `ssl_model.encoder.state_dict()` khi
`loss_total` trung bình train thấp hơn best trước đó; checkpoint không dựa trên
validation hay cross-domain metric.

### 7.2. Đường dẫn checkpoint

Với `--backbone tstcc_lstm --tag lct`, hậu tố `tcct` và `fft` được runner tự
thêm. Thư mục dạng:

```text
<output_root>/checkpoints/ssl_pretrain/tstcc/<dataset>/tstcc_lstm_lct_tcct_fft/
└── tstcc_tstcc_lstm_encoder_pretrained_<dataset>.pt
```

`<output_root>` là thư mục repository trong lần chạy thông thường và
`/kaggle/working` khi script nhận diện Kaggle. Downstream phải dùng
`--method tstcc --backbone tstcc_lstm --pretrain_tag lct_tcct_fft` tương ứng.

### 7.3. Artifacts khác

Trong thư mục run, reporting ghi:

- `config.json`: dataset, backbone, loss/optimizer settings, `tc_type`, FFT
  settings và device;
- `tc_config.json`: TC/TCCT dimensions, `timesteps`, dropout, positional
  encoding;
- `loss_history.csv`, `loss_curve.png`: total, TC, CC và gradient norm theo
  epoch;
- `complexity.json`: tạo nếu `measure_complexity=True` (mặc định).

Không có test-time accuracy hay transfer metric trong quá trình pretraining.

## 8. Few-shot cross-domain

Downstream giữ method là `tstcc`, backbone là `tstcc_lstm` và tag là
`lct_tcct_fft`. `run_few_shot.py` hỗ trợ:

- `full`: linear probing, đóng băng weights encoder;
- `partial:N`: mở N child stages cuối của encoder; `tstcc_lstm` có ba stage;
- `none`: full fine-tuning encoder và classifier.

Dữ liệu target dùng split `train`/`test` trong registry và năm lớp chung. Mỗi
`k_shots` là số mẫu **mỗi lớp**, không phải tổng số mẫu. Kết quả ghi dưới
`outputs_evaluation/cross_k_shot/tstcc/tstcc_lstm_lct_tcct_fft/<source>_to_<target>/`.

## 9. Lệnh kiểm tra và benchmark

Các lệnh sau chạy từ thư mục gốc repository và dùng giống nhau ở mọi môi trường.
Đảm bảo dependencies đã cài và dữ liệu đã preprocess theo registry. Cả pretrain
và downstream phải dùng cùng tag/backbone.

### 9.1. Kiểm tra CLI

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py --help
python scripts/03_cross_domain/run_few_shot.py --help
```

### 9.2. Smoke test pretrain và một cặp transfer

TS-TCC không có warm-up hoặc LR scheduler trong trainer. Hai epoch ở đây chỉ là
smoke test nhỏ cho backbone/TCCT/FFT trên một domain; sau đó chạy một cấu hình
downstream nhỏ để xác minh checkpoint có thể nạp:

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py \
  --datasets uci_har \
  --backbone tstcc_lstm \
  --tc_type contrastive_transformer \
  --aug fft \
  --epochs 2 \
  --batch_size 32 \
  --tag lct_smoke

python scripts/03_cross_domain/run_few_shot.py \
  --pairs uci_har:motion_sense \
  --method tstcc \
  --backbone tstcc_lstm \
  --pretrain_tag lct_smoke_tcct_fft \
  --k_shots 2 \
  --epochs 1 \
  --seeds 42 \
  --batch_size 10 \
  --freeze_modes full
```

Kiểm tra log có `tc_type=contrastive_transformer`, `aug_mode=fft`, không có lỗi
shape hoặc NaN/Inf; xác nhận checkpoint tồn tại ở đúng tag và downstream không
báo thiếu checkpoint. Tên `lct_smoke` cũng là nhãn tùy ý; tag cuối sau hậu tố là
`lct_smoke_tcct_fft`.

### 9.3. Pretrain đầy đủ bốn domain

Mỗi dataset được pretrain độc lập, cùng encoder/TCCT/augmentation và tag. Lệnh
dưới dùng 100 epoch và batch 128 theo cấu hình benchmark được gợi ý trong comment
downstream; nếu mục tiêu là chạy mặc định của repo, đổi thành `--epochs 60
--batch_size 64`.

```bash
python scripts/02_pretrain_ssl/run_pretrain_tstcc.py \
  --datasets uci_har motion_sense hhar_phone hhar_watch \
  --backbone tstcc_lstm \
  --tc_type contrastive_transformer \
  --aug fft \
  --epochs 100 \
  --batch_size 128 \
  --tag lct
```

Với `--tag lct`, tag cuối là `lct_tcct_fft`. CLI hiện cảnh báo rồi bỏ qua
dataset nếu thiếu file `all`; do đó kiểm tra log/checkpoint riêng của đủ bốn
domain thay vì dựa vào dòng kết thúc chung của script.

### 9.4. Đủ 12 cặp chuyển giao có hướng

Chạy sau khi đủ bốn checkpoint từ mục 9.3. Bốn domain tạo 12 cặp có hướng khi
không chuyển một domain sang chính nó:

```bash
python scripts/03_cross_domain/run_few_shot.py \
  --pairs \
    uci_har:motion_sense uci_har:hhar_phone uci_har:hhar_watch \
    motion_sense:uci_har motion_sense:hhar_phone motion_sense:hhar_watch \
    hhar_phone:uci_har hhar_phone:motion_sense hhar_phone:hhar_watch \
    hhar_watch:uci_har hhar_watch:motion_sense hhar_watch:hhar_phone \
  --method tstcc \
  --backbone tstcc_lstm \
  --pretrain_tag lct_tcct_fft \
  --k_shots 10 30 50 100 150 \
  --epochs 40 \
  --seeds 42 100 2024 7 99 \
  --batch_size 16 \
  --freeze_modes full partial:1 none
```

Lệnh này chạy LP, partial fine-tuning một stage cuối và full fine-tuning cho
từng mức shot/seed/cặp; tổng số run downstream lớn. Nếu cần đối chiếu trực tiếp
với notebook, kiểm tra trước trong
`outputs_evaluation/aggregated_k_shot_detailed.csv` rằng cấu hình gắn tag
`tstcc/tstcc_lstm_lct_tcct_fft` đã có đủ cặp, protocol và shot.

## 10. Điểm cần audit trước khi kết luận

1. **Ý nghĩa `lct`:** không có symbol/argument `lct` trong source. Hãy xác nhận
   đây chỉ là tên cấu hình hay đang thiếu một thành phần model; tránh coi tag là
   bằng chứng module đã chạy.
2. **Đầu vào Decoder:** `TCContrastiveTransformer` dùng latent tương lai của
   view B làm `tgt`, trong khi loss so output với latent tương lai của view A.
   Đây là ghép chéo theo Eq. (2) và Algorithm 1, không phải dự đoán chỉ từ quá khứ.
3. **Objective TCCT:** logits dùng raw dot product, không có temperature hoặc
   normalize ở đoạn temporal loss. Nếu paper yêu cầu scaling khác, implementation
   hiện tại có thể lệch.
4. **Paper so với repo:** Hình 3 khớp độ dài 64/32/16. Paper không đủ chi tiết để xác nhận mọi lựa chọn FFT, horizon và ứng viên của Eq. (3).
5. **Reproducibility:** lưu seed, manifest và phiên bản PyTorch; checkpoint lịch sử 65/34/18 không tương đương run mới.
6. **Notebook kết quả:** notebook so sánh chỉ tạo plot từ CSV đã có; nó không
   xác nhận checkpoint/tag hiện tại được tạo bởi đúng command bên trên và không
   tự xác minh số liệu metric.
7. **CLI help:** `run_pretrain_tstcc.py` đặt `standard` làm default backbone,
   nhưng help text của tham số ghi `vit_1d`; dựa vào giá trị parser thực tế hoặc
   truyền rõ `--backbone` như các lệnh trong tài liệu.
8. **Dòng lệnh legacy:** `run_few_shot.py` còn comment nhắc
   `scripts/run_tstcc_lct_all.sh`; không thấy script đó trong cây file được tìm
   thấy. Dùng lệnh trực tiếp ở mục 9.4 thay vì dựa vào file shell comment.

## 11. Tài liệu tham khảo

1. Zou, Y., Zhang, Y., & Zhao, X. (2022). *Self-Supervised Time Series
   Classification Based on LSTM and Contrastive Transformer*. Wuhan University
   Journal of Natural Sciences, 27(6), 521–530.
   [DOI: 10.1051/wujns/2022276521](https://doi.org/10.1051/wujns/2022276521) ·
   [Bài báo](https://wujns.edpsciences.org/articles/wujns/full_html/2022/06/wujns-1007-1202-2022-06-0521-10/wujns-1007-1202-2022-06-0521-10.html).
2. Eldele, E. et al. (2021). *Time-Series Representation Learning via Temporal
   and Contextual Contrasting*. IJCAI-21, 2352–2359.
   [DOI: 10.24963/ijcai.2021/324](https://doi.org/10.24963/ijcai.2021/324) ·
   [Implementation gốc](https://github.com/emadeldeen24/TS-TCC).
