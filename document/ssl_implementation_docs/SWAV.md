# SwAV trong CrossDomain-HAR-SSL

> Tài liệu mô tả implementation hiện tại. Runner đọc source `train.pt`, không
> dùng validation/test; checkpoint là encoder ở epoch cuối, không chọn theo loss.

## 1. Pipeline và nguồn dữ liệu

Entry point `scripts/02_pretrain_ssl/run_pretrain_swav.py` nhận dataset keys qua
`--datasets`, lấy `DATASETS[name]["train"]` trong registry, rồi gọi
`train_swav_encoder()`. Dataset wrapper chỉ đọc `samples`; nhãn không được dùng
cho loss hay theo dõi. Mẫu đầu vào là sáu kênh cảm biến, cửa sổ dài 128.

```text
train.pt → ContrastiveDatasetWrapper
  ├─ weak view: scaling theo timestep
  └─ strong view: permutation + jitter
      → shared encoder → GAP nếu output 3D → feature (B,128)
      → projection head → embedding (B,64), L2 normalized
      → dot prototype weights (45,64) → cosine scores (B,45)
      → Sinkhorn assignments + swapped-prediction loss
```

Train loader shuffle; `drop_last=True` nếu dataset có ít nhất một batch đầy.
Seed CLI mặc định 42. Runner mặc định `num_workers=4`, `device=cuda`.

## 2. Backbone và model head

CLI hỗ trợ năm lựa chọn:

| `--backbone` | Encoder | Đặc điểm |
|---|---|---|
| `standard` | `StandardSensorEncoder1D` | CNN bốn block; mặc định. |
| `tstcc` | `TSTCCEncoder` | CNN ba block kiểu TS-TCC. |
| `cnn_transformer` | `CNNTransformerEncoder` | CNN + Transformer. |
| `vit_1d` | `ViT1DEncoder` | Transformer 1D theo patch. |
| `cnn_lstm` | `CNNLSTMEncoder` | CNN + LSTM một chiều. |

Mọi backbone có feature dimension 128. Encoder có thể trả `(B,128)` hoặc
`(B,128,T')`; với output 3D, `AdaptiveAvgPool1d(1)` tạo vector `(B,128)`.
Projection head là `Linear(128,128) → BatchNorm1d(128) → ReLU → Linear(128,64)`
và L2 normalization. Prototype matrix `(K=45,D=64)` được khởi tạo orthogonal.
45 là giá trị cấu hình, không phải nhãn pseudo-ground-truth cố định.

`SwAVModel.forward()` trả cosine thô, chưa chia nhiệt độ. Trong train,
`prototype_weights()` L2-normalize tham số tại chỗ dưới `no_grad`, rồi trả
clone để hai forward views không làm autograd version counter lỗi; trong eval
trả tensor chuẩn hóa mới mà không sửa tham số. Gradient truyền tới prototype
đã chuẩn hóa, không qua phép normalize.

Hai view được đưa qua encoder bằng hai lượt forward riêng; BatchNorm vì vậy
tính thống kê mỗi lượt riêng. Official SwAV thường nối crops rồi forward chung,
nên đây là một khác biệt trong cách batch views của implementation HAR này.

## 3. Augmentation

`ContrastiveDatasetWrapper` tạo views online qua `TS_TCC_Augmentation`:

| View | Thao tác |
|---|---|
| Weak | Scaling mỗi timestep bởi factor `N(loc=2.0, sigma=1.1)`; factor chung cho 6 channels của timestep đó. |
| Strong | Permutation ngẫu nhiên tối đa 5 segment, sau đó Gaussian jitter `sigma=0.8`. |

Biến đổi giữ nguyên shape `(6,128)` và đồng bộ trên mọi channel. Không có
multi-crop, queue hay augmentation dành riêng cho SwAV trong runner hiện tại.

## 4. Sinkhorn và swapped loss

Với hai view có cosine scores `cos_w, cos_s ∈ R^(B×K)`:

1. Tính assignments `q_w`, `q_s` bằng `Sinkhorn(cos, epsilon=0.05, n_iters=3)`
   dưới `no_grad`. Code trừ max score toàn cục trước `exp` để ổn định số học,
   chuẩn hóa hàng/cột ba vòng rồi trả về mỗi mẫu một phân phối trên 45 prototype.
2. Tính prediction `log_p=log_softmax(cos/tau)` với `tau=0.1`.
3. Hai chiều swapped cross-entropy:

```text
L = 0.5 * ( CE(q_s, p_w) + CE(q_w, p_s) )
CE(q,p) = -mean_batch sum_k q_k * log(p_k)
```

`entropy` được tính từ phân phối prediction trung bình hai view; chỉ để monitor,
không có gradient. Nếu entropy thấp hơn `0.3*ln(45) ≈ 1.14`, trainer in cảnh
báo collapse, nhưng không dừng sớm.

## 5. Hyperparameters và optimizer

| Tham số | Mặc định | Ghi chú |
|---|---:|---|
| Feature/projection dimension | `128 / 64` | `SwAVConfig` |
| Số prototype `K` | `45` | `SwAVConfig.NUM_PROTOTYPES` |
| Prediction temperature `tau` | `0.1` | Chỉ trong softmax prediction |
| Sinkhorn `epsilon`, iterations | `0.05`, `3` | Chỉ trong Sinkhorn |
| Epochs, batch size | `40`, `64` | CLI ghi đè được |
| Learning rate | `3e-4` | `--lr` |
| Weight decay | `1e-4` | Chỉ áp dụng cho weights bậc >1, trừ prototype |
| LR warmup | `5` epochs | Linear từ `base_lr/5` đến base LR |
| Cosine floor | `1e-6` | Hard-coded trong trainer |
| Prototype freeze | Epoch đầu (`1`) | Set `prototypes.grad=None` trước optimizer step |
| Collapse warning | `0.3*ln(K)` | Monitor entropy, không early-stop |
| Seed | `42` | CLI |

Optimizer là AdamW với hai nhóm decay/no-decay. Prototype, bias và norm
parameters không dùng weight decay. Learning rate được tính thủ công mỗi epoch:
warmup tuyến tính, sau đó cosine đến `1e-6`; không dùng scheduler theo iteration.
Không có gradient clipping.

## 6. Checkpoint và artifacts

Mỗi run tạo thư mục mới (`exist_ok=False`), nên không ghi đè run đã tồn tại.
Sau epoch cuối trainer chỉ lưu `model.encoder.state_dict()`; projection head,
prototype, optimizer và Sinkhorn state không được lưu.

```text
checkpoints/ssl_pretrain/swav/base/<backbone>/<dataset>/<tag-or-default>/
    encoder.pt
    manifest.json
    history.csv
    loss_curve.png
    complexity.json       # nếu đo được
```

`manifest.json` ghi data path/hash, seed, split, backbone, cấu hình loss và
training, cùng `checkpoint_selection=last_epoch`. Complexity report tính trên
encoder. Checkpoint được downstream load strict làm encoder khởi tạo.

## 7. So với paper SwAV

| Khía cạnh | SwAV (Caron et al., NeurIPS 2020) | Repo hiện tại |
|---|---|---|
| Input/backbone | Ảnh, thường ResNet | Chuỗi cảm biến `(6,128)`, năm encoder HAR tùy chọn |
| View strategy | Multi-crop | Hai view weak/strong |
| Queue | Có thể dùng queue cho assignments | Không có queue |
| Assignment/loss | Sinkhorn + swapped prediction | Cùng nguyên tắc; `epsilon=.05`, 3 iterations, `tau=.1` |
| Optimizer | SGD + LARC trong recipe chính | AdamW, two-group weight decay |
| LR schedule | Theo iteration | Warmup + cosine tính mỗi epoch |
| Prototype freeze | Số iteration đầu | Một epoch |
| Checkpoint | Theo training loop gốc | Encoder epoch cuối |

Phần Sinkhorn và swapped prediction theo nguyên lý SwAV; backbone, augmentations,
optimizer, số prototype, lịch học và data protocol là adaptation cho HAR của
repository, không phải reproduction nguyên trạng cấu hình ảnh trong paper.

## 8. Lệnh chạy

```bash
# Source train split, default 40 epochs / batch 64
python scripts/02_pretrain_ssl/run_pretrain_swav.py \
  --datasets uci_har --backbone standard

# Test run ngắn
python scripts/02_pretrain_ssl/run_pretrain_swav.py \
  --datasets uci_har --backbone standard --epochs 1 --device cpu
```

### File triển khai liên quan

- `scripts/02_pretrain_ssl/run_pretrain_swav.py`
- `config/methods/swav_config.py`
- `engines/pretrain_ssl/swav/swav_trainer.py`
- `engines/pretrain_ssl/swav/swav_reporting.py`
- `models/ssl/swav/swav_model.py`
- `losses/swav_loss.py`
- `models/heads/projection.py`
- `utils/checkpoint_paths.py`
