# CrossHAR trong dự án: implementation `shared_masked_views_v2`

## Phạm vi và nguồn đối chiếu

Workflow mặc định so sánh **backbone pretrain của tác giả** (`crosshar_original`)
với backbone CNN chung của dự án (`standard`) dưới cùng protocol few-shot.
Đây là đối chiếu backbone, không phải tái lập toàn bộ bài báo.

Mã chính thức đã đối chiếu:

- [models.py](https://github.com/kingdomrush2/CrossHAR/blob/main/models.py):
  `MaskedModel4Pretrain`, Transformer encoder và reconstruction head.
- [pretrain_model.json](https://github.com/kingdomrush2/CrossHAR/blob/main/config/pretrain_model.json):
  cấu hình `base_v1` của Transformer pretrain.
- [Contrastive.py](https://github.com/kingdomrush2/CrossHAR/blob/main/Contrastive.py):
  context-token Transformer, projection head.
- [train.py](https://github.com/kingdomrush2/CrossHAR/blob/main/train.py):
  hai reconstruction losses và contrastive loss dùng cùng masked representations.
- [utils.py](https://github.com/kingdomrush2/CrossHAR/blob/main/utils.py):
  augmentation trước instance normalization; mask hai view.
- [augmentations.py](https://github.com/kingdomrush2/CrossHAR/blob/main/augmentations.py):
  scaling theo thời điểm, permutation ngẫu nhiên, jitter sigma 0.01.

## Luồng hiện tại

```text
source train.pt -> lọc 5 lớp chung -> 6 hoán vị trục Acc/Gyro
  -> mẫu raw
      -> weak: scaling N(2,1.1) theo timestep -> instance norm
      -> strong: permutation các đoạn -> jitter 0.01 -> instance norm
  -> chọn ~15% thời điểm riêng cho mỗi view
     -> xác suất 0.8 zero toàn vùng chọn của view/mẫu; 0.2 giữ nguyên
     -> loss vẫn tính toàn bộ vùng chọn kể cả nhánh giữ nguyên
  -> shared encoder: z_weak_masked, z_strong_masked (chỉ 2 lượt forward)
      |-> latent alignment nếu backbone nén thời gian
      |   -> Linear -> GELU -> LayerNorm -> Linear -> reconstruction
      |   -> masked MSE cho mỗi view; L_m = (L_m_weak + L_m_strong)/2
      `-> context-token Transformer (hidden=100, depth=1, heads=4, mlp=64)
          -> Linear -> BN -> ReLU -> Linear
          -> NT-Xent giữa hai view -> L_r
Stage A: L = L_m
Stage B: L = 6*L_m + L_r
```

## Cấu hình hiện tại, từng thành phần

### Dữ liệu và backbone

- Runner đọc riêng `source/train.pt` và `source/val.pt`; nhãn ngoài các lớp
  chung `0..4` bị lọc khỏi cả hai split. Subject IDs của train/validation
  được so sánh và runner dừng nếu có subject giao nhau. `test.pt` không được
  nạp khi pretrain. Dataset mặc định của CLI là `motion_sense`.
- Mặc định `--expand_6x` bật: mỗi mẫu train được đưa qua đủ sáu hoán vị của
  trục `(x,y,z)` cho accelerometer và cùng hoán vị cho gyroscope, gồm cả identity.
  Validation không được nhân 6 lần. `--expand_6x` là `store_true` với default
  `True`, nên CLI hiện không có cờ tắt tương ứng.
- Input sau xử lý có dạng `(B, 6, 128)`. Backbones mà runner CrossHAR cho
  phép là:

| `--backbone` | Encoder | Ghi chú |
|---|---|---|
| `crosshar_original` | `CrossHAROriginalEncoder` | Transformer gốc, 1 block, hidden 72, 4 head, FFN 144, positional embedding học được. Mặc định CLI pretrain trực tiếp. |
| `standard` | `StandardSensorEncoder1D` | Backbone CNN chung bốn block, giữ nguyên kiến trúc. |
| `tstcc` | `TSTCCEncoder` | CNN ba block của TS-TCC. |
| `cnn_transformer` | `CNNTransformerEncoder` | CNN kết hợp Transformer. |
| `vit_1d` | `ViT1DEncoder` | Patch embedding + Transformer 1D. |
| `cnn_lstm` | `CNNLSTMEncoder` | CNN nối tiếp LSTM một chiều. |

  `crosshar_original` mở bảng vị trí từ 120 lên 128 để khớp cửa sổ của dự án;
  không dùng pooling hoặc chia patch, nên output là `(B, 72, 128)`. Kiến trúc giữ
  cách chuẩn hóa embedding và residual sau attention như mã gốc. Các backbone
  chung vẫn có 128 feature channels. Trainer dò `(feature_dim, feature_length)`
  bằng forward thử, rồi dừng nếu chiều feature không khớp head. Nếu encoder
  nén trục thời gian, adapter nội suy latent feature về 128 vị trí trước
  reconstruction head; thao tác đó không khôi phục thông tin thời gian đã mất.

### Augmentation và instance normalization

| Thành phần | Cách tạo / giá trị |
|---|---|
| Hoán vị vật lý | Sáu permutation trục 3D dùng chung cho 3 kênh Acc và 3 kênh Gyro; áp dụng offline lên train trước khi tạo dataset. |
| Weak view | Nhân theo từng timestep bằng một factor `N(2.0, 1.1)`, factor dùng chung cho sáu kênh của mẫu đó. |
| Strong view | Chia thành 1–7 đoạn không rỗng, xáo trộn thứ tự, rồi thêm Gaussian jitter `sigma=0.01`. |
| Instance norm | Từng kênh, theo trục thời gian, population variance (`correction=0`), `eps=1e-5`; áp dụng riêng lên từng view sau augmentation. |

Raw input cũng được instance-normalize trong dataset để tương thích API, nhưng
joint model hiện dùng hai augmented views làm reconstruction targets; `x_raw`
không tham gia objective.

### Masking — chi tiết mức timestep

Với cửa sổ dài 128 và `MASK_RATIO=0.15`, số vị trí đích là
`round(128 × 0.15) = 19` timestep, tức khoảng `14.84%` cửa sổ. Một mask timestep
được chia sẻ đồng bộ giữa cả sáu kênh; mask được tạo riêng cho từng mẫu và
từng view. Các span liên tục dài 1–10 timestep được lấy theo geometric
distribution cắt cụt với `p=0.2`; tối đa 200 lần thử để đủ 19 vị trí, sau đó
các vị trí còn thiếu được lấy ngẫu nhiên.

Sau khi đã chọn mask, mỗi **mẫu × view** có một Bernoulli quyết định độc lập:
với xác suất `MASK_PROB=0.8`, toàn bộ 19 vị trí mask bị đặt thành zero; với
xác suất `0.2`, đầu vào giữ nguyên ở các vị trí đó. Quyết định này không phải
80% timestep, cũng không phải Bernoulli riêng cho từng timestep. Dù vùng đầu
vào có bị zero hay được giữ nguyên, reconstruction loss vẫn tính trên toàn bộ
19 vị trí đã chọn. `REPLACE_PROB=0.0`; không thay vị trí bằng giá trị ngẫu nhiên.

### Mô hình, loss và lịch hai giai đoạn

- **Reconstruction head:** trên mỗi timestep latent là
  `Linear(F,F) → GELU → LayerNorm(eps=1e-12) → Linear(F,6)`. Nếu encoder output
  ít hơn 128 timestep, latent được nội suy tuyến tính trước head.
- **Masked signal modeling (MSM):** tính MSE chỉ trên các vị trí mask cho
  weak và strong view, rồi lấy trung bình:
  `L_m = (L_m,weak + L_m,strong) / 2`.
- **Contrastive regularization:** context-token `Seq_Transformer` có hidden
  size 100, depth 1, 4 heads, MLP size 64; projection
  `Linear(100,F/2) → BN → ReLU → Linear(F/2,F/4)`. NT-Xent dùng
  `temperature=0.2`; hai views cùng mẫu là positive, các view khác trong batch
  là negatives.
- **Giai đoạn A:** epoch 1–15 mặc định, `L_total=L_m` (`alpha=1`, `beta=0`).
  **Giai đoạn B:** epoch 16–60 mặc định, `L_total=6 L_m + 1 L_r`.

| Siêu tham số | Mặc định hiện tại | Nguồn |
|---|---:|---|
| `EPOCHS`, `BATCH_SIZE` | 60, 64 | `CrossHARConfig` / CLI |
| Learning rate | `5e-4` | `CrossHARConfig.LEARNING_RATE` / `--lr` |
| Weight decay | `1e-4` | `CrossHARConfig.WEIGHT_DECAY` |
| LR scheduler | cosine, `T_max=epochs`, `eta_min=1e-6` | `CosineAnnealingLR` |
| `WARMUP_MSM_EPOCHS` | 15 | Stage A |
| `MASK_RATIO`, `MASK_PROB`, `REPLACE_PROB` | `0.15`, `0.8`, `0.0` | Mask/config |
| Mask span | 1–10 timestep; truncated geometric `p=0.2` | `SegmentMaskGenerator` |
| `ALPHA`, `BETA` ở Stage B | `6.0`, `1.0` | Trọng số MSM và contrastive |
| NT-Xent temperature | `0.2` | `CrossHARConfig.TEMPERATURE` |
| Gradient clipping | norm `2.0` | `GRAD_CLIP_MAX_NORM` |
| Seed | `42` | `--seed`; seed cho model, augmentation và DataLoader |

Optimizer là AdamW trên toàn bộ pretraining model, gồm encoder và hai head.
Mỗi epoch train xong được đánh giá trên source validation. Khi bắt đầu Stage B,
best-validation-loss được reset; trong Stage B checkpoint được chọn theo
`val_loss_total`. Validation augmentation/mask vẫn được sinh online, do đó
val loss có stochasticity từ views/mask dù model đang ở eval mode.

`x_neg`/`x_pos` là tên biến cũ: **cả hai là positive pair**, không phải negative
pair. Negative của NT-Xent là các mẫu khác trong batch. Dataset vẫn trả ba
phần tử để tương thích trainer; phần tử `x_raw` không còn là reconstruction
target trong joint forward. `x_recon` trả về là reconstruction của weak view.

## Những sai lệch đã sửa

1. Thay decoder Transformer 2 tầng tự thêm bằng head reconstruction MLP kiểu
   reference. Với backbone có pooling, nội suy **latent features trước head**,
   không nội suy tín hiệu đã dự đoán sau head.
2. Bỏ Transformer context map + average pooling tự thêm; dùng context token
   Transformer và projection dimensions thích nghi `F/2 -> F/4`.
3. Tái tạo cả hai augmented views và dùng cùng masked encoder outputs cho cả
   hai mục tiêu, thay cho raw-only MSM + contrastive trên clean views riêng.
4. Stage A dùng MSM không nhân hệ số 6, giống công thức warmup của code gốc.
5. Augment raw trước khi instance normalize; dùng population variance với
   epsilon bên trong căn bậc hai, khớp `nn.InstanceNorm1d`.
6. Strong view dùng 1..7 đoạn ngẫu nhiên và jitter 0.01. Permutation giữ đủ mọi
   timestep kể cả độ dài không chia hết, không tạo đoạn rỗng.
7. Khi transfer checkpoint tên chuẩn `crosshar_...`, classifier chuẩn hóa đầu
   vào bằng instance norm giống pretrain. Các phương pháp khác giữ nguyên.
8. Giữ các sửa trước: scaling theo timestep không bị normalization triệt tiêu;
   NT-Xent không đếm positive hai lần.

## Những khác biệt có chủ đích vẫn giữ

- `crosshar_original` chỉ tái hiện Transformer dùng trong pretrain và được huấn
  luyện lại trong dự án; không nạp checkpoint công bố của tác giả. `standard` và
  các backbone cũ vẫn chọn được. Với backbone pooled, latent interpolation chỉ
  là adapter, không khôi phục thông tin đã mất.
- Sinh augmentation online thay vì cố định hai view một lần khi tạo dataset.
- Mask policy đã sửa theo repo gốc: chọn khoảng 15% thời điểm; **mỗi view/mẫu**
  có xác suất 80% zero toàn bộ vùng chọn và 20% để nguyên. Không phải chia
  chính xác 80/20 bên trong từng vùng chọn. Loss vẫn tính trên toàn bộ 15% đã
  chọn, kể cả khi đầu vào được giữ nguyên. Config [mask.json](https://github.com/kingdomrush2/CrossHAR/blob/main/config/mask.json)
  đặt `mask_prob=0.8`; `replace_prob` mặc định 0 trong [MaskConfig](https://github.com/kingdomrush2/CrossHAR/blob/main/config.py).
  Khẳng định trước đây “repo gốc zero toàn bộ vùng chọn ở mọi mẫu” là sai.
- Các span mask dài tối đa 10, lấy mẫu theo phân phối geometric cắt cụt p=0.2;
  đảm bảo đủ số vị trí và không bỏ timestep cuối như lỗi biên trong code gốc.
- Optimizer, LR schedule, batch, epochs, số kênh và protocol target few-shot
  là adaptation của dự án: AdamW `5e-4`, weight decay `1e-4`, cosine schedule,
  batch 64 và 60 epoch mặc định; không phải mặc định chung của mã CrossHAR gốc.
- Downstream dùng encoder checkpoint + classifier chung; không chuyển toàn bộ
  protocol classifier/embedding source-only của bài gốc vào target few-shot.

## Dữ liệu nguồn và chọn checkpoint

Pretrain chỉ dùng `source/train.pt`; mở rộng 6× chỉ áp dụng lên tập này.
Loader validation dùng `source/val.pt` độc lập theo subject; runner báo lỗi
nếu hai tập có subject trùng nhau. Không dùng `test.pt` trong pretrain.
Giữ cách chọn checkpoint theo val loss của giai đoạn cuối. Khi transfer few-shot,
chọn k mẫu/lớp từ `target/train.pt` và đánh giá trên `target/test.pt`.

## Checkpoint và kiểm chứng

```text
checkpoints/ssl_pretrain/crosshar/base/<backbone>/<dataset>/<tag-or-default>/
    encoder.pt
    manifest.json
    training_summary.json
    history.csv
    pretrain_loss_curve.png
    complexity.json                 # nếu đo được
```

Chỉ `encoder.state_dict()` được lưu; downstream nạp strict như trước. Head
decoder/contrastive không nằm trong checkpoint. Mỗi run tạo thư mục mới
(`exist_ok=False`), nên phải dùng tag/path mới thay vì ghi đè. Manifest ghi
`shared_masked_views_v2`, data hash, train/val sizes, backbone, feature shape,
mask policy, normalization, loss weights, schedule, seed và tiêu chí chọn
checkpoint. Không tái sử dụng head cũ để tiếp tục như cùng một thí nghiệm.

Config ghi `implementation_version`, normalization, head type và mask policy.
Tests kiểm tra hai lượt encoder masked được dùng chung, reconstruction targets
của cả hai view, gradient từng nhánh, warmup, normalization và khả năng nạp
checkpoint encoder vào downstream. Kiểm tra ngắn không chứng minh tăng điểm HAR.
