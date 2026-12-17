# CrossHAR trong dự án: implementation `shared_masked_views_v2`

## Phạm vi và nguồn đối chiếu

Đây là **CrossHAR thích nghi với backbone chung của dự án**, không phải cam kết
sao chép nguyên bản mọi chi tiết kiến trúc/siêu tham số của tác giả.

Mã chính thức đã đối chiếu:

- [models.py](https://github.com/kingdomrush2/CrossHAR/blob/main/models.py):
  `MaskedModel4Pretrain`, reconstruction head.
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

- Backbone `standard`, `tstcc`, CNN-Transformer, ViT... do người dùng chọn.
  Không thay backbone chung bằng Transformer nguyên bản của tác giả. Backbone
  pooled vẫn có giới hạn độ phân giải thời gian; latent interpolation là adapter,
  không khôi phục thông tin đã mất. Không coi đây là full reproduction.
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
  giữ thiết lập thí nghiệm của dự án.
- Downstream dùng encoder checkpoint + classifier chung; không chuyển toàn bộ
  protocol classifier/embedding source-only của bài gốc vào target few-shot.

## Dữ liệu nguồn và chọn checkpoint

Pretrain chỉ dùng `source/train.pt`; mở rộng 6× chỉ áp dụng lên tập này.
Loader validation dùng `source/val.pt` độc lập theo subject; runner báo lỗi
nếu hai tập có subject trùng nhau. Không dùng `test.pt` trong pretrain.
Giữ cách chọn checkpoint theo val loss của giai đoạn cuối. Khi transfer few-shot,
chọn k mẫu/lớp từ `target/train.pt` và đánh giá trên `target/test.pt`.

## Checkpoint và kiểm chứng

Encoder vẫn lưu `state_dict` thuần theo quy ước cũ, downstream nạp strict như
trước. Các head mới khác kiến trúc head cũ: không tái sử dụng trọng số decoder/
contrastive head cũ để tiếp tục như cùng một thí nghiệm. Dùng `--tag` mới và
`--pretrain_tag` tương ứng cho lượt v2.

Config ghi `implementation_version`, normalization, head type và mask policy.
Tests kiểm tra hai lượt encoder masked được dùng chung, reconstruction targets
của cả hai view, gradient từng nhánh, warmup, normalization và khả năng nạp
checkpoint encoder vào downstream. Kiểm tra ngắn không chứng minh tăng điểm HAR.
