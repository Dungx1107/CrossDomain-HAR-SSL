# Đối chiếu implementation với bài báo gốc

Tài liệu này so sánh **source code hiện có** với bài báo và repository tham
chiếu. Nó không tuyên bố tái lập hoàn toàn paper. Các đề xuất ở cuối mỗi phần
là lựa chọn để cân nhắc; chưa có thay đổi code nào được thực hiện theo các đề
xuất đó.

## Cách đọc và mức độ chắc chắn

- **Code hiện tại:** kiểm tra runner, config, model, loss và trainer của repo.
- **Paper/repository gốc:** link chính thức được đính kèm từng phương pháp;
  với một số publisher không cho đọc toàn văn tự động, đối chiếu paper ở mức
  abstract/kiến trúc công khai và không bịa chi tiết hyperparameter.
- **“Khác” không đồng nghĩa “sai”:** sensor HAR với tập dữ liệu nhỏ có thể cần
  batch, encoder, optimizer và augmentation khác ImageNet/time-series gốc.
  Nhưng cần gọi đó là adaptation, không phải reproduction nguyên bản.
- Khi có checkpoint cũ, ưu tiên `config.json` của chính run hơn bảng default
  trong tài liệu. Repo hiện không giữ command log đầy đủ cho mọi checkpoint.

## 1. TS-TCC

**Nguồn:** Eldele et al., IJCAI 2021,
[paper IJCAI](https://www.ijcai.org/proceedings/2021/0324.pdf),
[arXiv](https://arxiv.org/abs/2106.14112),
[code tác giả](https://github.com/emadeldeen24/TS-TCC).

### Phần tương đồng

- Hai view yếu/mạnh của cùng chuỗi; Temporal Contrasting dự đoán cross-view
  embedding tương lai; Contextual Contrasting dùng NT-Xent trên context.
- TC chạy hai hướng trong model hiện tại. `TIMESTEPS=3`, `lambda1=1.0`,
  `lambda2=0.7`, temperature `0.2` là config hiện tại.
- Nếu chọn backbone `tstcc`, encoder là TS-TCC-style 3 block và trả
  `(B,128,18)` cho input `(B,6,128)`.

### Khác biệt có ảnh hưởng

| Khía cạnh | Paper/code gốc | Repository này |
|---|---|---|
| Bài toán/dữ liệu | Thí nghiệm time-series theo benchmark paper, gồm HAR và các miền khác | 4 domain HAR đã preprocess; SSL đọc `dataset_all.pt`, sau đó đánh giá cross-domain K-shot |
| Backbone mặc định | Cấu hình/mạng benchmark của tác giả | `standard` là default: CNN 4 block, output sequence length 8; `tstcc` là tùy chọn, output length 18 |
| Timestep tương lai | Paper/code tham chiếu dùng thiết lập TS-TCC tương ứng; `K=3` là config local hiện tại | `TIMESTEPS=3`; TC LSTM/TCCT cũng lấy cùng config |
| Optimizer/training | Phải khớp thiết lập của benchmark gốc để reproduction | AdamW, `lr=3e-4`, `wd=3e-4`, 60 epoch, batch 64, không LR scheduler, gradient clipping 2.0 |
| Augmentation | Augmentation weak/strong TS-TCC theo pipeline tác giả | `original` mặc định; `fft` là tùy chọn khác. FFT/TCCT lấy từ bài Zou et al. nhưng không tự động thành reproduction đầy đủ bài đó |
| Chọn checkpoint | Protocol gốc của từng benchmark | Encoder lưu theo train total loss thấp nhất, không dùng validation |

### Kết luận so sánh

Phần objective của TS-TCC được giữ ở mức khái niệm. Các run dùng `standard`
không cùng encoder với backbone `tstcc`; ngoài ra project dùng protocol
cross-domain/SSL trên `dataset_all.pt`, khác đánh giá supervised/transfer của
paper. Nếu muốn khẳng định reproduction, cần chạy backbone/augmentation/
optimizer/epoch/split đúng cấu hình của benchmark paper và ghi rõ protocol.

## 2. PCL (độc lập)

**Nguồn:** Li et al., *Prototypical Contrastive Learning of Unsupervised
Representations*, ICLR 2021,
[OpenReview](https://openreview.net/forum?id=KmykpuSrjcq),
[repository Salesforce](https://github.com/salesforce/PCL).

### Phần tương đồng

- Kết hợp instance-level contrast với prototype-level ProtoNCE và cập nhật
  cluster/prototype từ representation không nhãn.
- PCL độc lập trong repo dùng momentum encoder + queue cho instance contrast,
  multi-level k-means ở E-step, rồi cập nhật query encoder ở M-step.
- Warm-up instance-only phản ánh ý tưởng khởi tạo representation trước khi
  dùng prototype objectives; nhãn hoạt động không đi vào loss.

### Khác biệt có ảnh hưởng

| Khía cạnh | Paper/repository PCL gốc | Repository này |
|---|---|---|
| Domain | ImageNet, ResNet; code chính thức hướng tới multi-GPU DDP | Sensor HAR 6×128; backbone CNN/Transformer/LSTM tùy chọn |
| K-means | Official implementation dùng FAISS-GPU | Lloyd k-means viết bằng PyTorch; 20 vòng |
| Optimizer | Official README đưa ví dụ SGD `lr=0.03`, batch 256; paper setup phụ thuộc PCL version | AdamW `lr=3e-4`, batch 64, `wd=1e-4` |
| Epoch/warm-up | Official PCL model zoo có runs 200 epoch và code phân tán | Mặc định 60 epoch, 6 epoch chỉ InfoNCE; learning-rate warm-up 5 epoch là tham số riêng |
| Queue | Scale/cấu hình ImageNet của PCL | `QUEUE_SIZE=4096`, tự cắt theo dữ liệu/batch |
| Cluster scale | Nhiều mức prototype lớn theo quy mô ImageNet | K suy từ N / `(200,100,50)` hoặc đặt `--num_clusters`; toàn bộ prototype được tính trong loss |
| Metrics | Paper dùng AMI theo config ghi chú; code local monitor NMI | NMI chỉ để theo dõi, không optimize/select checkpoint |
| Augmentation | Augmentation hình ảnh của code gốc | Weak/strong TS-TCC augmentation cho chuỗi cảm biến |

### Điều cần lưu ý

Repo standalone có `ProtoNCELoss` cho queue-based objective và một hàm
`prototype_nce()` chỉ tính prototype term; hai API dùng cho standalone và
hybrid có vai trò khác nhau. Hàm hybrid **đã hiện diện** trong
[`losses/pcl_loss.py`](../../../losses/pcl_loss.py), không còn blocker import
như ghi trong tài liệu cũ.

### Hướng có thể thử nếu cần gần paper hơn

1. So sánh đúng một biến một lần: SGD so với AdamW; số epoch; số cụm/cluster
   scale; FAISS so với PyTorch implementation.
2. Không bê nguyên `lr=0.03` từ ImageNet sang HAR mà không sweep learning rate:
   batch size, backbone, dữ liệu và optimizer khác hẳn.
3. Nếu mục tiêu là PCL gốc, cần thiết kế benchmark theo paper trước rồi mới
   tuyên bố reproduction; nếu mục tiêu là HAR, ghi tên là PCL-adapted.

## 3. SwAV

**Nguồn:** Caron et al., NeurIPS 2020,
[arXiv/paper](https://arxiv.org/abs/2006.09882),
[repository gốc](https://github.com/facebookresearch/swav).

### Phần tương đồng

- Prototype assignments được tính bằng Sinkhorn-Knopp.
- Swapped prediction yêu cầu view này dự đoán assignment của view kia.
- Không cần memory bank hoặc momentum network trong SwAV cốt lõi.
- `K=45`, `tau=0.1`, `epsilon=0.05`, 3 Sinkhorn iterations là các giá trị
  code local; không nên hiểu là các giá trị phổ quát của paper.

### Khác biệt có ảnh hưởng

| Khía cạnh | SwAV paper / official repo | Repo HAR |
|---|---|---|
| Loại dữ liệu | Ảnh, ImageNet, ResNet | Chuỗi 6 kênh cảm biến; CNN/Transformer |
| Views | Crop ảnh; multi-crop tiêu biểu `2×224 + 6×96` | 2 view weak/strong từ augmentation TS-TCC, không multi-crop |
| Quy mô run | Checkpoint ImageNet 100–800 epoch, batch tới 4096; official repo có distributed training | Default 40 epoch, batch 64; one process, loader single-process per run |
| Optimizer | SGD + LARC trong official training recipe | AdamW với decay/no-decay groups, default `lr=3e-4`, `wd=1e-4` |
| Scheduler | LR/prototype-freeze theo iteration trong recipe gốc | 5 epoch linear warm-up rồi cosine theo epoch về `1e-6`; freeze prototype 1 epoch |
| Projection/prototype | Theo kiến trúc/recipe SwAV cho CNN ảnh | GAP sensor sequence → projection 128→64; 45 prototype orthogonal init, normalize trong forward |
| Checkpoint | Paper/repo protocol | Min training loss sau LR warm-up; nếu epoch không vượt warm-up thì fallback epoch cuối |

### Hướng cân nhắc

Nếu muốn so sánh gần cấu trúc SwAV gốc, thử nhiều crop/view phù hợp chuỗi
thời gian, không chỉ kéo batch lên rất cao; đo sensitivity với prototype
count và entropy. Không nhất thiết phải bắt chước 800 epoch ImageNet trên
dataset HAR nhỏ. Báo rõ đây là SwAV-style adaptation nếu giữ hai view/AdamW/
epoch schedule hiện tại.

## 4. CrossHAR

**Nguồn:** Hong et al., *CrossHAR: Generalizing Cross-dataset Human Activity
Recognition via Hierarchical Self-Supervised Pretraining*, IMWUT 2024,
[DOI/publisher](https://doi.org/10.1145/3659597).

Abstract publisher mô tả ba pha: đa dạng hóa raw sensor theo nguyên lý sinh
dữ liệu, hierarchical self-supervised pretraining, rồi fine-tune bằng một
lượng nhỏ nhãn **ở source dataset**. So với mô tả này, implementation local có
những điểm cần phân biệt:

| Khía cạnh | Paper CrossHAR (mô tả công bố) | Repo này |
|---|---|---|
| Tăng cường dữ liệu | Sensor data generation / diversify distribution | Mở rộng 6 permutation trục 3D qua `Physical3DAugmentation.expand_dataset_6x` |
| Pretraining | Hierarchical self-supervised pretraining | Stage A MSM-only rồi Stage B joint MSM + contrastive regularization |
| Fine-tuning | Abstract mô tả ít nhãn source dataset | Runner pretrain không có pha source-label fine-tuning; downstream few-shot runner dùng target train labels |
| Validation | Protocol paper cần đọc toàn văn để xác định | Runner đặt validation bằng chính dữ liệu source gốc chưa expand; đây là monitoring nội bộ, không phải held-out validation |
| Checkpoint selection | Theo protocol paper | Best val loss reset khi sang Stage B; encoder-only checkpoint |

Tài liệu [CrossHAR](../CROSSHAR.md) mô tả chi tiết các thành phần có/không có
trong source. Không gán tên CrossHAR paper cho từng module nếu chúng không
nằm trên execution path. Cần lấy toàn văn paper và đối chiếu architecture,
loss, split và stage-level schedule trước khi tuyên bố tái hiện.

## 5. TS-TCC + LSTM + Contrastive Transformer + FFT

**Nguồn:** Zou, Zhang & Zhao, *Self-Supervised Time Series Classification
Based on LSTM and Contrastive Transformer*, Wuhan University Journal of
Natural Sciences, 2022,
[DOI/publisher](https://doi.org/10.1051/wujns/2022276521).

Publisher abstract mô tả frequency-domain augmentation, encoder có ba tầng
LSTM/convolution, Contrastive Transformer cho temporal loss và contextual
loss. Repo đã cung cấp các thành phần có liên quan nhưng chúng là lựa chọn
tháo lắp trong runner TS-TCC:

| Thành phần | Bài báo mô tả | Code trong repo |
|---|---|---|
| Conv-LSTM | Encoder kết hợp CNN/LSTM | Backbone `tstcc_lstm`: 3 block CNN TS-TCC, mỗi block có LSTM một chiều |
| Frequency augmentation | FFT-based augmentation | `--aug fft`: weak jitter; view còn lại permutation rồi FFT scale/warp và inverse FFT |
| Temporal objective | Contrastive Transformer | `--tc_type contrastive_transformer`: Encoder–Decoder TCCT |
| Contextual objective | Contextual loss | Vẫn dùng NT-Xent của TS-TCC |
| Hyperparameters | Cần lấy từ full paper | Repo dùng TS-TCC config: K=3, TC hidden 64, encoder depth 4, decoder depth 4, heads 4, MLP 64, dropout 0.1 |

### Khác biệt cần xem kỹ

1. `tstcc_lstm` là encoder variant; `--tc_type lstm` là LSTM thay riêng
   `Seq_Transformer` trong TC. Hai lựa chọn khác nhau và có thể kết hợp
   `tstcc_lstm + tc_type=contrastive_transformer`.
2. `lct` là chuỗi tag, không phải module/CLI option. Không thể kết luận có LCT
   trong model chỉ dựa vào tên experiment.
3. TCCT local đưa latent tương lai của view B làm `tgt` decoder, dùng hidden
   của view A làm memory, rồi tính loss với target tương lai view A. Code dùng
   raw dot-product logits, không temperature/normalization ở temporal loss;
   decoder không causal-mask. Cần so trực tiếp Algorithm/equations paper trước
   khi gọi là faithful reproduction.
4. Thứ tự FFT view trong repo là permutation trước rồi FFT scale/warp. Các
   giá trị HAR hiện tại: max segments 8, Beta alpha 0.5, scale loc 2.0,
   sigma 1.1, weak jitter sigma 0.8.

Xem [tài liệu biến thể TS-TCC](../TSTCC_LSTM_LCT_TCCT_FFT.md) để biết command,
tag đầu ra, output shapes và checklist audit.

## 6. Hybrid TS-TCC × SwAV và TS-TCC × PCL

Hai hybrid này là **kết hợp trong repository**, không phải hai method paper
độc lập mà ta có thể gọi là reproduction paper:

| Hybrid local | Objective/local design | Không nên nhầm với |
|---|---|---|
| `tstcc_swav` | `lambda_tc * L_TC + lambda_swav * L_SwAV`; mặc định bỏ NT-Xent (`lambda_cc=0`); prototype học bằng gradient | Không phải SwAV nguyên bản: thêm TC, dữ liệu sensor và chỉ 2 views |
| `tstcc_pcl` | `lambda_tc * L_TC + lambda_cc * L_NT-Xent + lambda_proto * L_proto`; E-step k-means mỗi epoch trên context | Không phải PCL standalone: không momentum encoder/queue trong hybrid; không phải PCL paper reproduction |

Với hai hybrid, so sánh component loss/cơ chế với paper TS-TCC, SwAV hoặc
PCL; ghi rõ lịch warm-up, batch/optimizer, số prototype/cụm và checkpoint
selection là thiết kế của repository.

## Tài liệu tham chiếu

- TS-TCC: [IJCAI proceedings](https://www.ijcai.org/proceedings/2021/0324.pdf),
  [arXiv](https://arxiv.org/abs/2106.14112),
  [official code](https://github.com/emadeldeen24/TS-TCC).
- PCL: [OpenReview](https://openreview.net/forum?id=KmykpuSrjcq),
  [Salesforce official code](https://github.com/salesforce/PCL).
- SwAV: [paper/arXiv](https://arxiv.org/abs/2006.09882),
  [Meta official code](https://github.com/facebookresearch/swav).
- CrossHAR: [publisher DOI](https://doi.org/10.1145/3659597).
- LSTM and Contrastive Transformer:
  [publisher DOI](https://doi.org/10.1051/wujns/2022276521).
