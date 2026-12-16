# Báo cáo nghiên cứu: Học biểu diễn tự giám sát cho nhận dạng hoạt động xuyên miền

> **Phạm vi báo cáo.** Báo cáo tổng hợp lý thuyết và implementation trong repository, đối chiếu code với các snapshot thực nghiệm. Mục 9.4 giữ khảo sát biến thể TS-TCC; mục 9.5 bổ sung supervised in-domain đã hoàn tất 20 lượt và so sánh theo miền đích với SSL. Cấu hình hiện tại không được dùng thay cho config của run lịch sử. Hướng dẫn vận hành nằm trong [tài liệu dự án](../docs/PROJECT_GUIDE.md) và [quy trình thực nghiệm](../docs/EXPERIMENTS.md).

## 1. Tổng quan nghiên cứu

### 1.1. Bài toán HAR từ cảm biến quán tính

Human Activity Recognition (HAR) là bài toán suy luận hoạt động của con người từ dữ liệu cảm biến theo thời gian. Trong phạm vi này, đầu vào là các cửa sổ tín hiệu của accelerometer và gyroscope ba trục; đầu ra là một nhãn hoạt động như đi bộ, lên/xuống cầu thang, ngồi hoặc đứng. Với mỗi cửa sổ, dự án đưa tín hiệu về tensor dạng `(C,T)=(6,128)`, trong đó sáu kênh gồm ba trục gia tốc và ba trục vận tốc góc.

Gia tốc kế đo gia tốc theo hệ tọa độ thiết bị; con quay hồi chuyển đo vận tốc góc. Các tín hiệu thay đổi theo thời gian, người thực hiện, tư thế cầm/đeo và vị trí đặt thiết bị. Vì vậy HAR không chỉ là phân loại mẫu tĩnh: mô hình cần nhận ra cả đặc trưng cục bộ (biên độ, dao động, nhịp bước) lẫn quan hệ thời gian giữa các đoạn trong cửa sổ [8–10].

### 1.2. Domain shift trong HAR

Gọi dữ liệu source và target lần lượt có phân phối \(P_s(X,Y)\) và \(P_t(X,Y)\). Cross-domain HAR phát sinh khi một hoặc nhiều thành phần phân phối khác nhau:

- **Sensor/device shift:** khác phần cứng, độ nhạy, nhiễu, đơn vị hay cách hiệu chuẩn cảm biến.
- **Placement/orientation shift:** điện thoại đặt ở eo/túi quần so với thiết bị đeo ở cổ tay; trục cảm biến cũng có thể được xoay khác.
- **Subject/activity shift:** dáng đi, tốc độ thực hiện, thể trạng và phân phối hoạt động khác nhau.
- **Pipeline shift:** khác biệt về lấy mẫu, lọc, nội suy, chuẩn hóa, windowing và cách gán nhãn.

Do đó, cùng một hoạt động có thể tạo ra tín hiệu khác nhau giữa các dataset, trong khi hai hoạt động khác nhau đôi khi lại có biểu hiện tương tự. Ví dụ, đi lên và đi xuống cầu thang có chu kỳ gần nhau; vị trí cổ tay có động học khác rõ rệt với điện thoại đặt trong túi. Mô hình chỉ học \(P_s(X,Y)\) có thể dựa vào tương quan riêng của source và suy giảm khi \(P_t(X,Y)\) thay đổi.

### 1.3. Mục tiêu và phạm vi thực tế của repository

Mục tiêu có thể xác minh từ code là **so sánh các encoder được pretrain tự giám sát riêng trên từng domain, sau đó chuyển encoder sang target để huấn luyện phân loại với một lượng nhãn target giới hạn**. Sáu cấu hình pretraining được tổ chức thành các nhóm:

1. TS-TCC (`tstcc`);
2. PCL (`pcl`);
3. SwAV (`swav`);
4. CrossHAR-style implementation trong repository (`crosshar`);
5. Hybrid TS-TCC + PCL (`tstcc_pcl`) và TS-TCC + SwAV (`tstcc_swav`).

`scripts/03_cross_domain/run_few_shot.py` lấy **\(k\) mẫu cho mỗi lớp** trong tập train target, huấn luyện classifier head bằng nhãn target và đánh giá trên target test set. Các mode gồm linear probing, mở một số block cuối và full fine-tuning. Đây là **cross-domain few-shot supervised transfer/adaptation**, không phải một thuật toán domain-adversarial hay unsupervised domain adaptation: trong trainer transfer hiện tại không có domain discriminator, discrepancy loss hoặc loss học từ dữ liệu target không nhãn. Kịch bản full-data target adaptation cũng không phải protocol của `run_few_shot.py`.

Paper Cross-Domain HAR gốc trình bày khung teacher–student self-training để tận dụng dữ liệu source và cải thiện nhận diện target khi nhãn đích hạn chế [4]. Tuy nhiên, nhánh mang tên `crosshar` trong repository dùng masked sensor reconstruction và contrastive regularization; **không triển khai đầy đủ teacher–student self-training như paper**. Vì vậy trong báo cáo, “CrossHAR” khi nói về code được hiểu là *CrossHAR-style pretraining implementation của repository*, không đồng nhất với phương pháp gốc.

### 1.4. Kiểm kê tài liệu Markdown về phương pháp

Trong `document/` có bảy file Markdown lý thuyết/kỹ thuật:

| Tài liệu | Nội dung chính | Giá trị sử dụng và điểm cần hiệu chỉnh khi tổng hợp |
|---|---|---|
| [`ssl_implementation_docs/TS_TCC.md`](ssl_implementation_docs/TS_TCC.md) | TS-TCC, augmentation, TC/CC, trainer, encoder và transfer | Có thể dùng sơ đồ và mô tả luồng. Một số đoạn ghi `TIMESTEPS=6`; cấu hình code hiện tại là `3`, do đó số liệu trong báo cáo này theo code. |
| [`ssl_implementation_docs/PCL.md`](ssl_implementation_docs/PCL.md) | PCL, momentum encoder, queue, E/M-step, clustering và ProtoNCE | Nền tảng tốt cho việc truy vết implementation. PCL ở đây là Li et al. (2021), không phải bài PCL cross-domain năm 2026 được ghi trong ghi chú dự án. |
| [`ssl_implementation_docs/SWAV.md`](ssl_implementation_docs/SWAV.md) | SwAV, Sinkhorn, prototype loss, trainer và khác biệt so với code gốc | Có nhiều chi tiết implementation hữu ích. Cần phân biệt SwAV gốc multi-crop/distributed với bản 2-view, single-process và AdamW của dự án. |
| [`ssl_implementation_docs/CROSSHAR.md`](ssl_implementation_docs/CROSSHAR.md) | CrossHAR-style model, preprocessing, MSM/contrastive, transfer và caveat | Là tài liệu mô tả code có nhiều cảnh báo hữu ích. Không sử dụng các khẳng định như “đúng 100% paper”; code không có teacher–student gốc, `CrossHARClassifier` không được gọi ở transfer runner, và PSM không nằm trên đường chạy chính. |
| [`ssl_implementation_docs/TSTCC_PCL.md`](ssl_implementation_docs/TSTCC_PCL.md) | Hybrid TC + NT-Xent + clustering/prototype loss | Mô tả đúng mục tiêu kết hợp ở mức cao; các đoạn nói thiếu `prototype_nce` đã lỗi thời vì hàm này có trong `losses/pcl_loss.py` hiện tại. |
| [`ssl_implementation_docs/TSTCC_SWAV.md`](ssl_implementation_docs/TSTCC_SWAV.md) | Hybrid TC + SwAV trên context embedding | Có thể dùng sơ đồ và công thức swapped loss. Hyperparameter TS-TCC trong tài liệu cần đối chiếu config hiện tại, đặc biệt `TIMESTEPS=3`. |
| [`ssl_implementation_docs/TSTCC_LSTM_LCT_TCCT_FFT.md`](ssl_implementation_docs/TSTCC_LSTM_LCT_TCCT_FFT.md) | TS-TCC với Conv-LSTM, FFT augmentation và Contrastive Transformer | Tài liệu truy vết implementation và lệnh chạy; `lct` chỉ là tag, không phải module được xác nhận trong source. |

Các tài liệu phương pháp có phần giao nhau về preprocessing, shape, fine-tuning, và vị trí checkpoint. Báo cáo này gom các nội dung chung thành các chương riêng và giữ khác biệt từng phương pháp trong bảng đối chiếu thay vì lặp lại nguyên văn. Hai ghi chú văn bản `document/references/notes/gvhd.txt` và `take_note.txt` được xem là định hướng nghiên cứu, không phải nguồn xác nhận implementation hay paper.

## 2. Cơ sở lý thuyết

### 2.1. Supervised learning và self-supervised learning

Trong supervised learning, mô hình \(f_\theta\) được tối ưu từ các cặp đầu vào–nhãn:

\[
\mathcal{L}_{sup}(\theta)=\frac{1}{N}\sum_{i=1}^{N}
\ell\big(f_\theta(x_i),y_i\big),
\]

với HAR đa lớp, \(\ell\) thường là cross-entropy. Cách học này cần nhãn cho mỗi cửa sổ cảm biến, vốn tốn công thu thập và gán nhãn.

Self-supervised learning (SSL) tạo mục tiêu học từ chính dữ liệu chưa gán nhãn: biến đổi mẫu thành các view, dự đoán phần tương lai, khôi phục đoạn bị che hoặc gán mẫu vào prototype. Nhãn hoạt động không cần thiết cho loss pretraining. Trong repository, TS-TCC, SwAV và hai hybrid dùng cặp augmentation; PCL còn dùng cluster assignment; CrossHAR-style pretraining có masked reconstruction. PCL có thể đọc nhãn để ghi NMI theo dõi cụm, nhưng nhãn đó không đi vào loss. Ngược lại, runner CrossHAR lọc mẫu theo nhãn để chỉ giữ các nhãn \(0,\ldots,4\) trước pretraining; nhãn hoạt động do đó được dùng để chọn tập mẫu dù không được đưa vào objective.

### 2.2. Representation learning và contrastive learning

Representation learning ánh xạ chuỗi đầu vào \(x\) sang embedding \(z=f_\theta(x)\), với kỳ vọng các thông tin liên quan đến hoạt động được giữ lại, còn nhiễu không cần thiết được giảm. Các phương pháp contrastive tạo hai view tương quan \(v_i^{(1)},v_i^{(2)}\) của cùng một mẫu. Hai embedding là positive pair; những mẫu khác thường tạo negative pairs.

Một dạng InfoNCE tổng quát cho positive \(z_i^+\) và tập negative \(\mathcal{N}_i\) là:

\[
\mathcal{L}_{NCE}(i)=
-\log\frac{\exp(s(z_i,z_i^+)/\tau)}
{\exp(s(z_i,z_i^+)/\tau)+\sum_{z_j\in\mathcal{N}_i}\exp(s(z_i,z_j)/\tau)},
\]

trong đó \(s\) thường là cosine similarity và \(\tau\) là temperature. NT-Xent là cách triển khai cross-entropy trên similarity của hai view trong batch, với đối xứng hai chiều. Kết quả học phụ thuộc mạnh vào augmentation: hai view phải khác đủ để tạo nhiệm vụ có ích nhưng vẫn giữ thông tin của hoạt động [1,6].

### 2.3. Transfer learning, domain adaptation và few-shot

Transfer learning dùng tham số/biểu diễn đã học từ một nhiệm vụ hoặc miền source để giải quyết nhiệm vụ target. Domain adaptation là trường hợp chuyển từ miền source sang target khi phân phối dữ liệu khác nhau. Trong domain adaptation không giám sát theo nghĩa phổ biến, target có thể không có nhãn; ví dụ domain-adversarial training tối ưu đồng thời phân loại source và làm embedding khó phân biệt domain [7].

Few-shot learning trong báo cáo này có nghĩa vận hành cụ thể: chọn đúng \(k\) mẫu gán nhãn **mỗi lớp** từ target train, sau đó huấn luyện classifier/encoder trên phần subset đó. Nó không phải meta-learning; `sample_k_shot()` không học initialization qua nhiều task mà chỉ lấy subset phân tầng theo lớp.

### 2.4. Linear probing và fine-tuning

- **Linear probing (LP):** đóng băng tham số encoder, huấn luyện classifier head mới trên target labels. LP thường kiểm tra mức độ phân tách tuyến tính của biểu diễn pretrain.
- **Partial fine-tuning:** mở một số block con cuối encoder, cùng classifier head.
- **Full fine-tuning (FT):** mở toàn bộ encoder và classifier head cho target labels.

Trong code, `freeze_mode="full"` tương ứng LP; `"partial"` mở \(N\) child modules cuối; `"none"` mở toàn bộ encoder. Cần lưu ý implementation gọi `model.train()` trong mỗi epoch downstream. Dù tham số encoder bị `requires_grad=False` trong LP, các BatchNorm vẫn ở chế độ train và có thể cập nhật running statistics từ các batch target. Vì thế LP là **đóng băng trọng số** nhưng chưa chắc là kiểm tra feature hoàn toàn bất biến; khi phân tích kết quả cần nêu rõ cập nhật BatchNorm này.

### 2.5. Quan hệ giữa các khái niệm trong dự án

```mermaid
flowchart LR
    A[Source: cửa sổ IMU chưa dùng nhãn loss] --> B[SSL pretraining]
    B --> C[Encoder checkpoint]
    C --> D[Target: lấy k nhãn mỗi lớp]
    D --> E[LP: encoder đóng băng trọng số]
    D --> F[Partial hoặc full fine-tuning]
    E --> G[Target test]
    F --> G
```

SSL tạo encoder từ source domain; cross-domain transfer dùng một ít target labels để gắn representation với taxonomy hoạt động chung. LP và FT trả lời hai câu hỏi khác nhau: encoder đã chứa thông tin phân loại dùng được chưa, và có thể cải thiện thêm khi cho phép encoder thích nghi với target hay không.

## 3. Các phương pháp Self-Supervised Learning

### 3.1. TS-TCC

#### Ý tưởng và temporal contrasting

TS-TCC (Time-Series Representation Learning via Temporal and Contextual Contrasting) tạo hai view weak/strong của một time series. Temporal Contrasting (TC) dùng phần quá khứ của một view để dự đoán các bước tương lai của view kia. Với feature sequence \(z^{(a)}_{1:T'}\), chọn mốc \(t\), trích context \(c_t=g(z^{(a)}_{1:t})\), rồi dùng các projection \(W_k\) dự đoán feature \(z^{(b)}_{t+k}\), \(k=1,\ldots,K\).

Ở mỗi \(k\), ma trận logits giữa target của mẫu \(i\) và dự đoán từ context mẫu \(j\) có phần tử

\[
s_{ij}^{(k)}=\left(z^{(b)}_{i,t+k}\right)^\top W_k(c_{t,j}).
\]

Phần tử đường chéo là positive; các phần tử ngoài đường chéo là negative trong batch. Loss một chiều trong implementation là:

\[
\mathcal{L}_{TC}^{a\rightarrow b}
=-\frac{1}{BK}\sum_{k=1}^{K}\sum_{i=1}^{B}
\log\frac{\exp(s_{ii}^{(k)})}{\sum_{j=1}^{B}\exp(s_{ij}^{(k)})}.
\]

Model chạy hai chiều weak-to-strong và strong-to-weak rồi cộng hai loss. Không có temperature riêng trong phép tính TC ở code hiện tại. Module context dùng `Seq_Transformer` có CLS token; `W_k` là các linear head dự đoán feature chiều 128. Context sau projection có chiều 32 để đưa sang contextual contrast.

#### Contextual contrasting và objective

Contextual Contrasting (CC) áp NT-Xent lên hai context embedding của cùng cửa sổ. Với \(u_i^{(w)}\) và \(u_i^{(s)}\) là hai view của mẫu \(i\), positive là cặp cùng mẫu; các context của mẫu khác trong batch làm negatives. Loss tổng mặc định:

\[
\mathcal{L}_{TS-TCC}=\lambda_1\mathcal{L}_{TC}
+\lambda_2\mathcal{L}_{CC},\qquad \lambda_1=1,\;\lambda_2=0.7.
\]

`NTXentLoss` chuẩn hóa L2 embedding, xếp hai batch thành \(2B\), loại self-similarity và dùng view còn lại làm target lớp dương.

#### Augmentation và cấu hình implementation

`TS_TCC_Augmentation` hiện tạo:

- weak view bằng scaling theo hệ số nhiễu Gaussian \(N(2.0,1.1^2)\);
- strong view bằng hoán vị tối đa 5 đoạn liên tục theo thời gian, sau đó jitter Gaussian độ lệch chuẩn 0.8.

Đây là thông số trong code chứ không phải khẳng định rằng mọi TS-TCC implementation đều dùng cùng augmentation. Ngoài chế độ mặc định, CLI cho phép `--aug fft`; implementation thêm weak jitter và view còn lại gồm permutation cùng scale/warp phổ FFT. Trainer cũng có lựa chọn module temporal `transformer`, `lstm` hoặc `contrastive_transformer`; hai lựa chọn sau là biến thể của dự án, không phải cấu hình TS-TCC cơ bản.

Trong cấu hình đang có, `TIMESTEPS=3`, `TC_HIDDEN_DIM=64`, độ sâu 4, 4 attention heads, batch size 64 và 60 epoch mặc định. Encoder `TSTCCEncoder` biến `(B,6,128)` thành `(B,128,18)`. Một mốc \(t\) được lấy cho batch và dùng chung hai chiều. Với \(T'=18,K=3\), code chọn \(t\in\{0,\ldots,14\}\), để ba bước tương lai còn nằm trong chuỗi. Đây là thông số thực tế ở `config/methods/tstcc_config.py`; tài liệu cũ ghi \(K=6\) không khớp.

#### Đối chiếu paper và code

| Thành phần | TS-TCC gốc [1] | Implementation repository |
|---|---|---|
| Hai view | Weak/strong augmentation | Dùng `TS_TCC_Augmentation`; có thêm tùy chọn FFT trong CLI. |
| Temporal objective | Dự đoán tương lai chéo view bằng context | Hai chiều, dự đoán \(K=3\) vị trí, InfoNCE trên ma trận \(B\times B\). |
| Contextual objective | Contrast context của hai view | NT-Xent trên context projection chiều 32; trọng số mặc định 0.7. |
| Encoder | CNN 1D TS-TCC | Backbone có thể thay qua builder; `tstcc` là encoder 3 block tương ứng TS-TCC. |
| Optimizer/training | Chi tiết paper gốc theo dataset | AdamW, LR 3e-4 mặc định, gradient clipping norm 2; code trainer không có scheduler. |
| Checkpoint | Paper quy định theo thí nghiệm | Lưu encoder có tổng train loss thấp nhất; không có pretraining validation độc lập trong trainer này. |

#### Biến thể Conv-LSTM + FFT + Contrastive Transformer

Cấu hình được so sánh dưới tên `tstcc/tstcc_lstm_lct_tcct_fft` vẫn dùng method ID `tstcc`; các lựa chọn code tương ứng là `backbone=tstcc_lstm`, `tc_type=contrastive_transformer` và `aug=fft`. Encoder gồm ba stage Conv-LSTM, giữ đầu ra `(B,128,18)`. View FFT áp dụng permutation thời gian rồi scale/warp phổ; TCCT dùng Transformer Encoder–Decoder cho temporal objective, còn contextual objective tiếp tục dùng NT-Xent. Tag `lct_tcct_fft` là định danh run; source không có module/option `lct` riêng.

Khi diễn giải độ trung thành với paper cần chú ý: implementation đưa latent tương lai của view B vào Decoder nhưng so prediction với latent tương lai của view A; temporal logits là raw dot product theo batch, không có temperature/normalization ở bước đó. Vì vậy đây là tổ hợp cấu hình của repository, không nên gọi là tái hiện chính xác paper nếu chưa đối chiếu thuật toán gốc. Chi tiết kiến trúc và các lệnh benchmark được ghi trong [tài liệu cấu hình](ssl_implementation_docs/TSTCC_LSTM_LCT_TCCT_FFT.md).

### 3.2. PCL (Prototypical Contrastive Learning)

#### Ý tưởng prototype và clustering

PCL của Li et al. học biểu diễn bằng cách kết hợp contrast ở mức instance với contrast ở mức prototype [2]. Instance contrast giữ hai view của cùng một mẫu gần nhau và phân biệt chúng với các key khác. Prototype contrast coi centroid của cluster là các đại diện ngữ nghĩa/pseudo-class.

Ở pha **E-step**, PCL trích embedding cho toàn bộ mẫu gốc bằng momentum encoder rồi chạy k-means. Với mỗi mức \(m\), kết quả gồm centroid \(c_j^m\), assignment \(s_i^m\), kích thước cluster \(Z_j^m\) và density \(\phi_j^m\). Ở **M-step**, query embedding được học từ view đã augmentation, còn key embedding được tạo bởi encoder momentum. Mỗi batch dùng sample index để truy assignment được tính trên toàn bộ dataset.

#### Objective

Instance term trong code:

\[
\mathcal{L}_{inst}
=-\frac{1}{B}\sum_i
\log\frac{\exp(q_i^\top k_i/\tau)}
{\exp(q_i^\top k_i/\tau)+\sum_{r\in Q}\exp(q_i^\top r/\tau)},
\]

với \(Q\) là FIFO queue embeddings từ các batch trước.

Ở mức prototype \(m\), code tính cross-entropy giữa query và **toàn bộ** prototype:

\[
\mathcal{L}_{proto}^{m}
=-\frac{1}{B}\sum_i
\log\frac{\exp(q_i^\top c_{s_i^m}^{m}/\phi_{s_i^m}^{m})}
{\sum_j\exp(q_i^\top c_j^{m}/\phi_j^{m})}.
\]

Loss ProtoNCE trong implementation là:

\[
\mathcal{L}_{PCL}=\mathcal{L}_{inst}
+\frac{1}{M}\sum_{m=1}^{M}\mathcal{L}_{proto}^{m}.
\]

K-means dùng Lloyd iterations bằng PyTorch; code không dùng FAISS. Density dựa trên khoảng cách L2 trung bình tới centroid chia \(\log(Z+\alpha)\), sau đó có thể cắt percentile và chuẩn hóa trung bình về \(\tau\). Các centroid cuối được L2-normalize.

#### Khác biệt so với paper

PCL gốc thiết kế cho ảnh/ImageNet và cấu hình/optimizer của paper không phải mặc định cho HAR nhỏ. Repository dùng augmentation TS-TCC, momentum encoder với EMA \(m=0.999\), queue mặc định 4096, projection chiều 64, AdamW và warm-up 6 epoch chỉ với instance InfoNCE. Kích thước cluster tham chiếu `(200,100,50)` được dùng để suy ra \(K_m\approx\operatorname{round}(N/\text{size}_m)\), không phải các \(K\) cố định của bài báo. Khi không có override, prototype term tính trên toàn bộ centroid ở từng mức, không lấy mẫu prototype âm như mô tả trong các biến thể gốc.

Nhãn hoạt động không tham gia clustering, ProtoNCE hoặc cập nhật trọng số. Nếu labels có trong `.pt`, trainer có thể định kỳ tính NMI để theo dõi cluster; đây là metric giám sát, không phải loss.

### 3.3. SwAV

#### Assignment swapping và online clustering

SwAV (Swapping Assignments between Views) học các prototype trực tiếp trong lúc cập nhật encoder. Với embedding đã chuẩn hóa \(z\) và prototype \(c_k\), similarity là \(a_k=z^\top c_k\). Sinkhorn–Knopp tạo assignment mục tiêu \(q\), với tổng khối lượng gần cân bằng giữa các prototypes. Mạng dự đoán phân phối \(p=\operatorname{softmax}(a/\tau)\). Với hai view \(w,s\), loss swapped prediction là:

\[
\mathcal{L}_{SwAV}
=-\frac{1}{2B}\sum_{i=1}^{B}
\left[
q_i^{(s)}\cdot\log p_i^{(w)}
+q_i^{(w)}\cdot\log p_i^{(s)}
\right].
\]

Assignment được tính dưới `no_grad`; gradient đi qua prediction, prototype và encoder. Việc cân bằng assignment là regularizer chống collapse, nhưng không đồng nghĩa với việc từng cluster tương ứng một activity class.

#### Implementation standalone

`SwAVModel` lấy backbone feature, global-average-pooling nếu đầu ra là `(B,F,T')`, projection chiều 64, L2-normalization và so khớp với 45 prototype. `SwAVLoss` dùng \(\epsilon=0.05\), prediction temperature \(\tau=0.1\), ba vòng Sinkhorn. Trainer dùng hai view (weak/strong), một process, không queue và không multi-crop. Prototype bị đóng băng epoch đầu; LR theo epoch có warm-up/cosine schedule. Checkpoint được chọn theo train loss sau 5 epoch warm-up, không theo validation.

Đây là điều chỉnh phù hợp với cấu trúc dữ liệu HAR của repository, không phải bản tái hiện y nguyên cấu hình Facebook SwAV: paper gốc dùng multi-crop và quy trình distributed huấn luyện ảnh, còn code này dùng hai view, AdamW và batch size 64 [3].

### 3.4. CrossHAR: paper gốc và implementation trong repository

#### Paper gốc

Cross-Domain HAR của Thukral, Haresamudram và Ploetz đề xuất teacher–student self-training nhằm sử dụng nguồn dữ liệu HAR công khai, giảm khoảng cách source–target và hỗ trợ nhận diện với ít nhãn target [4]. Đây là thiết kế cross-domain/transfer ở mức framework, không phải tên gọi chung cho mọi encoder có masking.

#### Model thực tế của dự án

Code pretraining `CrossHARPretrainModel` ghép:

1. **Segment masking:** `SegmentMaskGenerator` chọn đoạn thời gian liên tục; mask ratio mặc định 0.15 và cùng một thời điểm bị che trên cả sáu kênh.
2. **Masked Sensor Modeling (MSM):** tại vị trí mask, 80% giá trị đầu vào được thay bằng 0; 20% được giữ nguyên. Encoder tạo feature map; Transformer decoder tái tạo sáu kênh và nội suy chiều thời gian về 128 nếu cần.
3. **Masked reconstruction loss:** chỉ các vị trí mask đóng góp:

\[
\mathcal{L}_{MSM}
=\frac{\sum_{b,c,t}m_{b,t}(x_{b,c,t}-\hat{x}_{b,c,t})^2}
{\sum_{b,t}m_{b,t}+\epsilon}.
\]

Theo đúng biểu thức code, mask được broadcast theo channel ở tử số nhưng mẫu số chỉ cộng các vị trí thời gian mask, không nhân với số kênh.

4. **Contrastive Regularization (CR):** hai view cùng mẫu qua encoder, `TransformerContextModule`, projection head và InfoNCE/NT-Xent dạng SimCLR, với temperature 0.2 mặc định.
5. **Sequential schedule:** Stage A tối ưu \(6\mathcal{L}_{MSM}\) trong 15 epoch; Stage B tối ưu \(6\mathcal{L}_{MSM}+1\mathcal{L}_{CR}\) trong các epoch còn lại. Nếu tổng epoch không vượt warm-up thì Stage B không chạy.

`Physical3DAugmentation` mở rộng mỗi mẫu thành sáu mẫu bằng sáu hoán vị của ba trục, áp dụng cùng hoán vị cho accelerometer và gyroscope. Đây là phép **hoán vị trục**, không phải toàn bộ phép quay 3D tổng quát. `CrossHARPretrainDataset` áp dụng instance normalization theo từng kênh trên mỗi cửa sổ; hai view contrastive lần lượt dùng scale ngẫu nhiên và segment permutation cộng jitter.

#### Ranh giới implementation và các caveat

| Thành phần | Paper CrossHAR [4] | Repository |
|---|---|---|
| Cross-domain mechanism | Teacher–student/self-training được nêu trong paper | Không thấy teacher, pseudo-label target hoặc self-training trong model/trainer chính. |
| Tín hiệu self-supervised | Paper có framework cụ thể để bridging domain/activity gaps | Dùng masked reconstruction và contrastive regularization trên mỗi source dataset. |
| Backbone transfer | Framework paper | Chỉ `model.encoder.state_dict()` được chuyển sang generic `HARClassifier`; classifier CrossHAR đặc thù không được transfer runner gọi. |
| PSM | Thành phần paper cần được xác minh theo bản gốc | Có `crosshar_psm.py`, nhưng không được import/instantiated trong runner pretraining hay transfer đang hoạt động. |
| Validation pretraining | Tùy protocol paper | Runner đặt validation bằng chính `X_all` dùng train (sau đó train mới được mở rộng 6x); đây không phải validation độc lập. |
| Nhãn pretraining | Framework paper | `run_pretrain_crosshar.py` lọc `labels < 5`; nhãn được dùng để chọn lớp trước khi objective SSL. |

Do đó, kết quả có `method=crosshar` trong output tree không tự nó chứng minh đã thực hiện paper CrossHAR đầy đủ. Cần mô tả và diễn giải nó như nhánh MSM+contrastive của code, đồng thời tránh quy kết kết quả cho teacher–student. Ngoài ra, pretraining CrossHAR dùng instance-normalized windows, trong khi `load_data()` downstream không chuẩn hóa như vậy; đây là khác biệt input pipeline cần được tính đến.

Một điểm cần kiểm tra khi diễn giải CR: trong `forward_contrastive()`, code lấy positive ở offset \(B\), đồng thời tạo negatives bằng cách chỉ loại đường chéo self-similarity. Vì vậy view đối ứng của cùng mẫu vẫn có mặt trong tập negatives và positive logit riêng; positive similarity bị xuất hiện thêm một lần trong denominator. Đây là khác biệt cần nêu/kiểm chứng trước khi mô tả objective là NT-Xent chuẩn không sai khác.

### 3.5. Bảng đối chiếu các phương pháp đang chạy

| Nhánh | Tín hiệu mục tiêu | Thành phần/đặc tính riêng trong code | Những gì không nên khẳng định |
|---|---|---|---|
| `tstcc` | Temporal cross-view prediction + NT-Xent context | Hai hướng TC; \(K=3\); encoder-only checkpoint theo train loss | Không mặc định \(K=6\), không mặc định mọi backbone dùng được như nhau. |
| `pcl` | Instance InfoNCE + multi-level ProtoNCE | EMA encoder, FIFO queue, E/M-step k-means; cluster từ mẫu gốc | Không phải PCL domain-adaptation 2026; không phải FAISS/distributed recipe. |
| `swav` | Swapped prediction giữa assignment prototype | Prototype học bằng gradient, Sinkhorn theo batch | Không có multi-crop/queue/momentum network trong implementation này. |
| `crosshar` | Masked reconstruction + contrastive view consistency | Stage A MSM, Stage B MSM+CR; 6x axis permutation | Không phải teacher–student self-training gốc; PSM không nằm trên đường chạy chính. |
| `tstcc_pcl` | TC + NT-Xent + ProtoNCE trên context | Clustering context toàn source mỗi epoch; không có EMA/queue PCL standalone | Không thay CC bằng PCL; mặc định giữ cả CC và thêm prototype loss. |
| `tstcc_swav` | TC + swapped prototype prediction trên context | Prototype học bằng gradient; CC mặc định tắt | Không dùng nguyên SwAV độc lập hoặc multi-crop. |
| `tstcc` + `tstcc_lstm_lct_tcct_fft` | TCCT temporal objective + NT-Xent context | Conv-LSTM backbone, FFT views, Contrastive Transformer; được gắn tag trong checkpoint/result | Đây là cấu hình của `tstcc`, không phải method ID riêng; `lct` chưa ánh xạ thành module trong source. |

## 4. Các phương pháp Hybrid

### 4.1. TS-TCC + PCL

#### Động lực và luồng dữ liệu

TC tạo context phục vụ dự đoán động học theo thời gian; prototype objective bổ sung cấu trúc cụm ở mức dataset. Hybrid giữ TC và mặc định giữ cả instance NT-Xent, đồng thời thêm loss prototype trên context. Vì vậy đây là **kết hợp cộng thêm một objective**, không phải phép thay CC bằng PCL.

Luồng của mỗi batch:

```text
(x_weak, x_strong)
       │
       ├─ shared encoder ─ z_w,z_s ─ TC hai chiều ─ loss_TC
       │                                  └─ c_w,c_s ─ NT-Xent (lambda_cc)
       │
       └─ sample index ─ tra assignment E-step ─ ProtoNCE(c_w,c_s, centroids, density)
                                                  │
loss = lambda_tc*TC + lambda_cc*NT-Xent + lambda_proto*ProtoNCE
```

E-step trích context embedding từ toàn bộ mẫu gốc của source bằng chính encoder/model hiện tại ở eval mode, dùng mốc cắt quá khứ cố định dài nhất (`T_out - K - 1`), sau đó chạy multi-level k-means. M-step dùng assignment đã tra bằng sample index. Hai context view đều dự đoán cluster assignment của mẫu gốc; loss prototype là trung bình giữa hai view.

#### Khác PCL standalone và cấu hình

PCL standalone dùng projection embedding chiều 64, momentum encoder và FIFO queue. `tstcc_pcl` dùng context projection chiều 32, không có momentum encoder/queue; instance-level term là NT-Xent giữa hai context. Clustering và density reuse code PCL. Với cấu hình mặc định, \(\lambda_{TC}=1,\lambda_{CC}=0.7,\lambda_{proto}=1\); sáu epoch đầu chỉ chạy TS-TCC (không E-step/prototype), sau đó mới bật ProtoNCE. Trainer lưu encoder epoch cuối do assignments thay đổi theo epoch; không chọn best theo loss.

| Thành phần | Phương pháp thành phần | Implementation `tstcc_pcl` |
|---|---|---|
| Temporal loss | TS-TCC TC | Giữ nguyên hai hướng, với `TIMESTEPS=3` trong config chung. |
| Instance contrast | PCL dùng InfoNCE với momentum keys/queue | Dùng NT-Xent của TS-TCC trên \(c_w,c_s\), trọng số mặc định 0.7. |
| Prototype | PCL k-means + ProtoNCE/density | Áp dụng trên context embedding chiều 32; E-step trên raw source windows; multi-level \(K\) suy từ cluster sizes. |
| Prototype updates | Centroid tính lại theo E-step | Không học centroid bằng gradient; centroid/density cố định trong một M-step/epoch. |
| Loss tổng | PCL standalone objective | \(\lambda_{TC}L_{TC}+\lambda_{CC}L_{NTXent}+\lambda_{proto}L_{proto}\). |

### 4.2. TS-TCC + SwAV

#### Cơ chế tương tác

Hybrid giữ encoder và TC để tạo hai context vector từ hai view, rồi L2-normalize context, tính similarity với ma trận prototype \(45\times32\), chạy Sinkhorn trên cosine thô để có assignment mục tiêu và dùng prediction `softmax(cosine/tau)` cho swapped cross-entropy. Loss mặc định là:

\[
\mathcal{L}=\mathcal{L}_{TC}+\mathcal{L}_{SwAV},
\]

vì `lambda_tc=1`, `lambda_swav=1`, `lambda_cc=0`. Đây là điểm thay đổi lớn nhất so với TS-TCC: contextual NT-Xent mặc định được thay bằng swapped prototype assignment. CLI có thể bật `lambda_cc>0` cho ablation nhưng đó không phải mặc định.

Khác SwAV standalone, prototype ở hybrid nằm trên **context space** chiều 32, không phải projection từ pooled encoder feature chiều 64. Chúng được orthogonal initialization, L2-normalize trong forward và cập nhật bằng gradient cùng model. Không có k-means epoch-level, momentum teacher, queue hay multi-crop. Sinkhorn dùng \(\epsilon=0.05\), prediction temperature \(\tau=0.1\), ba iteration.

#### Bảng đối chiếu

| Thành phần | TS-TCC | SwAV | `tstcc_swav` |
|---|---|---|---|
| Temporal context | Có | Không | Giữ nguyên TC hai chiều để tạo context và dự đoán tương lai. |
| Prototype assignment | Không | Prototype trên embedding view | Prototype trên projection context của TC, assignment theo batch bằng Sinkhorn. |
| Invariance giữa views | NT-Xent context | Swapped assignment prediction | Mặc định dùng SwAV loss; NT-Xent tắt (`lambda_cc=0`). |
| Prototype update | Không có | Học online bằng gradient | Học online bằng gradient; không có E-step k-means. |
| Checkpoint | Min train loss | Sau warm-up, min train loss | Lưu best train loss sau 5 epoch và thêm checkpoint epoch cuối. |

“Warm-up” 5 epoch trong trainer hybrid chỉ ngăn chọn/lưu best checkpoint trong giai đoạn đầu; objective TC+SwAV vẫn được tính. Điều này khác PCL hybrid (prototype loss thực sự tắt trong sáu epoch đầu).

## 5. Backbone và Feature Encoder

Tất cả backbone dùng đầu vào 6 kênh; đa số trả feature map `(B,128,T')`. Classifier downstream lấy trung bình theo trục thời gian trong `ClassifierHead` trước linear layer. PCL/SwAV standalone cũng dùng adaptive average pooling trước projection. Ngược lại, TS-TCC cần giữ temporal dimension cho TC, do đó yêu cầu encoder trả feature map 3D đủ dài.

| Backbone | Cấu trúc và shape thực tế với `(B,6,128)` | Vai trò/đánh đổi trong HAR |
|---|---|---|
| **Standard CNN1D** | Bốn Conv1D blocks, channels `6→32→64→96→128`, kernel `7,5,5,3`, mỗi block BN–ReLU–MaxPool(2). Shape thời gian `128→64→32→16→8`; output `(B,128,8)`. | Học local patterns hiệu quả, pooling giảm chi phí. Receptive field tăng theo tầng nhưng thông tin thời gian dài được nén; phù hợp baseline và mọi head có pooling. |
| **CNN-LSTM** | Giữ bốn block CNN Standard, sau đó một LSTM một chiều trên 8 timestep feature. Output `(B,128,8)`. | Tăng khả năng mô hình hóa phụ thuộc tuần tự; tốn tính toán tuần tự hơn CNN. Một chiều giúp tránh đưa thông tin tương lai vào feature tại \(t\) khi dùng TC. |
| **CNN-LSTM Interleaved** | Sau mỗi CNN block có LSTM một chiều: lengths `64,32,16,8`, channels `32,64,96,128`. Output `(B,128,8)`. | Tương tác recurrence ở nhiều độ phân giải; linh hoạt nhưng có nhiều LSTM và chi phí/độ phức tạp cao hơn CNN thuần. |
| **CNN-Transformer** | Hai Conv1D (`6→64→128`, kernel 7 và 5, stride 1), positional encoding rồi TransformerEncoder 2 layers, 4 heads, FFN 256. Hai MaxPool trong file đang comment; output code thực tế `(B,128,128)`, không phải length 32 như một số comment. | CNN trích đặc trưng cục bộ, self-attention kết hợp dài hạn. Self-attention tốn bộ nhớ/thời gian theo xấp xỉ \(O(T'^2)\); với code hiện tại \(T'=128\). |
| **ViT-1D** | Conv1D patch embedding kernel/stride 16, tạo 8 tokens; Transformer 2 layers, 4 heads, d_model 128. Output `(B,128,8)`. | Attention trên patch, dùng ít token hơn CNN-Transformer. Patch không chồng lấp có thể làm mất chi tiết ngắn nằm ở biên patch. |
| **TSTCCEncoder** | Ba Conv1D blocks channels `6→32→64→128`, kernel 8, BN–ReLU–MaxPool, dropout ở block đầu. Do padding/max-pooling, length `128→65→34→18`; output `(B,128,18)`. | Backbone temporal giữ chuỗi đủ dài cho future prediction. Dùng riêng cho TC khi cần tái tạo encoder TS-TCC gốc; độ dài 18 là khác Standard. |
| **TSTCCLSTMEncoder** | Ba Conv blocks của TSTCCEncoder, sau mỗi block một LSTM một chiều; giữ lengths `65,34,18`, output `(B,128,18)`. | Thêm recurrence theo tầng mà vẫn giữ contract 3D của TC. Chi phí tăng; `partial:N` chia theo ba stage (conv+LSTM). |

Encoder builder còn cho phép chọn backbone per method, nhưng **không có nghĩa mọi method/CLI chấp nhận cùng mọi backbone**. `run_pretrain_crosshar.py` giới hạn `standard` và `cnn_transformer`; `run_pretrain_tstcc_swav.py` chỉ nhận subset builder; PCL và TS-TCC standalone nhận nhiều lựa chọn hơn. `cnn_transformer` có 128 token thực tế vì pooling bị comment, điều này đặc biệt ảnh hưởng chi phí và cần được ghi nhận khi so sánh latency.

## 6. Cross-Domain HAR framework

### 6.1. Pipeline theo code

1. **Tiền xử lý:** đọc hoặc tạo tensor cửa sổ, đồng bộ label mapping về lớp chung, lưu `.pt`.
2. **Chia cửa sổ:** 128 timestep, stride 64 đối với MotionSense và HHAR; UCI-HAR đã cung cấp sẵn các window 128 timestep.
3. **Chuẩn hóa/đồng nhất:** chuyển input downstream về `(N,6,128)`; tuy nhiên, không có một standardization chung cho mọi dataset. Riêng CrossHAR pretraining dùng instance normalization theo cửa sổ, còn downstream `load_data()` chỉ đổi layout/kiểu dữ liệu.
4. **Source SSL pretraining:** runner hiện tại của TS-TCC/SwAV/CrossHAR-style đọc `train.pt`; PCL và hai hybrid đọc `DATASETS[source]["all"]`. Checkpoint lịch sử có cả nhóm train-source và all-source, cần xác nhận config của run. Nhãn không đi vào activity objective của TS-TCC/SwAV; PCL có thể dùng nhãn theo dõi NMI; CrossHAR lọc năm lớp bằng label trước SSL.
5. **Transfer encoder:** checkpoint thường chỉ chứa `encoder.state_dict()`. Target classifier head được khởi tạo mới.
6. **K-shot sampling:** `sample_k_shot()` lấy đúng \(k\) mẫu mỗi lớp trên target train, với NumPy generator khởi tạo theo seed.
7. **Downstream training:** classifier dùng CrossEntropy; LP đóng băng encoder weights, partial mở block cuối, FT mở toàn encoder.
8. **Target test:** đánh giá trên toàn bộ `test.pt` target; trong few-shot runner không có validation loader, không early stopping theo validation. Trainer chạy số epoch cố định (mặc định 40), scheduler theo train loss khi không có validation và giữ epoch cuối.

### 6.2. Ý nghĩa protocol và các giới hạn khi diễn giải

| Protocol | Định nghĩa | Trạng thái trong repository |
|---|---|---|
| Same-domain evaluation | Pretrain và downstream cùng dataset/domain | Có thể tạo cặp source/target trùng tên trong runner nếu checkpoint và files tồn tại, nhưng không phải protocol cross-domain riêng được `run_few_shot.py` tự kiểm tra. |
| Supervised in-domain full-label | Học từ đầu, không SSL, toàn bộ train của từng miền | Đã chạy 4 miền × 5 seed bằng `experiments/supervised_in_domain/run.py`, chọn checkpoint bằng val rồi test. |
| Cross-domain evaluation | Encoder source được dùng để học classifier trên domain target khác | Là protocol chính trong `run_few_shot.py`, dùng cặp có hướng `source:target`. |
| Few-shot adaptation | Dùng \(k\) nhãn mỗi lớp từ target train | Được triển khai; `k=10` tương ứng 10/lớp, không phải 10 tổng. Với 5 lớp chung là 50 mẫu train. |
| Full-data target adaptation | Dùng toàn bộ nhãn target train | Không phải nhánh trong `run_few_shot.py`; cần protocol/baseline riêng nếu muốn so sánh. |

**Lưu ý split/transductive source.** File `dataset_all.pt` gộp split source train, validation và test. Chỉ những run thực sự nạp `all` mới có phạm vi tiếp xúc này; không áp dụng mô tả đó cho run train-source. Trong cross-domain transfer, target-test không được dùng trong K-shot sampling, nhưng các hướng HP↔HW có thể chung người hoặc phiên dù khác thiết bị. Cần xác nhận input checkpoint và sự độc lập người/phiên trước khi gọi một hướng là kiểm định inductive nghiêm ngặt.

**Checkpoint và tiêu chí chọn không đồng nhất:** TS-TCC chọn min train loss; standalone PCL lưu encoder epoch cuối; standalone SwAV chọn train loss sau warm-up; CrossHAR chọn theo loss trên `X_all` được dùng làm train; TS-TCC+PCL lưu epoch cuối; TS-TCC+SwAV chọn train loss sau warm-up và đồng thời lưu last checkpoint. So sánh phương pháp cần ghi rõ quy tắc checkpoint thay vì giả định cùng validation criterion.

## 7. Dataset và tiền xử lý

### 7.1. Đặc điểm dữ liệu

| Dataset/domain | Đặc điểm nguồn | Tín hiệu được dùng trong code | Nhãn dùng trong project |
|---|---|---|---|
| **UCI-HAR** | 30 tình nguyện viên, Samsung Galaxy S II ở eo, 50 Hz; sáu activity. Dataset công bố sẵn fixed windows 128 timestep (2.56 s, overlap 50%) [8]. | Sáu kênh từ `total_acc_{x,y,z}` và `body_gyro_{x,y,z}`; bỏ các feature-engineered 561 chiều và không đọc raw continuous để tự windowing. | Original train được tách val theo subjects 27–30; test giữ official test. Mapping nhãn 1–6 thành 0–5. |
| **MotionSense** | 24 subjects, iPhone 6s ở túi trước/quanh hông, sample rate 50 Hz, 6 activities [9]. | `userAcceleration + gravity` tạo total acceleration 3 trục, ghép với `rotationRate` 3 trục. | Window 128, stride 64; split subject 1–14 train, 15–18 val, 19–24 test. Label Jogging=5 được giữ trong source SSL thông thường nhưng loại khỏi downstream 5 lớp chung. |
| **HHAR Phone** | HHAR gốc nghiên cứu khác biệt thiết bị di động và người dùng; raw data có timestamps không đều, user/device/activity khác nhau [10]. | Accelerometer 3 trục + gyroscope 3 trục; preprocessing riêng file phone. | Giữ `walk`, `stairsup`, `stairsdown`, `sit`, `stand`; bỏ `bike`/`null`. |
| **HHAR Watch** | Nhánh device riêng của HHAR; là domain có placement/wearable khác phone, không nên gộp vào cùng nhóm physical domain khi tổng hợp. | Sáu kênh acc+gyro; preprocessing riêng file watch. | Năm lớp chung như HHAR Phone. |

### 7.2. Windowing, resampling và chuẩn hóa trong code

- **UCI-HAR:** script xếp sáu file signal gốc đã window thành `(N,6,128)`; không thực hiện thêm filtering, resampling hay sliding window. Giá trị signal theo nguồn UCI đã được xử lý/chuẩn hóa trước khi script dự án đọc.
- **MotionSense:** mỗi CSV activity/subject được ghép `userAcceleration + gravity` và `rotationRate`; code tạo window với cấu hình 128/64. Script không thực hiện resampling hoặc filtering; sample rate 50 Hz xuất phát từ dataset.
- **HHAR:** acc và gyro được cắt theo khoảng thời gian giao nhau, tách segment khi gap >1 s, lọc Butterworth low-pass cutoff 10 Hz (order 4) khi điều kiện sampling rate cho phép, sau đó nội suy tuyến tính về 50 Hz. Window dùng 128/64 và đoạn tín hiệu ngắn hơn 256 sample bị bỏ.
- **Chuẩn hóa cross-domain:** `utils.data_io.load_data()` không fit scaler chung, chỉ chuyển dtype/layout và lọc nhãn 0–4. Vì vậy không nên viết rằng cả ba dataset đã được z-score theo cùng một thống kê. CrossHAR có instance normalization riêng trên từng window; các method khác không có bước chuẩn hóa dataset-wide trong pipeline nêu trên.

Một chi tiết cần rà soát thêm trong HHAR: `resample_recording()` tách segment theo gap rồi nối các segment lại bằng `vstack`; bước sliding window sau đó chạy trên chuỗi đã nối. Như vậy có thể tạo cửa sổ đi qua ranh giới hai segment. Ngoài ra, acc và gyro được resample riêng và mỗi segment được đưa mốc thời gian về 0 trước khi nội suy, nên độ đồng bộ tuyệt đối giữa hai stream không được đảm bảo chỉ bởi đoạn code này. Đây là caveat preprocessing nên kiểm chứng dữ liệu trước khi khẳng định alignment hoàn hảo.

### 7.3. Taxonomy và cân bằng lớp

Target evaluation dùng năm lớp chuẩn: Walking, Upstairs, Downstairs, Sitting, Standing. UCI-HAR có thêm Laying, MotionSense có thêm Jogging; downstream lọc các nhãn ngoài `[0,5)`. HHAR gốc có nhãn khác như biking/null nhưng script project chỉ giữ năm lớp chung. TS-TCC/PCL/SwAV standalone không mặc định lọc 5 lớp trong wrapper, nên lớp thứ sáu có thể tham gia SSL dù runner đọc train hay all. Cần phân biệt taxonomy của objective pretraining với taxonomy classifier downstream.

## 8. Evaluation protocol

### 8.1. Metrics

Evaluator dùng Accuracy, macro Precision, macro Recall, Macro F1 và Weighted F1; few-shot report còn ghi Cohen’s kappa, per-class F1 và confusion matrix. Với mỗi lớp \(c\):

\[
P_c=\frac{TP_c}{TP_c+FP_c},\quad
R_c=\frac{TP_c}{TP_c+FN_c},\quad
F1_c=\frac{2P_cR_c}{P_c+R_c}.
\]

Macro F1 là trung bình không trọng số giữa các lớp:

\[
F1_{macro}=\frac{1}{C}\sum_{c=1}^{C}F1_c.
\]

Accuracy phản ánh tỷ lệ dự đoán đúng tổng thể nhưng có thể bị lớp đông chi phối. Macro F1 cho mỗi activity mức đóng góp ngang nhau; do đó nên dùng **Macro F1 làm metric chính**, kèm Accuracy làm metric dễ diễn giải và per-class F1/confusion matrix để phát hiện lớp yếu. Kết luận cuối cùng nên đi cùng metric phụ thay vì chỉ dựa Macro F1.

### 8.2. Seeds và tổng hợp

`run_few_shot.py` mặc định dùng seeds `[42,100,2024,7,99]`; mỗi seed tạo subset \(k\)-per-class mới và huấn luyện lại downstream head/encoder. `save_k_shot_report()` lưu chi tiết từng seed cùng summary; mean/std trong summary được tính bằng NumPy `mean`/`std` mặc định (population standard deviation, `ddof=0`) trên các seed đã chạy.

Nên trình bày:

\[
\text{Macro-F1}=\bar{x}\pm s
\]

trên thang phần trăm và ghi rõ \(n\) seeds, loại độ lệch chuẩn (`ddof=0` nếu giữ nguyên implementation), \(k\) là số mẫu mỗi lớp, source→target, backbone và protocol. Không được gộp các cặp transfer thiếu kết quả như giá trị 0; chỉ so sánh trên tập cặp/configuration có đủ phương pháp được đối chiếu, và nêu số cặp được dùng.

### 8.3. Confusion matrix

Confusion matrix được tính với label IDs cố định 0–4. Few-shot report cộng matrix qua seeds rồi ảnh `aggregated_confusion_matrix.png` hiển thị tổng chia số seed, tức trung bình **số mẫu** trên mỗi seed, không phải row-normalized rate. Khi đưa vào báo cáo cuối nên chú thích cách scale; có thể bổ sung phiên bản chuẩn hóa theo hàng để so sánh recall từng lớp và các nhầm lẫn có tính hệ thống.

## 9. Kết quả hiện có và đề xuất trình bày thực nghiệm

`outputs_evaluation/aggregated_k_shot_detailed.csv` có các trường Method, Backbone, Source, Target, Shots, Protocol, F1/Accuracy mean–std và timing; kết quả dạng thư mục nằm dưới `outputs_evaluation/cross_k_shot/<method>/<backbone>/<source>_to_<target>/<shot>/<protocol>/`. Các notebook phân tích hiện có trong `scripts/05_analysis/compare/` gồm `analyze_results.ipynb`, `compare_pcl_swav.ipynb`, `compare_results.ipynb`, `compare_tstcc_lstm.ipynb`, `compare_tstcc_lstm_lct_tcct_fft.ipynb`, `compare_tstcc_pcl.ipynb`. Mục 9.4 tóm tắt một đối chiếu cụ thể từ CSV; các mục 9.1–9.3 vẫn là đề xuất bố cục và phân tích, không phải kết luận cho toàn bộ phương pháp trong repository.

### 9.1. Bảng nên có

1. **Bảng chính theo method × backbone × protocol:** lấy một mức shot cố định (ví dụ 100-shot) và báo Macro F1/Accuracy dạng mean ± std, kèm số seed và số cặp source→target khả dụng.
2. **Bảng few-shot:** hàng là \(k\) mẫu/lớp, cột là method/protocol; nếu quá rộng, tách từng target hoặc từng backbone.
3. **Bảng transfer pairs:** liệt kê source, target, shot, backbone và LP/partial/FT. Không gộp `hhar_watch` với target pocket/phone thành một tổng bình quân duy nhất.
4. **Bảng hiệu quả–chi phí:** Macro F1 cùng params, MACs/FLOPs (nếu artifact có), pretraining time, inference latency và checkpoint size. Chỉ đưa chỉ số chi phí khi nguồn có ghi; không suy ra compute từ độ sâu mô hình.
5. **Bảng ablation:** so sánh objective thành phần của hybrid, augmentation, backbone hoặc hyperparameter chỉ khi các run có protocol/seed khớp.

### 9.2. Biểu đồ và thứ tự so sánh

| Hình đề xuất | Dạng và trục | Nhóm/hue và thông điệp | Vị trí |
|---|---|---|---|
| So sánh 100-shot | Grouped bar; x=method/backbone, y=Macro F1 (%), error bar=std | Hue=LP/FT; chia panel theo target hoặc source→target. Cho thấy khác biệt phương pháp ở cùng shot/protocol. | Chương kết quả chính. |
| Đường cong few-shot | Line plot; x=\(k\) mẫu/lớp, y=Macro F1 (%) | Hue=method; panel=target domain, nét/marker riêng cho LP và FT. Làm rõ tốc độ cải thiện theo nhãn target. | Sau bảng few-shot. |
| Heatmap source×target | Ma trận màu; hàng=source, cột=target, màu=Macro F1 | Một hình cho method/backbone/protocol/shot cố định; ô thiếu dữ liệu để trống/N/A, không gán 0. Dùng để phát hiện chiều transfer bất đối xứng. | Phân tích domain shift. |
| Seed distribution | Boxplot; x=method/protocol, y=Macro F1 (%) | Có thể facet theo target hoặc shot. Hiện độ ổn định và outlier thay vì chỉ trung bình. | Phần robustness. |
| Confusion matrix | Heatmap row-normalized theo lớp thật | Dùng `aggregated_confusion_matrix.png` làm cơ sở nhưng ưu tiên chuẩn hóa theo hàng cho tỷ lệ; giữ số lượng trong phụ lục. Làm rõ cặp activity hay nhầm. | Phân tích lỗi. |
| Trade-off hiệu quả–chi phí | Scatter; x=latency hoặc MACs, y=Macro F1 | Màu=method, marker=backbone, error bar nếu so nhiều seeds. Chỉ vẽ dimensions có complexity metadata tương thích. | Thảo luận deployment/edge. |

So sánh nên tổ chức đồng thời theo bốn trục: method, backbone, source-target direction và \(k\). LP cần được giữ như phép thử representation trọng tâm nhưng chú thích về BatchNorm running statistics. FT cần được báo riêng vì nó cho phép biểu diễn thích nghi với target và không trả lời cùng câu hỏi với LP. Với target `hhar_watch`, trình bày panel/bảng riêng do khác biệt placement/kinematics với phone/pocket có thể là bottleneck vật lý, không chỉ do thuật toán.

### 9.3. Phân tích sâu đề xuất

- So sánh LP với FT trên cùng source, target, backbone, \(k\), seed; nếu LP cao hơn FT cần kiểm tra overfitting, LR, epoch cố định và BatchNorm adaptation trước khi gán nguyên nhân.
- Phân tích độ nhạy theo hướng chuyển giao (A→B so với B→A), không coi cặp domain là đối xứng.
- So sánh target phone với target watch riêng để phân biệt hardware/placement shift; không quy mọi suy giảm cho SSL method.
- Dùng per-class F1 và row-normalized confusion matrix để xem các hoạt động tương tự (ví dụ upstairs/downstairs) có nhầm nhiều không.
- Đối chiếu Macro F1 với accuracy và class support. Nếu chúng khác hướng, giải thích tác động imbalance thay vì chỉ báo metric thuận lợi.
- Đối với hybrid, dùng ablation kiểm soát để xác định giá trị thêm của prototype/swapped assignment so với TC thuần và objective baseline; cần cùng encoder, schedule, seed, data và target protocol.
- Đối chiếu quality với chi phí pretraining và inference trên cùng thiết bị/đoạn mã. Không tuyên bố trade-off tốt nếu latency/compute chưa được đo hoặc không cùng điều kiện.

### 9.4. So sánh TS-TCC baseline và cấu hình Conv-LSTM/FFT/TCCT ở 100-shot

Notebook [`compare_tstcc_lstm_lct_tcct_fft.ipynb`](../scripts/05_analysis/compare/compare_tstcc_lstm_lct_tcct_fft.ipynb) đọc [`aggregated_k_shot_detailed.csv`](../outputs_evaluation/aggregated_k_shot_detailed.csv) và vẽ Macro F1 theo shot cho từng cặp source→target, riêng `full_finetuning` và `linear_probing`. Bảng dưới đây tóm tắt mức 100-shot: mỗi ô là trung bình các `F1_Mean` đã lưu của ba cặp source→target đi vào target đó; Δ là cấu hình mới trừ `standard_ts3`, tính theo điểm phần trăm. Đây là trung bình qua các hướng source trong target, **không phải** độ lệch chuẩn giữa seed hay một lần chạy lại thực nghiệm.

| Target | Full FT: `standard_ts3` | Full FT: Conv-LSTM/FFT/TCCT | Δ (điểm %) | LP: `standard_ts3` | LP: Conv-LSTM/FFT/TCCT | Δ (điểm %) |
|---|---:|---:|---:|---:|---:|---:|
| `hhar_phone` | 72.82 | 69.10 | -3.72 | 58.41 | 46.98 | -11.43 |
| `hhar_watch` | 40.10 | 36.94 | -3.16 | 46.37 | 44.37 | -2.00 |
| `motion_sense` | 82.95 | 84.12 | +1.17 | 75.49 | 68.25 | -7.24 |
| `uci_har` | 91.79 | 90.55 | -1.24 | 80.90 | 73.72 | -7.18 |

Gộp bình quân 12 hướng chuyển giao, Macro F1 trung bình là `71.91 → 70.18` ở full fine-tuning (Δ `-1.74` điểm) và `65.30 → 58.33` ở linear probing (Δ `-6.97` điểm). Như vậy bảng hiện có **không** cho thấy cấu hình Conv-LSTM/FFT/TCCT cải thiện đồng đều: chỉ có mức tăng nhỏ ở target MotionSense với full fine-tuning; baseline cao hơn ở ba target còn lại và ở cả bốn target với linear probing. Đây là mô tả trên các kết quả sẵn có, không chứng minh nguyên nhân do backbone, FFT hay TCCT riêng lẻ; cần ablation kiểm soát và xác nhận seed/protocol trước khi đưa ra kết luận nhân quả.

### 9.5. Supervised in-domain full-label và đối chiếu SSL

Baseline mới dùng [Standard supervised runner](../experiments/supervised_in_domain/run.py), khởi tạo encoder và classifier ngẫu nhiên. Mỗi miền huấn luyện bằng toàn bộ train, chọn checkpoint có validation macro-F1 cao nhất rồi đánh giá test. Không nạp SSL checkpoint, không lấy mẫu K-shot, không gộp val/test vào train. Năm seed `42,100,2024,7,99` giữ nguyên split theo subject, thay khởi tạo/shuffle/dropout; tổng cộng 20 mô hình đã hoàn tất.

AdamW dùng LR 1e-3, weight decay 1e-4, batch 64, tối đa 100 epoch; early stopping patience 15, scheduler theo val F1 giảm LR một nửa sau 5 epoch không cải thiện. Encoder và head có 80.453 tham số có thể học. Mean và population SD (`ddof=0`) được tính từ metric chưa làm tròn của năm summary, sau khi đối chiếu saved predictions và epoch tốt nhất.

| Cấu hình | UCI-HAR | MotionSense | HHAR-Phone | HHAR-Watch |
|---|---:|---:|---:|---:|
| Supervised full-label | **92.32 ± 0.84** | **83.33 ± 4.07** | **83.15 ± 3.16** | **45.26 ± 5.64** |
| TS-TCC 100-shot FT | 91.79 ± 0.51 | 82.95 ± 1.60 | 72.82 ± 2.85 | 40.10 ± 2.70 |
| SwAV 100-shot FT | 90.83 ± 0.46 | 82.57 ± 2.07 | 72.39 ± 2.59 | 35.34 ± 2.48 |
| PCL 100-shot FT | 91.70 ± 0.56 | 81.49 ± 2.37 | 71.03 ± 3.13 | 37.94 ± 3.32 |
| CrossHAR-style 100-shot FT | 91.27 ± 0.67 | 77.45 ± 1.87 | 71.50 ± 1.31 | 39.80 ± 2.09 |
| TS-TCC × SwAV 100-shot FT | 91.61 ± 0.55 | 82.98 ± 1.61 | 71.92 ± 1.86 | 38.35 ± 3.61 |
| TS-TCC × PCL 100-shot FT | 91.42 ± 0.56 | 81.62 ± 2.24 | 73.64 ± 3.37 | 37.39 ± 2.91 |

Mọi ô dùng macro-F1 (%). Sáu cấu hình SSL giữ cùng Standard và dùng đủ **3/3 nguồn đối ứng theo từng đích**, năm seed. Mean lấy từ summary nguồn; SD tính trên năm trung bình nguồn theo seed, không lấy trung bình SD từng hướng. Supervised chỉ có một mốc theo đích, không nhân bản thành ba lượt độc lập.

So sánh này cho thấy mức điểm SSL 100-shot gần baseline full-label ở UCI/MS hơn ở HP, nhưng không chứng minh tác động riêng của tiền huấn luyện. Supervised dùng đầy đủ nhãn và chọn epoch bằng val; SSL có dữ liệu nguồn và giữ epoch cuối theo protocol lịch sử. Chưa có scratch K-shot cùng tập hỗ trợ và quy tắc lựa chọn checkpoint. Do đó baseline không được gọi là trần tuyệt đối, không dùng để suy rằng chuyển giao luôn thấp hơn hoặc để tuyên bố ý nghĩa thống kê.

HW có SD 5.64 điểm phần trăm và F1 qua seed 37.32–53.64%; cần giữ cảnh báo biến thiên thay vì dùng seed 42 đại diện. Ngay supervised cùng miền vẫn có mức test thấp: ma trận gộp năm seed cho thấy 71.40% Sitting→Standing và 62.31% Upstairs→Downstairs. Chưa tách được tác động subject, vị trí cảm biến và preprocessing, nên không quy toàn bộ khó khăn cho bước chuyển giao.

Chi tiết từng seed, accuracy, provenance và lệnh tổng hợp nằm trong [RESULTS](../docs/RESULTS.md). Kết quả source-only direct transfer được giữ thành kịch bản riêng, loại `source_test` khi so cross-domain, không gộp với bảng trên.

## 10. Tài liệu tham khảo

1. **Eldele, E., Ragab, M., Chen, Z., Wu, M., Kwoh, C. K., Li, X., & Guan, C.** (2021). *Time-Series Representation Learning via Temporal and Contextual Contrasting*. Proceedings of IJCAI-21, 2352–2359. DOI: [10.24963/ijcai.2021/324](https://doi.org/10.24963/ijcai.2021/324). [Paper](https://www.ijcai.org/proceedings/2021/324), [official implementation](https://github.com/emadeldeen24/TS-TCC).
2. **Li, J., Zhou, P., Xiong, C., & Hoi, S. C. H.** (2021). *Prototypical Contrastive Learning of Unsupervised Representations*. International Conference on Learning Representations (ICLR). [OpenReview](https://openreview.net/forum?id=KmykpuSrjcq), [official implementation](https://github.com/salesforce/PCL).
3. **Caron, M., Misra, I., Mairal, J., Goyal, P., Bojanowski, P., & Joulin, A.** (2020). *Unsupervised Learning of Visual Features by Contrasting Cluster Assignments*. Advances in Neural Information Processing Systems (NeurIPS 2020). DOI: [10.48550/arXiv.2006.09882](https://doi.org/10.48550/arXiv.2006.09882). [Paper](https://arxiv.org/abs/2006.09882), [official implementation](https://github.com/facebookresearch/swav).
4. **Thukral, M., Haresamudram, H., & Ploetz, T.** (2025). *Cross-Domain HAR: Few-Shot Transfer Learning for Human Activity Recognition*. ACM Transactions on Intelligent Systems and Technology, 16(1), 1–35. DOI: [10.1145/3704921](https://doi.org/10.1145/3704921).
5. **Li, Y., Zou, L., Nie, M., Zhu, T., Wu, Y., Xiao, Y., & Luo, K.** (2026). *Bridging domain and instance gaps: A prototype contrastive framework for robust human activity recognition*. Neurocomputing, 673, 132868. DOI: [10.1016/j.neucom.2026.132868](https://doi.org/10.1016/j.neucom.2026.132868). Bài này được ghi trong ghi chú hướng dẫn, nhưng không phải PCL Li et al. (2021) mà trainer `pcl` hiện triển khai.
6. **Chen, T., Kornblith, S., Norouzi, M., & Hinton, G.** (2020). *A Simple Framework for Contrastive Learning of Visual Representations*. Proceedings of ICML 2020, PMLR 119, 1597–1607. DOI: [10.48550/arXiv.2002.05709](https://doi.org/10.48550/arXiv.2002.05709).
7. **Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H., Laviolette, F., March, M., & Lempitsky, V.** (2016). *Domain-Adversarial Training of Neural Networks*. Journal of Machine Learning Research, 17(59), 1–35. [Paper](https://jmlr.org/papers/v17/15-239.html).
8. **Reyes-Ortiz, J. L., Anguita, D., Ghio, A., Oneto, L., & Parra, X.** (2013). *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository. DOI: [10.24432/C54S4K](https://doi.org/10.24432/C54S4K). [Dataset documentation](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
9. **Malekzadeh, M., Clegg, R. G., Cavallaro, A., & Haddadi, H.** (2019). *Mobile Sensor Data Anonymization*. Proceedings of the ACM/IEEE International Conference on Internet of Things Design and Implementation (IoTDI ’19), 49–58. DOI: [10.1145/3302505.3310068](https://doi.org/10.1145/3302505.3310068). [Dataset repository](https://github.com/mmalekzadeh/motion-sense).
10. **Stisen, A., Blunck, H., Bhattacharya, S., Prentow, T. S., Kjærgaard, M. B., Dey, A., Sonne, T., & Jensen, M. M.** (2015). *Smart Devices are Different: Assessing and Mitigating Mobile Sensing Heterogeneities for Activity Recognition*. Proceedings of the 13th ACM Conference on Embedded Networked Sensor Systems (SenSys ’15), 127–140. DOI: [10.1145/2809695.2809718](https://doi.org/10.1145/2809695.2809718).

---

**Ghi chú về độ chắc chắn:** các cấu hình, tensor shape, loss code và pipeline nêu trên được kiểm chứng trong repository. Thông tin paper CrossHAR được đối chiếu ở mức metadata/abstract của nguồn ACM/Crossref; báo cáo chỉ dùng claim teacher–student tổng quát từ mô tả đó và không gán các module riêng của implementation cho paper gốc khi chưa xác minh toàn văn.
