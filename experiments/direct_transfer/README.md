# Chuyển giao liên miền trực tiếp (source-only)

Không chạy lại SSL. Dùng checkpoint SSL có sẵn, học encoder và head bằng nhãn
**source-train**, sau đó giữ nguyên cả encoder lẫn head để test từng miền khác.
Không dùng target-train, target-val hoặc nhãn đích để tối ưu/chọn epoch.
Nhãn target-test chỉ được dùng để tính metric sau suy luận.

## Kế hoạch mặc định

| Thành phần | Thiết lập |
|---|---|
| Phương pháp | TS-TCC, SwAV, PCL, CrossHAR-style, TS-TCC × SwAV, TS-TCC × PCL |
| Backbone | Standard |
| Nguồn | UCI-HAR, MotionSense, HHAR-Phone, HHAR-Watch |
| Ngân sách nhãn nguồn | 100 mẫu/lớp (500 cửa sổ), toàn bộ source-train sau lọc 5 lớp |
| Tinh chỉnh | FT, 40 epoch; chọn epoch cuối, không chọn theo target-test |
| Seed | 42, 100, 2024, 7, 99 |
| Optimizer | Trainer hiện có: Adam, encoder LR 1e-4, head LR 1e-3, WD 1e-4 |

Tổng: **240 lần học trên nguồn, 720 lượt test liên miền**, cộng 240 phép đo
test nguồn. Mỗi mô hình nguồn chỉ học một lần rồi test ba đích; không học lại
cho từng cặp. Đây là số lượt dự kiến, không phải ước tính thời gian GPU.
Các seed full-label dùng cùng tập train nhưng khác khởi tạo head/thứ tự batch.
Chúng không phải các seed tiền huấn luyện độc lập.

Nếu chỉ chạy bốn phương pháp bắt buộc, dùng
`--methods tstcc tstcc_swav crosshar tstcc_pcl`: còn 160 lần học, 480 lượt test đích.
Chưa có kết quả của thiết lập này trong báo cáo; runner không sửa bản thảo.

## Chuẩn bị Kaggle

Upload **mã nguồn repository** và các checkpoint lên Kaggle Dataset, cùng dữ liệu
đã xử lý. Chỉ có checkpoint và thư mục này là chưa đủ: runner dùng các module
`models/`, `engines/`, `utils/`, `config/` của repository. Không cần dữ liệu thô.
GPU nên được bật. Nếu Kaggle thiếu dependency, cài theo requirements của repository
trong một cell riêng; script không tự cài đặt hoặc tải dữ liệu.

`CHECKPOINT_ROOT` phải trỏ thẳng tới thư mục **ssl_pretrain** có cấu trúc:

```text
ssl_pretrain/
  tstcc/uci_har/standard_ts3/tstcc_standard_encoder_pretrained_uci_har.pt
  swav/uci_har/standard_bs64/swav_standard_encoder_pretrained_uci_har.pt
  pcl/uci_har/standard/pcl_standard_encoder_pretrained_uci_har.pt
  crosshar/uci_har/standard/crosshar_standard_encoder_pretrained_uci_har.pt
  tstcc_swav/uci_har/standard/tstcc_swav_standard_encoder_pretrained_uci_har.pt
  tstcc_pcl/uci_har/standard/tstcc_pcl_standard_encoder_pretrained_uci_har.pt
  ... cùng cấu trúc cho motion_sense, hhar_phone, hhar_watch
```

Giữ cấu trúc này khi upload để không nhầm checkpoint giữa nguồn/phương pháp.
Nên upload cả config.json và tc_config.json cạnh checkpoint để truy vết.
Tag mặc định là `tstcc=ts3`, `swav=bs64`, các nhánh khác không tag: đây là
những nhóm all-source đã có trong dự án, không chọn nhóm clean khảo sát backbone.
Có thể đổi bằng `--tags tstcc=TEN_TAG swav=TEN_TAG`, hoặc `tstcc=` để bỏ tag.
Các snapshot này khác một số thiết lập SSL (ví dụ timestep, epoch); kết quả
so sánh là giữa cấu hình đã triển khai, không phải đối chứng chỉ thay loss.

`PROCESSED_ROOT` trỏ tới thư mục **processed**:

```text
processed/
  uci_har/{train,test}.pt
  motion_sense/{train,test}.pt
  hhar/hhar_phone/{train,test}.pt
  hhar/hhar_watch/{train,test}.pt
```

Nếu không đặt PROCESSED_ROOT, runner dùng registry dữ liệu hiện có của dự án.

## Câu lệnh trong Kaggle Notebook

Thay ba đường dẫn ví dụ dưới đây bằng đường dẫn thực tế trong bảng Input.
Một cell **kiểm tra trước**, không học hay tạo kết quả:

```bash
%%bash
export CHECKPOINT_ROOT=/kaggle/input/TEN_DATASET_CHECKPOINT/checkpoints/ssl_pretrain
export PROCESSED_ROOT=/kaggle/input/TEN_DATASET_DU_LIEU/processed
bash /kaggle/input/TEN_DATASET_CODE/CrossDomain-HAR-SSL/experiments/direct_transfer/run.sh --dry-run
```

Khi kiểm tra thành công, chạy cell tương tự **bỏ `--dry-run`**. Biến môi trường
trong cell trước không tự tồn tại ở cell mới, nên giữ hai dòng export trong mỗi cell.
Script không gọi pretraining, không ghi vào Kaggle Input.

Chạy thử một nhóm nhỏ trước khi chạy toàn bộ:

```bash
%%bash
export CHECKPOINT_ROOT=/kaggle/input/TEN_DATASET_CHECKPOINT/checkpoints/ssl_pretrain
export PROCESSED_ROOT=/kaggle/input/TEN_DATASET_DU_LIEU/processed
bash /kaggle/input/TEN_DATASET_CODE/CrossDomain-HAR-SSL/experiments/direct_transfer/run.sh \
  --methods tstcc --sources uci_har --budgets 100 --seeds 42
```

Đặt `--output /kaggle/working/direct_smoke` cho run thử nếu định đổi số seed
khi chạy đầy đủ. Các nhóm đã ghi manifest không cho trộn cấu hình/seed khác vào
cùng chỗ. Chạy lại đúng cấu hình sẽ tự tiếp tục nhóm chưa xong.

Chia tải theo phương pháp hoặc nguồn bằng `--methods ... --sources ...`.
Mặc định đích vẫn là ba miền còn lại, kể cả khi chỉ chọn một nguồn.
Mở rộng đường cong bằng `--budgets 10 50 100 all`; thêm LP bằng `--modes ft lp`.
LP giữ hành vi trainer hiện tại: đóng băng trọng số nhưng BatchNorm vẫn có thể
cập nhật thống kê khi train. Các mở rộng này không nằm trong 240 lần học mặc định.

## Kết quả và chạy tiếp

```text
/kaggle/working/outputs_evaluation/direct_transfer/
  method/standard_tag/source/100_shot/full_finetuning/
    manifest.json
    seeds/42/{source_model.pt,training_metadata.json,evaluations.json}
    source_test/{summary_*.json,detailed_all_seeds.json,aggregated_confusion_matrix.png}
    source_to_target/{summary_*.json,detailed_all_seeds.json,aggregated_confusion_matrix.png}
```

Ngân sách toàn bộ train có tên `all_source_train`, không giả làm một K cố định.
`source_model.pt` chứa cả encoder và head; không thay bằng encoder-only khi test.
Manifest lưu checksum checkpoint/dữ liệu và cấu hình. Nếu cùng đầu ra nhưng
cấu hình hoặc đầu vào đổi, runner dừng để tránh trộn kết quả. File lock ngăn
hai tiến trình cùng ghi một nhóm. Khi ngắt giữa các đích, checkpoint nguồn được
nạp lại để hoàn tất suy luận, không fine-tune lại nếu marker huấn luyện còn đủ.
Nếu ngắt giữa epoch trước khi commit checkpoint, seed đó được học lại từ đầu.

Để chạy tiếp ở phiên Kaggle mới, phải giữ/copy **toàn bộ đầu ra cũ** vào một thư
mục writable và trỏ `--output` tới đó; chỉ có SSL checkpoint không đủ khôi phục
các lần fine-tuning đã hoàn tất. Giữ đường dẫn Input như cũ để manifest đối ứng.
Đầu ra tách khỏi `cross_k_shot`, tránh gộp nhầm kết quả có nhãn nguồn và nhãn đích.

Test nguồn sau SSL all-source là phép đo mô tả, không khẳng định chưa từng thấy
tín hiệu test nguồn. HHAR Phone/Watch có thể chung người/phiên; chuyển thiết bị
không tự động đồng nghĩa kiểm định người mới hoàn toàn độc lập.

## Các cell đầy đủ khi đã clone GitHub trên Kaggle

`prepare_kaggle.py` tìm đầu vào đã giải nén trong `/kaggle/input`, từ chối lựa
chọn mơ hồ, kiểm tra tám split, năm lớp, đủ 100 mẫu/lớp train, giá trị hữu hạn,
GPU và nạp strict/forward 24 checkpoint Standard. Nó chỉ tạo symlink và manifest
trong Working, không sao chép hay sửa checkpoint gốc và không huấn luyện.
Nếu thiếu PyTorch/dependency, lỗi được báo trước khi bắt đầu batch thí nghiệm.
Nếu không có config bên cạnh weights, không thể xác minh chỉ từ weights rằng
SSL đã dùng dataset_all; chương trình ghi rõ giới hạn đó.

Sau cell clone/cài requirements, chạy:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/CrossDomain-HAR-SSL
test -f experiments/direct_transfer/prepare_kaggle.py
python -u experiments/direct_transfer/prepare_kaggle.py 2>&1 | tee /kaggle/working/direct_preflight.log
```

Nếu `test -f` thất bại, phiên bản GitHub đã clone chưa có helper mới. Cần đưa
helper lên GitHub và pull phiên bản mới (hoặc upload helper vào clone), không
phải do `.gitignore` bỏ qua thư mục experiments.

Khi preflight in READY, kiểm tra kế hoạch:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/CrossDomain-HAR-SSL
export CHECKPOINT_ROOT=/kaggle/working/direct_inputs/ssl_pretrain
export PROCESSED_ROOT=/kaggle/working/direct_inputs/processed
bash experiments/direct_transfer/run.sh --dry-run
```

Chạy smoke test vào đầu ra **riêng**; hai epoch chỉ kiểm tra đường chạy,
không phải kết quả để đưa vào báo cáo:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/CrossDomain-HAR-SSL
export CHECKPOINT_ROOT=/kaggle/working/direct_inputs/ssl_pretrain
export PROCESSED_ROOT=/kaggle/working/direct_inputs/processed
bash experiments/direct_transfer/run.sh --methods tstcc --sources uci_har \
  --budgets 100 --seeds 42 --epochs 2 --output /kaggle/working/direct_smoke \
  2>&1 | tee /kaggle/working/direct_smoke.log
```

Chạy chính thức; chạy lại cell này để tiếp tục đúng cấu hình:

```bash
%%bash
set -euo pipefail
cd /kaggle/working/CrossDomain-HAR-SSL
export CHECKPOINT_ROOT=/kaggle/working/direct_inputs/ssl_pretrain
export PROCESSED_ROOT=/kaggle/working/direct_inputs/processed
bash experiments/direct_transfer/run.sh 2>&1 | tee -a /kaggle/working/direct_transfer_run.log
```

Tùy chọn tạo gói tải về sau khi chạy xong (không cần gói checkpoint SSL gốc):

```bash
%%bash
set -euo pipefail
cd /kaggle/working
python -m pip freeze > direct_environment.txt
git -C CrossDomain-HAR-SSL rev-parse HEAD > direct_code_commit.txt
zip -r -q direct_transfer_results.zip outputs_evaluation/direct_transfer \
  direct_inputs/input_manifest.json direct_preflight.log direct_transfer_run.log \
  direct_environment.txt direct_code_commit.txt
```

Tải gói kết quả hoặc lưu Notebook Version có outputs trước khi kết thúc phiên;
Working của phiên tương tác không phải bản sao lưu tự động. Tệp ZIP chứa cả
mô hình đã fine-tune để hỗ trợ chạy tiếp; không trộn `direct_smoke` vào số liệu.

Nếu có nhiều bản trùng tên, tạo JSON overrides, ví dụ
`{"checkpoint/tstcc/uci_har": "/kaggle/input/.../tstcc_standard_encoder_pretrained_uci_har.pt"}`,
rồi chạy `prepare_kaggle.py --overrides /kaggle/working/input_overrides.json`.
Các khóa dữ liệu có dạng `data/uci_har/train`. Nếu chỉ chạy bốn phương pháp,
truyền cùng danh sách `--methods tstcc tstcc_swav crosshar tstcc_pcl` cho cả
preflight, dry-run và run chính thức. Không tự chọn một bản weights trùng tên
vì có thể đó là checkpoint clean hoặc một lần chạy khác.
