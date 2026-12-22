# Phụ lục: Hướng dẫn cài đặt và chạy mã nguồn

Mã nguồn: https://github.com/hao4533/ct439e-machine-unlearning

## 1. Tổng quan

| Thứ tự | Tệp | Vai trò | Đầu ra chính |
|---|---|---|---|
| 0 | `CIFAR100_ResNet50_RandomSearch.ipynb` | Random Search bằng Optuna (20 trial), huấn luyện mô hình đơn làm mốc | `results.json`, `timing.json`, cơ sở dữ liệu Optuna |
| 1 | `CIFAR100_SISA_01_Training.ipynb` | Chia shard/slice, huấn luyện SISA | `config.json`, 50 checkpoint |
| 2 | `CIFAR100_SISA_02_Unlearning.ipynb` | Chạy ba kịch bản unlearning, so sánh và đánh giá | Thư mục `unlearning_scenarios/` |

Thứ tự phụ thuộc: Tệp 0 → `results.json` → Tệp 1 → checkpoint → Tệp 2.

## 2. Yêu cầu môi trường

- Google Colab có GPU (thực nghiệm dùng Tesla T4).
- Google Drive đủ chỗ cho 50 checkpoint và các checkpoint sinh thêm khi unlearning.
- PyTorch và torchvision có sẵn trên Colab. Các thư viện còn lại được notebook cài bằng `pip`.
- Kết nối Internet để tải trọng số ResNet-50 ImageNet ở lần chạy đầu.

## 3. Cài đặt

### 3.1. Tải mã nguồn

```bash
git clone https://github.com/hao4533/ct439e-machine-unlearning.git
```

Có thể thay bằng **Code → Download ZIP** trên GitHub. Mở từng tệp `.ipynb` trên Colab và chọn **Runtime → Change runtime type → GPU**.

### 3.2. Chuẩn bị dữ liệu

Tải `cifar-100-python.tar.gz` từ trang CIFAR của Đại học Toronto và đặt vào `MyDrive/Training/`.

### 3.3. Thống nhất đường dẫn

Đường dẫn mặc định giữa các notebook chưa khớp nhau, cần sửa trước khi chạy.

Tệp 0, mục 1:

```python
!cp "/content/drive/MyDrive/Training/cifar-100-python.tar.gz" ./data/
```

Tệp 0, mục 2:

```python
SAVE_DIR = '/content/drive/MyDrive/Training/MachineLearning_RandomSearch'
```

Tệp 1:

```python
BASELINE_RESULTS_JSON = '/content/drive/MyDrive/Training/MachineLearning_RandomSearch/results.json'
```

**Lưu ý:** nếu không tìm thấy `results.json`, Tệp 1 vẫn chạy với siêu tham số dự phòng. Kiểm tra `hp_source` để chắc chắn không phải là `fallback`.

## 4. Tệp 0: Tinh chỉnh siêu tham số

Chạy tuần tự mục 1 đến 10. Khi xong, kiểm tra `results.json` có khóa `best_params`.

## 5. Tệp 1: Huấn luyện SISA

Chạy tuần tự đến hết mục 7. Khi thấy `TRAINING HANDOFF PASS`, ghi lại giá trị `EXACT_RUN_DIR`.

## 6. Tệp 2: Unlearning và đánh giá

### 6.1. Cấu hình (mục 2)

```python
EXACT_RUN_DIR = '<đường dẫn Tệp 1 đã in ra>'
EVAL_TEST = True           # mặc định là False
RUN_BASELINE = False       # giữ mặc định
SAVE_INTERMEDIATE = True   # giữ mặc định
FORCE_RERUN = False        # giữ mặc định
```

| Biến | Tác dụng |
|---|---|
| `EXACT_RUN_DIR` | Thư mục chứa cấu hình và checkpoint của Tệp 1. Notebook kiểm tra mã băm cấu hình và đủ 50 checkpoint. |
| `EVAL_TEST` | Đánh giá thêm trên 10.000 ảnh test. Tập test cũng được dùng làm dữ liệu ngoài tập huấn luyện cho MIA. |
| `RUN_BASELINE` | Huấn luyện Baseline ngay sau mỗi kịch bản. Để `False` vì mục 9 tự chạy Baseline. Nếu bật, Baseline bị train hai lần. |
| `SAVE_INTERMEDIATE` | Lưu checkpoint của từng slice được train lại, có thể dùng cho lần unlearning tiếp theo. |
| `FORCE_RERUN` | Chạy lại kịch bản dù đã có `results.json`. |

Nếu đã chạy kịch bản với `EVAL_TEST = False` rồi mới đổi sang `True`, đặt `FORCE_RERUN = True` và chạy lại mục 5 đến 7. Nếu không, mục 9 sẽ báo lỗi do thiếu kết quả test.

### 6.2. Thứ tự chạy

Chạy trong cùng một phiên Colab: **mục 1–4 → 5, 6, 7 → 9 → 8**.

Mục 9 chạy trước mục 8 vì Baseline chỉ được giữ trong bộ nhớ. Nếu chạy mục 8 trước, các cột Baseline sẽ trống (`NaN`).

### 6.3. Ba kịch bản

| Mục | Kịch bản | Tham số dùng trong báo cáo |
|---|---|---|
| 5 | Xóa 1 ảnh | `SAMPLE_ID = 33557` |
| 6 | Xóa 1 slice (900 ảnh) | `SLICE_SHARD = 0`, `SLICE_INDEX = 2` |
| 7 | Xóa 1 shard (4.500 ảnh), không cần huấn luyện lại | `SHARD_INDEX = 1` |

Ba kịch bản độc lập nên có thể chạy theo thứ tự bất kỳ.

### 6.4. Đánh giá và tổng hợp

- **Mục 9:** chạy Baseline và đánh giá bốn tiêu chí: Forgetting Efficacy, Retain Utility, Privacy (MIA), Retrain Gap. Kết quả được ghi vào `results.json` của từng kịch bản. Bước này tốn nhiều thời gian.
- **Mục 8:** so sánh SISA với Baseline về chi phí, thời gian và accuracy, xuất `summary.csv`, `summary.json`, `summary.png` và `baseline.json` cho từng kịch bản.

## 7. Cấu trúc thư mục sau khi chạy

```text
MyDrive/Training/
├── cifar-100-python.tar.gz
├── MachineLearning_RandomSearch/
│   ├── results.json
│   ├── timing.json
│   └── optuna_cifar100_random_metricsfixed_v1.db
└── SISA_CIFAR100_research_shard10/
    └── full_S10_R5_seed42/
        ├── config.json
        ├── initial_config.sha256
        ├── validation_before.json
        ├── shard_00_slice_00.pth ... shard_09_slice_04.pth
        └── unlearning_scenarios/
            ├── scenario1_one_sample_33557/
            ├── scenario2_one_slice_s0_r2/
            ├── scenario3_one_shard_1/
            └── summary.csv, summary.json, summary.png
```
