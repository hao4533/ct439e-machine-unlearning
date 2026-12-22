# Phụ lục: Hướng dẫn cài đặt và chạy mã nguồn

Mã nguồn: https://github.com/hao4533/ct439e-machine-unlearning

## 1. Các tệp mã nguồn

| Thứ tự | Tệp | Vai trò | Đầu ra chính |
|---|---|---|---|
| 0 | `CIFAR100_ResNet50_RandomSearch.ipynb` | Random Search bằng Optuna (20 trial), huấn luyện mô hình đơn làm mốc | `results.json`, `timing.json`, cơ sở dữ liệu Optuna |
| 1 | `CIFAR100_SISA_01_Training.ipynb` | Chia shard/slice, huấn luyện SISA | `config.json`, 50 checkpoint |
| 2 | `CIFAR100_SISA_02_Unlearning.ipynb` | Chạy ba kịch bản unlearning, so sánh và đánh giá | Thư mục `unlearning_scenarios/` |

Thứ tự phụ thuộc: Tệp 0 → `results.json` → Tệp 1 → checkpoint → Tệp 2.

## 2. Yêu cầu môi trường

- Google Colab có GPU (thực nghiệm dùng Tesla T4).
- Google Drive đủ chỗ cho 50 checkpoint và các checkpoint sinh thêm khi unlearning.
- PyTorch và torchvision có sẵn trên Colab. Các thư viện còn lại (Optuna, scikit-learn, pandas...) được notebook cài bằng `pip`.
- Kết nối Internet để tải trọng số ResNet-50 ImageNet ở lần chạy đầu.

## 3. Cài đặt

### 3.1. Tải mã nguồn

```bash
git clone https://github.com/hao4533/ct439e-machine-unlearning.git
```

Có thể thay bằng **Code → Download ZIP** trên GitHub. Sau đó mở từng tệp `.ipynb` trên Colab và chọn **Runtime → Change runtime type → GPU**.

### 3.2. Chuẩn bị dữ liệu

Tải `cifar-100-python.tar.gz` từ trang CIFAR của Đại học Toronto và đặt vào `MyDrive/Training/`.

### 3.3. Thống nhất đường dẫn

Đường dẫn mặc định giữa các notebook chưa khớp nhau. Sửa các dòng sau trước khi chạy:

Trong Tệp 0 (mục 1), đổi lệnh chép dữ liệu:

```python
!cp "/content/drive/MyDrive/Training/cifar-100-python.tar.gz" ./data/
```

Trong Tệp 0 (mục 2):

```python
SAVE_DIR = '/content/drive/MyDrive/Training/MachineLearning_RandomSearch'
```

Trong Tệp 1:

```python
BASELINE_RESULTS_JSON = '/content/drive/MyDrive/Training/MachineLearning_RandomSearch/results.json'
```

**Lưu ý:** nếu Tệp 1 không tìm thấy `results.json`, notebook vẫn chạy với siêu tham số dự phòng. Kiểm tra `hp_source` để chắc chắn không phải là `fallback`.

## 4. Chạy mã nguồn

### 4.1. Tệp 0: Tinh chỉnh siêu tham số

Chạy tuần tự mục 1 đến 10. Kiểm tra `results.json` có khóa `best_params`.

### 4.2. Tệp 1: Huấn luyện SISA

Chạy tuần tự đến hết mục 7. Khi thấy `TRAINING HANDOFF PASS`, ghi lại giá trị `EXACT_RUN_DIR`.

### 4.3. Tệp 2: Unlearning và đánh giá

Ở mục 2, đặt:

```python
EXACT_RUN_DIR = '<đường dẫn Tệp 1 đã in ra>'
EVAL_TEST = True       # mặc định là False
RUN_BASELINE = True    # mặc định là False
```

Chạy mục 1 đến 4, sau đó chạy các kịch bản:

| Mục | Kịch bản | Tham số dùng trong báo cáo |
|---|---|---|
| 5 | Xóa 1 ảnh | `SAMPLE_ID = 33557` |
| 6 | Xóa 1 slice (900 ảnh) | `SLICE_SHARD = 0`, `SLICE_INDEX = 2` |
| 7 | Xóa 1 shard (4.500 ảnh) | `SHARD_INDEX = 1` |

Ba kịch bản độc lập nên có thể chạy theo thứ tự bất kỳ. Cuối cùng:

- Mục 8 so sánh SISA với Baseline, xuất `summary.csv`, `summary.json`, `summary.png`.
- Mục 9 đánh giá Forgetting Efficacy, Retain Utility, Privacy (MIA) và Retrain Gap. Mục này có thể chạy lại Baseline nên tốn thêm thời gian.

Nếu kịch bản đã có `results.json`, notebook đọc lại kết quả cũ của nhánh SISA. Đặt `FORCE_RERUN = True` để chạy lại.

## 5. Cấu trúc thư mục sau khi chạy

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
        ├── shard_00_slice_00.pth ... shard_09_slice_04.pth
        └── unlearning_scenarios/
```
