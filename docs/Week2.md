# Báo cáo tuần 2 – Image Classification with Transfer Learning on SageMaker

**Môn học:** Cloud Computing đợt 2 – HK1 2026–2027 · **GVHD:** Huỳnh Xuân Phụng
**Repository:** https://github.com/TruongLongLe/trash-cls-sagemaker
**Minh chứng:** https://github.com/TruongLongLe/trash-cls-sagemaker/tree/main/evidence/week-2

## 1. Thông tin nhóm và mục tiêu

### 1.1. Thành viên và vai trò

| Họ và tên | MSSV | Vai trò tuần 2 |
|---|---|---|
| Lê Trương Long | 24139028 | Chuẩn bị dữ liệu trên S3; build, push và scan image trên ECR; chạy Training Job; chụp minh chứng, vẽ biểu đồ kết quả; tổng hợp báo cáo |
| Ngô Duy Thái | 24139049 | Viết `model.py`, `train.py`, Dockerfile; script chạy job và lấy kết quả; vẽ sơ đồ pipeline và kiến trúc mô hình; quản lý repo GitHub |

### 1.2. Mục tiêu tuần 2

- Huấn luyện mô hình phân loại rác trên SageMaker.
- Đóng gói code huấn luyện thành Docker image, lưu trong private ECR `trash-train`, có scan on push.
- So sánh kết quả 5 lớp với baseline bằng số liệu cụ thể.
- Commit đều đặn, minh chứng lưu trong `evidence/week-2`.

**Kết quả:** hoàn thành cả 4 mục tiêu. Mô hình cải tiến đạt test accuracy **0,8900**, cao hơn baseline (**0,7933**) 9,7 điểm phần trăm.

## 2. Chuẩn bị dữ liệu

Nhóm dùng bộ TrashNet (giấy phép MIT), gồm 2.527 ảnh 512×384 thuộc 6 lớp. Lớp `trash` chỉ có 137 ảnh nên bị loại. Với 5 lớp còn lại, script `prepare_data.py` lấy ngẫu nhiên 400 ảnh mỗi lớp (seed 42) rồi chia 70/15/15:

| Lớp | Train | Val | Test | Tổng |
|---|---|---|---|---|
| cardboard, glass, metal, paper, plastic (mỗi lớp) | 280 | 60 | 60 | 400 |
| **Tổng** | **1.400** | **300** | **300** | **2.000** |

Script kiểm tra 3 tập không trùng ảnh và ghi danh sách vào `split.csv`, nên chạy lại vẫn ra đúng bộ dữ liệu này. Ảnh được đồng bộ lên `s3://trash-cls-026262619349/dataset/` và mã hóa SSE-KMS bằng khóa `trash-cls-cmk`.

- Code: [scripts/prepare_data.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/scripts/prepare_data.py)
- [01 – Chạy prepare_data.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/01_prepare_data.png) · [prepare_data.log](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/prepare_data.log) · [split.csv](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/split.csv)
- [02 – Kiểm tra số ảnh và mã hóa trên S3](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/02_s3_dataset_check.png)
- [03 – Thư mục dataset/ trên S3 Console](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/03_s3_dataset_console.png)

## 3. Pipeline huấn luyện bằng container

### 3.1. Luồng tổng quát

- Sơ đồ: [training_pipeline.png](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/docs/figures/training_pipeline.png) · [file draw.io](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/docs/figures/training_pipeline.drawio)

### 3.2. Docker image

Image dựa trên `python:3.11-slim`, cài PyTorch 2.5.1 bản CPU. Trọng số ResNet18 (ImageNet) được tải sẵn khi build, nên Training Job chạy được ở chế độ **network isolation** (không cần Internet). Image nặng 1,07 GB, sau khi nén trên ECR còn 336 MB.

- Code: [docker/Dockerfile](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/docker/Dockerfile)
- [04 – Build image](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/04_docker_build.png) · [docker_build.log](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/docker_build.log)
- [05 – Push lên ECR](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/05_ecr_push.png) · [docker_push.log](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/docker_push.log)

### 3.3. Kết quả scan on push

| Mức độ | Số lỗ hổng |
|---|---|
| CRITICAL | 0 |
| HIGH | 16 (openssl 9, util-linux 4, glibc 2, perl 1) |
| MEDIUM | 11 |
| LOW | 3 |

Các lỗ hổng HIGH đều nằm trong gói hệ điều hành của image nền, không nằm trong code của nhóm. Ở tuần 3, nhóm sẽ thêm bước cập nhật gói hệ thống vào Dockerfile, build image v2 và scan lại để so sánh.

- [06 – Kết quả scan](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/06_ecr_scan.png) · [07 – Chi tiết lỗ hổng HIGH](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/07_ecr_scan_high.png) · [ecr_scan_v1.json](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/ecr_scan_v1.json)

## 4. Huấn luyện trên SageMaker

### 4.1. Mô hình

- Sơ đồ: [model_architecture.png](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/docs/figures/model_architecture.png) · [file draw.io](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/docs/figures/model_architecture.drawio)

Cả hai mô hình dùng ResNet18 đã huấn luyện trên ImageNet, thay lớp cuối bằng `fc` 512 → 5 lớp.

| | Baseline | Cải tiến A |
|---|---|---|
| Phần được huấn luyện | chỉ lớp `fc` | `layer4` và `fc` |
| Augmentation | không | có |
| Số tham số được huấn luyện | 2.565 | 8.396.293 |
| Tổng số tham số | 11.179.077 | 11.179.077 |

### 4.2. Cấu hình huấn luyện

| Thông số | Giá trị |
|---|---|
| Instance | `ml.m5.xlarge` (4 vCPU, không GPU) |
| Role | `LabRole` |
| Mã hóa | ổ đĩa và output bằng khóa KMS `trash-cls-cmk` |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rate | `fc` 1e-3, `layer4` 1e-4, giảm dần theo cosine |
| Epoch / batch | tối đa 10 / 32 |
| Early stopping | dừng nếu val accuracy không tăng sau 3 epoch, lưu model có val accuracy cao nhất |

Tập test chỉ được đánh giá **một lần** sau khi đã chọn model theo tập val.

- Code: [src/model.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/src/model.py) · [src/train.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/src/train.py) · [scripts/start_training.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/scripts/start_training.py) · [scripts/fetch_results.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/scripts/fetch_results.py)

### 4.3. Minh chứng

| Nội dung | Baseline (`trash-baseline-20261212-144018`) | Cải tiến A (`trash-improved-a-20261212-150327`) |
|---|---|---|
| Chạy job từ CloudShell | [08](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/08_train_baseline_cli.png) | |
| Trang job trên Console | [09a](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/09a_train_baseline_console.png) · [09b](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/09b_train_baseline_console.png) · [09c](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/09c_train_baseline_console.png) | [12a](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/12a_train_improved_a_job.png) · [12b](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/12b_train_improved_a_job.png) · [12c](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/12c_train_improved_a_job.png) |
| Log CloudWatch | [10](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/10_train_baseline_logs.png) | [13](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/13_train_improved_a_logs.png) |
| Kết quả chi tiết | [11](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/11_fetch_baseline.png) | [14 – so sánh 2 job](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/14_compare.png) |

## 5. Kết quả và so sánh với baseline

### 5.1. Kết quả trên tập test (300 ảnh)

| Chỉ số | Baseline | Cải tiến A | Chênh lệch |
|---|---|---|---|
| **Test accuracy** | **0,7933** | **0,8900** | **+9,7 điểm** |
| **Test macro F1** | **0,7930** | **0,8898** | **+9,7 điểm** |
| Số ảnh đoán sai | 62 | 33 | giảm 47% |

Recall từng lớp:

| Lớp | Baseline | Cải tiến A |
|---|---|---|
| cardboard | 0,817 | 0,883 |
| glass | 0,817 | 0,867 |
| metal | 0,700 | **0,933** |
| paper | 0,933 | 0,933 |
| plastic | 0,700 | **0,833** |

- [15 – Learning curve](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/15_learning_curve.png)
- [16 – Confusion matrix](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/16_confusion_matrix.png)
- [17 – Recall từng lớp](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/17_per_class_recall.png)
- Số liệu gốc: [results/](https://github.com/TruongLongLe/trash-cls-sagemaker/tree/main/evidence/week-2/results) · Script vẽ: [scripts/plot_results.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/scripts/plot_results.py)

### 5.2. Nhận xét

- **Baseline bị giới hạn bởi số tham số học được.** Chỉ có 2.565 tham số của lớp `fc` được cập nhật, nên train accuracy (0,83) và val accuracy (0,83) gần bằng nhau và đều dừng ở mức thấp. Job tự dừng ở epoch 9, cho thêm epoch cũng không cải thiện.
- **Mở `layer4` giúp mô hình học được đặc trưng riêng của bài toán.** Lớp metal và plastic tăng mạnh nhất. Lỗi nhầm metal → glass giảm từ 13 ảnh còn 2, vì cả hai đều bóng và phản chiếu ánh sáng, mà đặc trưng ImageNet có sẵn chưa phân biệt được.
- **Cải tiến A bắt đầu overfit sau epoch 7:** train accuracy lên 0,99 nhưng val loss tăng lại. Early stopping giữ model ở epoch 7, nên không cần tăng số epoch.
- **Lỗi còn lại:** cardboard → paper (7 ảnh), plastic → glass (7 ảnh). Phần này sẽ phân tích chi tiết ở tuần 4.

## 6. Chi phí

Hai Training Job có thời gian tính tiền lần lượt 526 s và 767 s (ảnh 09a, 12a). Với đơn giá `ml.m5.xlarge` khoảng 0,23 USD/giờ, tổng chi phí **ước tính khoảng 0,08 USD**. Training Job tự tắt máy khi chạy xong, cuối mỗi buổi nhóm đều End Lab.

Theo trang Learner Lab, tổng ngân sách đã dùng từ đầu dự án đến nay là **0,3 USD / 50 USD**. Con số này gồm cả tuần 1 và tuần 2, gồm chi phí training, lưu trữ S3, ECR và khóa KMS.

- [18 – Ngân sách Learner Lab đã dùng](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-2/18_learner_lab_budget.png)

## 7. Kế hoạch tuần 3

Theo kế hoạch tuần 1, việc thử Endpoint và Batch Transform thuộc tuần 2. Nhóm dời sang đầu tuần 3, vì image `trash-train:v1` hiện chỉ có chế độ train. Muốn dự đoán thì phải bổ sung phần serving (`/ping`, `/invocations`) và build image v2. Load test và CloudWatch Alarm ở tuần 3 cũng cần endpoint, nên làm chung giúp build image một lần và tiết kiệm chi phí.

- **Image v2:** thêm phần serving, cập nhật gói hệ thống để giảm lỗ hổng HIGH, scan lại.
- **Batch Transform:** dự đoán 300 ảnh test, ghi kết quả vào S3 `batch/`.
- **Endpoint:** triển khai model Cải tiến A, xóa ngay sau mỗi buổi.
- **Load test:** ít nhất 100 ảnh/phút, đo độ trễ p95.
- **CloudWatch Alarm:** cảnh báo khi endpoint trả lỗi.
- **Rà soát LabRole** theo nguyên tắc đặc quyền tối thiểu; script triển khai và dọn dẹp tài nguyên.

## 8. Worklog và sử dụng AI

### 8.1. Worklog tuần 2

| Ngày | Thành viên | Công việc | Số giờ |
|---|---|---|---|
| 11/12 | Lê Trương Long | Tìm hiểu TrashNet, viết và chạy thử `prepare_data.py` | 2 |
| 12/12 | Lê Trương Long | Chạy `prepare_data.py` trên CloudShell, đưa 2.000 ảnh lên S3, kiểm tra mã hóa, chụp minh chứng | 1,5 |
| 12/12 | Lê Trương Long | Build image, test offline, push lên ECR, đọc kết quả scan | 1,5 |
| 12/12 | Lê Trương Long | Chạy 2 Training Job, lấy kết quả, chụp minh chứng Console và CloudWatch | 1,5 |
| 13/12 | Lê Trương Long | Đẩy minh chứng lên GitHub, vẽ biểu đồ kết quả bằng `plot_results.py` | 1,5 |
| 13/12 | Lê Trương Long | Tổng hợp báo cáo tuần 2 | 1 |
| 12/12 | Ngô Duy Thái | Tìm hiểu SageMaker Training Job với container tự build (cấu trúc `/opt/ml`, hyperparameters, output) | 1,5 |
| 12/12 | Ngô Duy Thái | Viết và chạy thử `model.py`, `train.py`, Dockerfile | 3 |
| 12/12 | Ngô Duy Thái | Viết `start_training.py`, `fetch_results.py`; quản lý nhánh, merge repo | 1,5 |
| 13/12 | Ngô Duy Thái | Vẽ sơ đồ pipeline và kiến trúc mô hình trên draw.io | 2 |
| 14/12 | Ngô Duy Thái | Chỉnh sửa sơ đồ theo góp ý, xuất lại ảnh; rà soát báo cáo | 1 |

| Thành viên | Tổng số giờ tuần 2 |
|---|---|
| Lê Trương Long | 9 |
| Ngô Duy Thái | 9 |

**Commit minh chứng:**
- Script chuẩn bị dữ liệu: https://github.com/TruongLongLe/trash-cls-sagemaker/commit/dde311d8b230903b72dd5fd6b3d1ff6e1e223188
- Dockerfile: https://github.com/TruongLongLe/trash-cls-sagemaker/commit/65cd49003b804b9b43dbecb5d3f6cb63ef30bbbe
- Mô hình và script huấn luyện: https://github.com/TruongLongLe/trash-cls-sagemaker/commit/676c77a41aeaf9b9b9672958afa776c58dc8c29a
- Script chạy job và lấy kết quả: https://github.com/TruongLongLe/trash-cls-sagemaker/commit/ad8530f720ac34f4e283f8aee3d935e4ee08b036
- Build, push, scan image: https://github.com/TruongLongLe/trash-cls-sagemaker/commit/6af16b2a238f7664ebeb7229d5e9773c10cb51c4
- Kết quả 2 Training Job: https://github.com/TruongLongLe/trash-cls-sagemaker/commit/7f2a900746cb7359c7c57897c0ca5ebce245dadd
- Biểu đồ và số liệu gốc: https://github.com/TruongLongLe/trash-cls-sagemaker/commit/5953ea3469d22ba5543b8c11d8e4aaa7c97a2d41
- Sơ đồ pipeline và kiến trúc mô hình: https://github.com/TruongLongLe/trash-cls-sagemaker/commit/eafea848b5589836f48cca38d1c3dc9f1435a5ca

### 8.2. Phần có sử dụng AI

Nhóm sử dụng Claude làm công cụ hỗ trợ:

| Nội dung | Mức độ | Nhóm kiểm chứng |
|---|---|---|
| Viết `prepare_data.py`, `train.py`, `model.py`, Dockerfile, `start_training.py`, `fetch_results.py`, `plot_results.py` | AI viết bản đầu, nhóm đọc hiểu, chỉnh sửa | Chạy thử trên CloudShell và SageMaker, đối chiếu số liệu với log CloudWatch |
| Thảo luận cấu hình Baseline và Cải tiến A | Gợi ý; nhóm tham khảo thêm một số bài báo về mạng CNN và cân nhắc ResNet18, MobileNetV2,.. | Nhóm chọn cấu hình, kết quả đo thực tế trên SageMaker |
| Hướng dẫn build, push, scan image và đọc kết quả | Hướng dẫn | Nhóm tự thực hiện trên Learner Lab, có ảnh minh chứng |
| Phác thảo sơ đồ pipeline và kiến trúc mô hình | Gợi ý bố cục | Nhóm tự vẽ lại trên draw.io |
| Góp ý cách trình bày báo cáo | Gợi ý | Nhóm chỉnh sửa nội dung |

Mọi Training Job đều chạy thực tế trên AWS Learner Lab. Số liệu trong báo cáo lấy từ log và file `metrics.json` do job tạo ra.
