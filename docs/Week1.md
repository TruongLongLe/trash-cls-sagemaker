# Báo cáo tuần 1 – Image Classification with Transfer Learning on SageMaker

**Môn học:** Cloud Computing đợt 2 – HK1 2026–2027 · **GVHD:** Huỳnh Xuân Phụng
**Repository:** https://github.com/TruongLongLe/trash-cls-sagemaker
**Minh chứng:** https://github.com/TruongLongLe/trash-cls-sagemaker/tree/main/evidence/week-1

## 1. Thông tin nhóm và mục tiêu

### 1.1. Thành viên và vai trò

| Họ và tên | MSSV | Vai trò |
|---|---|---|
| Lê Trương Long | 24139028 | Quản lý tài khoản AWS chính; triển khai hạ tầng (KMS, S3, ECR, tag), chụp minh chứng |
| Ngô Duy Thái | 24139049 | Tìm hiểu dịch vụ, thiết kế kiến trúc và vẽ sơ đồ, quản lý repo GitHub, tổng hợp báo cáo |


### 1.2. Mục tiêu tuần 1

- Tìm hiểu các dịch vụ AWS sử dụng trong đề tài và giới hạn của môi trường Learner Lab.
- Chọn bộ dữ liệu và thiết kế kiến trúc tổng thể cho cả 4 yêu cầu nâng cao.
- Vẽ sơ đồ kiến trúc hệ thống.
- Thiết lập nền tảng: kiểm tra LabRole và VPC, tạo khóa KMS, S3 bucket, ECR repository.
- Gắn tag `Project` và `Owner` cho mọi tài nguyên.

## 2. Tìm hiểu các dịch vụ AWS sử dụng

**2.1. Amazon SageMaker AI** – Dịch vụ học máy được quản lý bởi AWS, hỗ trợ xây dựng, huấn luyện và triển khai mô hình mà không cần tự quản lý hạ tầng tính toán. Nhóm dùng SageMaker để huấn luyện mô hình phân loại ảnh bằng Transfer Learning trên CPU instance, triển khai Endpoint và Batch Transform để dự đoán, kiểm thử hiệu năng.

**2.2. Amazon S3** – Dịch vụ lưu trữ đối tượng, hỗ trợ mở rộng, quản lý quyền truy cập và mã hóa dữ liệu. Nhóm dùng một bucket chứa ảnh đã chia train/val/test (tối đa 2.000 ảnh), file mô hình `model.tar.gz` và kết quả đánh giá.

**2.3. Amazon ECR** – Dịch vụ lưu trữ và quản lý container image. Nhóm đóng gói script huấn luyện cùng PyTorch thành image, đẩy lên repository `trash-train` để SageMaker chạy Training Job. Theo Readme của Learner Lab, LabRole chỉ có quyền đọc ECR, nên nhóm đẩy image bằng CloudShell.

**2.4. AWS KMS** – Dịch vụ tạo và quản lý khóa mã hóa. Nhóm tạo một customer-managed key để mã hóa dữ liệu ảnh, file mô hình trên S3 và Docker image trên ECR.

**2.5. Amazon CloudWatch** – Dịch vụ giám sát qua metric, log và cảnh báo. Nhóm dùng để xem log huấn luyện, theo dõi số request, độ trễ, lỗi của Endpoint và tạo alarm khi Endpoint trả về lỗi.

**2.6. AWS IAM** – Dịch vụ quản lý danh tính và phân quyền. Learner Lab không cho tạo user hay role mới, nên nhóm dùng `LabRole` có sẵn để SageMaker truy cập S3, ECR, KMS và CloudWatch. Nhóm sẽ rà soát quyền của LabRole theo nguyên tắc đặc quyền tối thiểu.

**2.7. Amazon VPC** – Dịch vụ cung cấp mạng ảo riêng, quản lý IP, subnet, route table và security group. Nhóm dùng VPC mặc định ở us-east-1, không tạo thêm VPC hay NAT Gateway để tránh tốn ngân sách.

## 3. Thiết kế kiến trúc

### 3.1. Sơ đồ kiến trúc tổng thể

![Sơ đồ kiến trúc](https://raw.githubusercontent.com/TruongLongLe/trash-cls-sagemaker/main/evidence/week-1/architecture.png)

File gốc: [`architecture.drawio`](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-1/architecture.drawio)

### 3.2. Mô tả các luồng

- **Luồng dữ liệu:** Nhóm dùng bộ dữ liệu TrashNet (ảnh rác thải chụp trên nền trắng), chọn 5 lớp vật liệu tái chế: glass, paper, cardboard, plastic, metal, bỏ lớp trash vì quá ít ảnh. Mỗi lớp lấy ngẫu nhiên 400 ảnh, tổng 2.000 ảnh, chia 70/15/15 cho train/validation/test. Ảnh được tải lên `dataset/` của S3 bucket qua CloudShell. Bucket chặn truy cập công khai và tự động mã hóa bằng khóa KMS `trash-cls-cmk`.
- **Luồng huấn luyện:** `train.py` và Dockerfile lưu trên GitHub, được build thành image trên CloudShell và đẩy lên ECR `trash-train`. Từ Notebook, nhóm khởi chạy Training Job trên `ml.m5.xlarge`. Training Job kéo image từ ECR, đọc ảnh trong `dataset/`, huấn luyện ResNet18 bằng transfer learning và lưu `model.tar.gz` vào `models/`.
- **Luồng suy luận và đánh giá:**
  - *Batch Transform* dự đoán toàn bộ tập test, ghi kết quả vào `batch/`. Notebook tính accuracy, precision, recall từng lớp, vẽ confusion matrix và phân tích ít nhất 20 ảnh dự đoán sai, lưu vào `reports/`.
  - *Endpoint* (`ml.c5.large`) nhận từng ảnh và trả kết quả. Script load test gửi ít nhất 100 ảnh/phút để đo độ trễ p95.
- **Luồng giám sát:** Log của Training Job và Endpoint ghi vào CloudWatch Logs. Endpoint gửi metric độ trễ, lỗi 4XX/5XX về CloudWatch Metrics. CloudWatch Alarm cảnh báo khi Endpoint có lỗi 5XX.
- **Bảo mật, phân quyền và quản lý tài nguyên:**
  - *Mã hóa:* khóa KMS `trash-cls-cmk` mã hóa dữ liệu trên S3, image trên ECR, file mô hình và ổ đĩa SageMaker.
  - *Phân quyền:* mọi thành phần SageMaker dùng `LabRole` để truy cập S3, ECR, KMS và CloudWatch.
  - *Quản lý:* mọi tài nguyên gắn tag `Project` và `Owner`. Ngân sách Learner Lab được theo dõi cho toàn tài khoản.

## 4. Thiết lập nền tảng

### 4.1. Kiểm tra môi trường: LabRole và VPC mặc định

Nhóm dùng `LabRole` làm execution role cho SageMaker. Role có quyền đọc ECR (`AmazonEC2ContainerRegistryReadOnly`), và `sagemaker.amazonaws.com` nằm trong trust policy. Tài khoản có sẵn VPC mặc định (`172.31.0.0/16`), nhóm dùng luôn, không tạo thêm.

- [01 – Các policy của LabRole](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-1/01_iam_labrole_permissions.png)
- [02 – SageMaker trong trust policy của LabRole](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-1/02_iam_labrole_trust.png)
- [03 – VPC mặc định](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-1/03_vpc_default.png)

### 4.2. Tạo khóa mã hóa KMS

Nhóm tạo khóa `trash-cls-cmk` (Symmetric, Encrypt and decrypt) và bật tự động xoay vòng khóa. `LabRole` được thêm vào key users để SageMaker dùng được khóa khi đọc, ghi dữ liệu đã mã hóa.

- [04 – Khóa KMS trash-cls-cmk](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-1/04_kms_key.png)

### 4.3. Tạo S3 bucket

Bucket `trash-cls-026262619349` chặn toàn bộ truy cập công khai, bật versioning, mã hóa mặc định SSE-KMS bằng `trash-cls-cmk`, gồm 4 thư mục: `dataset/`, `models/`, `batch/`, `reports/`.

- [05 – S3 bucket và các thư mục](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-1/05_s3_bucket.png)

### 4.4. Tạo ECR repository

Private repository `trash-train` lưu Docker image huấn luyện, mã hóa bằng khóa KMS, bật scan on push. Repository chưa có image, sẽ dùng ở tuần 2.

- [06 – ECR repository trash-train](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-1/06_ecr_repo.png)

### 4.5. Kiểm tra tag

Learner Lab không cấp quyền dùng Resource Explorer (thay cho Tag Editor), nên nhóm kiểm tra tag bằng AWS CLI trên CloudShell. Kết quả lọc theo `Project = trash-cls-sagemaker` trả về đủ 3 tài nguyên: KMS key, S3 bucket, ECR repository.

```bash
aws resourcegroupstaggingapi get-resources --region us-east-1 \
  --tag-filters Key=Project,Values=trash-cls-sagemaker \
  --query 'ResourceTagMappingList[].ResourceARN' --output table
```

- [07 – Kết quả kiểm tra tag bằng CloudShell](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-1/07_tag_check.png)

## 5. Kế hoạch 4 tuần

| Tuần | Công việc chính | Trạng thái |
|---|---|---|
| 1 | Tìm hiểu dịch vụ, thiết kế kiến trúc, sơ đồ, KMS/S3/ECR, tag | Hoàn thành |
| 2 | Chuẩn bị TrashNet trên S3; viết `train.py`, Dockerfile, đẩy image lên ECR; chạy Training Job; thử Endpoint và Batch Transform | Chưa bắt đầu |
| 3 | Tích hợp end-to-end; CloudWatch Alarm; load test ≥ 100 ảnh/phút, đo p95; rà soát least-privilege LabRole; tự động hóa bằng script | Chưa bắt đầu |
| 4 | Đánh giá mô hình, phân tích ≥ 20 ảnh sai; tối ưu chi phí, dọn tài nguyên; báo cáo cuối và video demo | Chưa bắt đầu |

## 6. Worklog và sử dụng AI

### 6.1. Worklog tuần 1

| Ngày | Thành viên | Công việc | Số giờ |
|---|---|---|---|
| 10/12 | Ngô Duy Thái | Đọc tài liệu Learner Lab, Readme; tìm hiểu SageMaker, S3, ECR, KMS, CloudWatch | 3 |
| 11/12 | Ngô Duy Thái | Thiết kế kiến trúc, vẽ sơ đồ trên draw.io, chỉnh sửa theo góp ý | 3 |
| 10/12 | Ngô Duy Thái | Tìm và so sánh một số bộ dữ liệu, tạo repo GitHub | 1 |
| 11/12 | Ngô Duy Thái | Viết mục 2, 3 và tổng hợp báo cáo | 2 |
| 10/12 | Lê Trương Long | Tìm hiểu giới hạn Learner Lab, IAM, LabRole | 2 |
| 11/12 | Lê Trương Long | Kiểm tra LabRole, VPC; tạo KMS key, bật rotation; chụp minh chứng | 2 |
| 11/12 | Lê Trương Long | Tạo S3 bucket, ECR repo; kiểm tra tag bằng CLI | 2 |
| 11/12 | Lê Trương Long | Viết mục 1, 4, 5, 6; kiểm tra chi phí, dọn dẹp tài nguyên | 2 |

| Thành viên | Tổng số giờ tuần 1 |
|---|---|
| Ngô Duy Thái | 9 |
| Lê Trương Long | 8 |

**Commit minh chứng:**
- Sơ đồ kiến trúc và minh chứng tuần 1: https://github.com/TruongLongLe/trash-cls-sagemaker/commit/fa3c467af68350797d9f36e42f210a8dce596d9a
- Cập nhật README tuần 1: https://github.com/TruongLongLe/trash-cls-sagemaker/commit/49cf52fa3d6ff4d75613e030978e2f06a11cb75f

### 6.2. Phần có sử dụng AI

Nhóm sử dụng Claude (Anthropic) làm công cụ hỗ trợ:

| Nội dung | Mức độ | Nhóm kiểm chứng |
|---|---|---|
| Gợi ý nội dung mục 2 và 3.2 | Gợi ý, nhóm chỉnh sửa lại | Đối chiếu tài liệu AWS và Readme Learner Lab |
| Phác thảo sơ đồ kiến trúc, góp ý chỉnh sửa | Gợi ý bố cục | Nhóm tự vẽ lại trên draw.io |
| Hướng dẫn thao tác Console và lệnh CLI kiểm tra tag | Hướng dẫn một số lưu ý khi thực hiện | Nhóm tự thực hiện trên Learner Lab, có ảnh minh chứng |
| So sánh và chọn bộ dữ liệu | Gợi ý | Nhóm đọc thông tin dataset và tự quyết định |