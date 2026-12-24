# Báo cáo tuần 3 – Image Classification with Transfer Learning on SageMaker

**Môn học:** Cloud Computing đợt 2 – HK1 2026–2027 · **GVHD:** Huỳnh Xuân Phụng
**Repository:** https://github.com/TruongLongLe/trash-cls-sagemaker
**Minh chứng:** https://github.com/TruongLongLe/trash-cls-sagemaker/tree/main/evidence/week-3

## 1. Thông tin nhóm và mục tiêu

### 1.1. Thành viên và vai trò

| Họ và tên | MSSV | Vai trò tuần 3 |
|---|---|---|
| Lê Trương Long | 24139028 | Build, test, push và scan image v2; chạy Batch Transform, Endpoint, load test, CloudWatch Alarm, dọn tài nguyên; chạy rà soát LabRole; chụp minh chứng; tổng hợp báo cáo |
| Ngô Duy Thái | 24139049 | Viết phần serving (`serve.py`, `entrypoint.py`, Dockerfile v2); viết script triển khai, load test, dọn dẹp; viết script rà soát LabRole và policy đề xuất; phân tích kết quả rà soát |

### 1.2. Mục tiêu tuần 3

Theo yêu cầu của thầy: (1) image v2 có serving, giảm lỗ hổng HIGH; (2) Batch Transform 300 ảnh; (3) Endpoint; (4) load test ≥ 100 ảnh/phút, đo p95; (5) CloudWatch Alarm; (6) rà soát LabRole theo least privilege.

**Kết quả:** hoàn thành cả 6 mục tiêu. HIGH giảm từ 16 xuống 5; Batch Transform trùng 300/300 ảnh với tuần 2; p95 = **73,1 ms** ở 300 ảnh/phút; alarm gửi email thành công.

## 2. Image v2: thêm serving và giảm lỗ hổng

### 2.1. Thay đổi so với v1

Image v1 chỉ có chế độ train. Image v2 thêm chế độ `serve`: gunicorn chạy Flask app `serve.py` trên cổng 8080, có `GET /ping` và `POST /invocations` (nhận JPEG, trả nhãn và xác suất 5 lớp; ảnh hỏng trả lỗi 400). Dockerfile thêm `apt-get upgrade -y` để cập nhật gói hệ thống.

Chạy thử trên CloudShell, ảnh `metal10.jpg` cho kết quả `metal` 0,5265, giống hệt tuần 2.

- Code: [src/serve.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/src/serve.py) · [src/entrypoint.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/src/entrypoint.py) · [docker/Dockerfile](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/docker/Dockerfile)
- [01 – Build image v2](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/01_docker_build_v2.png) · [docker_build_v2.log](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/docker_build_v2.log)
- [02 – Test serving trên CloudShell](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/02_local_serve_test.png)
- [03 – Push v2 lên ECR](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/03_ecr_push_v2.png) · [docker_push_v2.log](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/docker_push_v2.log)

### 2.2. Kết quả scan

| Image (ngày scan) | CRITICAL | HIGH | MEDIUM | LOW |
|---|---|---|---|---|
| v1 (12/12, báo cáo tuần 2) | 0 | 16 | 11 | 3 |
| v1 (quét lại 22/12) | 2 | 17 | 15 | 3 |
| **v2 (22/12)** | **2** | **5** | **6** | **0** |

So với v1 quét cùng ngày, v2 giảm HIGH từ 17 xuống 5; các lỗi openssl và glibc đã được vá hết.

2 CRITICAL là lỗ hổng perl mới công bố sau 12/12: quét lại v1 cũng thấy, nên không phải do v2. Các lỗi còn lại nằm ở perl và util-linux, chưa có bản vá. Ứng dụng không dùng 2 gói này và endpoint chạy network isolation, nên nhóm chấp nhận rủi ro và sẽ build lại khi có bản vá.

- [04 – So sánh scan v1 và v2](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/04_ecr_scan_compare.png) · [05 – Chi tiết lỗ hổng v2](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/05_ecr_scan_v2_details.png) · [06 – Quét lại v1](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/06_ecr_rescan_v1.png) · [ecr_scan_v2.json](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/ecr_scan_v2.json)

## 3. Batch Transform trên 300 ảnh test

Job `trash-bt-v2-20261222-083822` chạy trên `ml.m5.large`, đọc `dataset/test/`, ghi kết quả vào `batch/`, mã hóa đầu ra bằng KMS, mất 64 s.

**Kết quả:** 267/300 ảnh đúng, **accuracy 0,8900**, **300/300 ảnh cùng nhãn với tuần 2**. Phần serving của v2 cho kết quả giống hệt lúc đánh giá sau training.

| Thực tế \ Dự đoán | cardboard | glass | metal | paper | plastic |
|---|---|---|---|---|---|
| cardboard | **53** | 0 | 0 | 7 | 0 |
| glass | 0 | **52** | 4 | 0 | 4 |
| metal | 0 | 2 | **56** | 0 | 2 |
| paper | 4 | 0 | 0 | **56** | 0 |
| plastic | 0 | 7 | 1 | 2 | **50** |

- Code: [scripts/batch_transform.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/scripts/batch_transform.py)
- [07 – Chạy Batch Transform](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/07_batch_transform_cli.png) · [08 – Job trên Console](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/08_batch_transform_console.png) · [09 – Kết quả trên S3](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/09_batch_output_s3.png)
- Số liệu gốc: [batch_predictions.csv](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/trash-bt-v2-20261222-083822/batch_predictions.csv) · [summary.json](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/trash-bt-v2-20261222-083822/summary.json)

## 4. Endpoint real-time

Endpoint `trash-cls-endpoint` chạy model Cải tiến A trên `ml.m5.large`, có KMS, network isolation và tag Project/Owner. Endpoint InService sau 150 s; smoke test 5 ảnh trùng khớp tuần 2. Endpoint chỉ chạy khoảng 30 phút rồi bị xóa.

- Code: [scripts/deploy.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/scripts/deploy.py)
- [10 – Triển khai và smoke test](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/10_deploy_endpoint.png) · [11 – Endpoint trên Console](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/11_endpoint_console.png) · [endpoint-20261223-095045.json](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/endpoint-20261223-095045.json)

## 5. Load test và độ trễ p95

Gửi ảnh test ngẫu nhiên theo lịch cố định, 3 mức tải, mỗi mức 3 phút:

| Mức tải (ảnh/phút) | Đã gửi | Lỗi | Đạt được | p50 (ms) | **p95 (ms)** | p99 (ms) | Max (ms) |
|---|---|---|---|---|---|---|---|
| 60 | 180 | 0 | 60,3 | 70,8 | **85,6** | 100,1 | 123,6 |
| 120 | 360 | 0 | 120,3 | 69,5 | **77,9** | 104,5 | 131,3 |
| 300 | 900 | 0 | 300,2 | 66,7 | **73,1** | 99,8 | 150,8 |

Cả 1.440 request đều thành công. Ở 300 ảnh/phút (gấp 3 yêu cầu), p95 vẫn dưới 90 ms. Phía server, p95 trên CloudWatch là 63–82 ms; CPU tối đa khoảng 29%, một máy vẫn dư tải.

- Code: [scripts/load_test.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/scripts/load_test.py)
- [12 – Kết quả load test](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/12_load_test_result.png) · [13 – Dashboard CloudWatch](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/13_dashboard.png)
- Số liệu gốc: [requests.csv](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/loadtest-20261223-095827/requests.csv) (1.440 dòng) · [summary.json](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/loadtest-20261223-095827/summary.json)

## 6. CloudWatch Alarm và SNS

SNS topic `trash-cls-alerts` gửi email đến hộp thư sinh viên. Có 3 alarm, chu kỳ 1 phút:

| Alarm | Metric | Ngưỡng |
|---|---|---|
| `trash-ep-4xx-errors` | `Invocation4XXErrors` (Sum) | ≥ 5 lỗi trong 1 phút |
| `trash-ep-5xx-errors` | `Invocation5XXErrors` (Sum) | ≥ 1 lỗi trong 1 phút |
| `trash-ep-latency-p95` | `ModelLatency` (p95) | > 500 ms trong 3 phút liên tiếp |

**Thử alarm:** gửi 20 dữ liệu không phải ảnh, endpoint trả 20 lỗi 400. Alarm 4xx chuyển sang **In alarm** lúc 10:20 UTC, email cảnh báo đến lúc 17:20 giờ Việt Nam.

- [14a – Gửi 20 ảnh hỏng](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/14a_send_bad_images.png) · [14b – Alarm In alarm](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/14b_alarm_in_alarm.png) · [15 – Email cảnh báo](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/15_alarm_email.png)

## 7. Rà soát LabRole theo least privilege

Learner Lab không cho tạo hay sửa role, nên phần này là **đánh giá và đề xuất**. Script `iam_review.py` chỉ đọc, không thay đổi tài nguyên.

**Quyền hiện tại của LabRole:**
- Gắn 7 policy. 3 policy chính `VocLabPolicy1/2/3` **bị Learner Lab chặn đọc**, nên nhóm không xem được toàn bộ quyền của role đang dùng.
- Chỉ 4 policy đọc được đã có 103 action trên 11 dịch vụ (ec2, eks, ssm…) mà pipeline không dùng.
- Trust policy cho **52 dịch vụ** assume role, trong khi chỉ cần SageMaker.
- Key policy KMS hợp lý: LabRole chỉ được dùng khóa, quản trị khóa thuộc `voclabs`.

**Quyền thực tế đã dùng:** CloudTrail 14 ngày ghi nhận LabRole dùng 9 action (nhiều nhất `kms:Decrypt` 154 lần). CloudTrail không ghi data event như đọc/ghi S3 hay ghi log, nên nhóm bổ sung 8 action theo chức năng pipeline.

**Policy đề xuất** (`docs/least_privilege_policy.json`): **17 action trên 5 dịch vụ**, chỉ cho phép đọc `dataset/`, `models/`; ghi `models/`, `batch/`; dùng khóa `trash-cls-cmk`; kéo image `trash-train`; ghi log `/aws/sagemaker/*`. Đối chiếu lại CloudTrail: không còn action nào bị thiếu.

**Kiểm chứng bằng Policy Simulator**:

| Thao tác | LabRole | Đề xuất |
|---|---|---|
| Đọc dữ liệu, ghi model, giải mã bằng khóa nhóm, kéo image | cho phép | cho phép |
| Ghi đè dữ liệu train, xóa model, đọc bucket khác | cho phép | **chặn** |
| Giải mã bằng khóa khác, xóa khóa KMS | cho phép | **chặn** |
| Đẩy image mới, tạo máy EC2 | cho phép | **chặn** |
| Tạo IAM user | chặn | chặn |

Policy đề xuất vẫn đủ cho pipeline nhưng chặn 7 thao tác thừa. Ở môi trường thật, nhóm đề xuất tạo role riêng chỉ cho SageMaker assume và gắn policy này.

- Code: [scripts/iam_review.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/scripts/iam_review.py) · [docs/least_privilege_policy.json](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/docs/least_privilege_policy.json)
- [17 – Kết quả rà soát](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/17_iam_review.png) · [18 – Policy của LabRole](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/18_labrole_console.png) · [19 – Key policy KMS](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/19_kms_key_policy.png)
- Số liệu gốc: [report.md](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/iam-review-20261224-044410/report.md) · [cloudtrail_labrole_actions.csv](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/iam-review-20261224-044410/cloudtrail_labrole_actions.csv) · [policy_simulation.json](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/iam-review-20261224-044410/policy_simulation.json)

## 8. Dọn tài nguyên và chi phí

Script `teardown.py` đã xóa endpoint, config, model, alarm và dashboard; kiểm tra lại không còn endpoint nào. Cuối mỗi buổi đều End Lab.

Ngân sách đã dùng tăng từ **0,3 USD** (16/12) lên **0,6 USD / 50 USD** (24/12).

- Code: [scripts/teardown.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/scripts/teardown.py)
- [16 – Dọn tài nguyên](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-3/16_teardown.png)

## 9. Kế hoạch tuần 4

- Phân tích lỗi: precision/recall từng lớp, xem ít nhất 20 trong 33 ảnh sai.
- Notebook `train_and_evaluate.ipynb`, báo cáo tổng kết, video demo ≤ 10 phút.

## 10. Worklog và sử dụng AI

### 10.1. Worklog tuần 3

| Ngày | Thành viên | Công việc | Số giờ |
|---|---|---|---|
| 22/12 | Lê Trương Long | Build image v2, chạy thử serving trên CloudShell, push lên ECR | 1,5 |
| 22/12 | Lê Trương Long | Đọc kết quả scan, quét lại v1 để so sánh, thử thêm một phương án image nền khác (kết quả kém hơn nên không dùng) | 1,5 |
| 22/12 | Lê Trương Long | Chạy Batch Transform 300 ảnh, đối chiếu với tuần 2 | 1 |
| 23/12 | Lê Trương Long | Triển khai endpoint, load test, thử alarm và SNS, dọn tài nguyên | 2 |
| 23/12 | Lê Trương Long | Sắp xếp và đẩy minh chứng image v2, Batch Transform, endpoint lên GitHub | 1 |
| 24/12 | Lê Trương Long | Chạy rà soát LabRole, chụp minh chứng IAM và KMS | 0,5 |
| 24/12 | Lê Trương Long | Viết báo cáo phần image v2, Batch Transform, endpoint, load test, alarm | 2,5 |
| 22/12 | Ngô Duy Thái | Tìm hiểu serving trên SageMaker; viết `serve.py`, `entrypoint.py`, Dockerfile v2 | 2 |
| 23/12 | Ngô Duy Thái | Viết `deploy.py`, `load_test.py`, `teardown.py`; tìm hiểu CloudWatch Alarm và SNS | 1,5 |
| 23/12 | Ngô Duy Thái | Tìm hiểu IAM, CloudTrail; viết `iam_review.py` và policy đề xuất | 1,5 |
| 24/12 | Ngô Duy Thái | Phân tích kết quả rà soát LabRole, đẩy minh chứng lên GitHub | 1,5 |
| 24/12 | Ngô Duy Thái | Viết báo cáo phần LabRole/KMS, chi phí, kế hoạch tuần 4 | 2 |
| 24/12 | Ngô Duy Thái | Tổng hợp worklog, danh sách commit, phần sử dụng AI | 0,5 |

| Thành viên | Tổng số giờ tuần 3 |
|---|---|
| Lê Trương Long | 10 |
| Ngô Duy Thái | 9 |

### 10.2. Phần có sử dụng AI

Nhóm sử dụng Claude (Anthropic) làm công cụ hỗ trợ:

| Nội dung | Mức độ | Nhóm kiểm chứng |
|---|---|---|
| Các script tuần 3 (serving, Batch Transform, deploy, load test, teardown, rà soát IAM) và policy đề xuất | Viết bản đầu, nhóm đọc hiểu, chỉnh sửa | Chạy thực tế trên Learner Lab, đối chiếu với tuần 2 và CloudWatch |
| Giải thích kết quả scan, góp ý trình bày | Hướng dẫn, gợi ý | Nhóm tự thực hiện, có ảnh minh chứng |