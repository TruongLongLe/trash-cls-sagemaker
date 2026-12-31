# Báo cáo tuần 4 – Image Classification with Transfer Learning on SageMaker

**Môn học:** Cloud Computing đợt 2 – HK1 2026–2027 · **GVHD:** Huỳnh Xuân Phụng
**Repository:** https://github.com/TruongLongLe/trash-cls-sagemaker
**Minh chứng:** https://github.com/TruongLongLe/trash-cls-sagemaker/tree/main/evidence/week-4
**Video demo:** https://drive.google.com/file/d/1SmYbjJhOQMHYKyyGGQrFHbFt5kBCytw_/view?usp=sharing

## 1. Thông tin nhóm và mục tiêu

| Họ và tên | MSSV | Vai trò tuần 4 |
|---|---|---|
| Lê Trương Long | 24139028 | Chạy phân tích lỗi, quay và hoàn thiện video demo, thí nghiệm tối ưu chi phí, ECR lifecycle policy, chi phí cuối và dọn tài nguyên |
| Ngô Duy Thái | 24139049 | Phân loại nguyên nhân 33 ảnh sai, notebook, README, tài liệu pipeline, kiểm tra repo, tổng hợp báo cáo |

**Mục tiêu tuần 4:** (1) phân tích lỗi: precision/recall từng lớp, xem ít nhất 20 trong 33 ảnh sai, giải thích nguyên nhân; (2) báo cáo tổng kết; (3) video demo không quá 10 phút; (4) liệt kê hash commit. Ngoài ra, theo kế hoạch 4 tuần trong mô tả đề tài, tuần 4 còn có: tối ưu chi phí, dọn tài nguyên và báo cáo chi phí cuối.

**Kết quả:** hoàn thành cả 4 yêu cầu. Nhóm xem đủ 33/33 ảnh sai và xếp vào 6 nhóm nguyên nhân; video 6 phút 42 giây; thí nghiệm cho thấy `ml.c5.large` rẻ hơn khoảng 11% mà độ trễ phía server còn thấp hơn `ml.m5.large`.

## 2. Phân tích lỗi

Script `error_analysis.py` đọc kết quả Batch Transform tuần 3 (300 ảnh test, model Cải tiến A), tính precision/recall, tải 33 ảnh sai từ S3 và đọc xác suất 5 lớp từ các file `.out`. Script chỉ đọc S3, không tạo tài nguyên.

### 2.1. Precision và recall từng lớp

| Lớp | Precision | Recall | F1 |
|---|---|---|---|
| cardboard | 0,9298 | 0,8833 | 0,9060 |
| glass | 0,8525 | 0,8667 | 0,8595 |
| metal | 0,9180 | 0,9333 | **0,9256** |
| paper | 0,8615 | 0,9333 | 0,8960 |
| plastic | 0,8929 | **0,8333** | 0,8621 |
| **Macro** | 0,8909 | 0,8900 | 0,8898 |

Metal nhận dạng tốt nhất. Plastic có recall thấp nhất: cứ 6 ảnh nhựa thì 1 ảnh bị nhận sai. Glass có precision thấp nhất, vì nhiều ảnh nhựa bị nhận nhầm thành thủy tinh.

### 2.2. Các cặp nhầm lẫn

| Thật → Dự đoán | Số ảnh | | Thật → Dự đoán | Số ảnh |
|---|---|---|---|---|
| **cardboard → paper** | **7** | | metal → plastic | 2 |
| **plastic → glass** | **7** | | metal → glass | 2 |
| glass → metal | 4 | | plastic → paper | 2 |
| glass → plastic | 4 | | plastic → metal | 1 |
| paper → cardboard | 4 | | | |

Hai cặp nhầm hai chiều (cardboard ↔ paper: 11 ảnh, plastic ↔ glass: 11 ảnh) chiếm 22/33 lỗi.

### 2.3. Nguyên nhân (xem đủ 33/33 ảnh)

| Nhóm | Nguyên nhân | Số ảnh | Ví dụ |
|---|---|---|---|
| A | **Vật liệu trong suốt:** nhựa và thủy tinh cùng trong suốt, phản sáng, cùng dáng chai | 7 | `plastic95`: chai dầu ăn nhựa màu xanh oliu, giống chai thủy tinh màu |
| B | **Chỉ thấy một phần, chụp quá gần hoặc vật quá nhỏ** | 7 | `plastic294`: chỉ thấy nắp chai; `glass213`: chỉ một vòng miệng chai |
| C | **Bìa carton trông giống giấy:** không thấy lớp gợn sóng, chỉ thấy mặt phẳng hoặc mặt in | 7 | `cardboard190`: hộp sữa chua bằng bìa mỏng in màu |
| D | **Giấy trông giống bìa:** giấy dày, có màu hoặc gấp nếp | 4 | `paper229`: phong bì giấy dày có cửa sổ |
| E | **Nhãn in che vật liệu** | 5 | `metal358`: lon có nhãn giấy phủ kín thân |
| F | **Kim loại biến dạng hoặc chụp góc lạ** | 3 | `metal288`: lon nhôm bị bóp bẹp, màu xanh bóng giống chai thủy tinh xanh |

**Nhận xét:**
- **12/33 ảnh sai có độ tin cậy ≥ 0,90**, trong đó 6 ảnh là chai, lọ trong suốt. Mô hình nhận dạng chủ yếu theo **hình dạng và màu sắc**, chưa phân biệt được chất liệu.
- **24/33 ảnh cũng bị baseline đoán sai**, nên đây phần lớn là ảnh khó thật. So với baseline (sai 62 ảnh), Cải tiến A sửa đúng 38 ảnh nhưng sai thêm 9 ảnh mới.
- Một số ảnh gần như không thể đoán đúng kể cả với người (`glass213`, `plastic150`: vật thể rất nhỏ), cho thấy giới hạn của dữ liệu.
- **Hướng cải thiện:** bổ sung ảnh vật liệu trong suốt và bìa carton ở nhiều góc chụp; dùng ảnh độ phân giải cao hơn 224 px để giữ chi tiết bề mặt; tăng augmentation dạng crop để mô hình quen với ảnh chỉ thấy một phần.

- Code: [scripts/error_analysis.py](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/scripts/error_analysis.py)
- [01 – Chạy phân tích lỗi](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/01_error_analysis_cli.png)
- Biểu đồ: [confusion matrix](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/error-analysis-20261226-190148/fig_confusion_matrix.png) · [precision/recall](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/error-analysis-20261226-190148/fig_per_class_pr.png) · [độ tin cậy](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/error-analysis-20261226-190148/fig_confidence.png) · [lưới 33 ảnh sai](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/error-analysis-20261226-190148/fig_misclassified_grid.png)
- Số liệu gốc: [misclassified.csv](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/error-analysis-20261226-190148/misclassified.csv) (nguyên nhân từng ảnh) · [per_class_metrics.csv](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/error-analysis-20261226-190148/per_class_metrics.csv) · [33 ảnh sai](https://github.com/TruongLongLe/trash-cls-sagemaker/tree/main/evidence/week-4/error-analysis-20261226-190148/misclassified)

## 3. Notebook và tài liệu

- **Notebook** [train_and_evaluate.ipynb](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/notebooks/train_and_evaluate.ipynb): gom toàn bộ quy trình (dữ liệu → training → đánh giá → Batch Transform → endpoint, load test → phân tích lỗi). Mặc định `RUN_AWS = False`: đọc lại kết quả gốc trong `evidence/`, chạy được ở mọi máy có Python; `RUN_AWS = True` gọi đúng các script đã chạy trên Learner Lab.
- **Hướng dẫn chạy lại** [docs/pipeline.md](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/docs/pipeline.md): 8 bước có lệnh cụ thể, từ chuẩn bị dữ liệu đến dọn tài nguyên.
- **README** hoàn chỉnh: kết quả chính, kiến trúc, cấu trúc repo, cách chạy, video.
- **Kiểm tra:** clone repo vào thư mục mới, chạy notebook không lỗi và kiểm tra các link trong README, `pipeline.md`.

## 4. Video demo

Video **6 phút 42 giây**, quay trên Learner Lab ngày 27/12: https://drive.google.com/file/d/1SmYbjJhOQMHYKyyGGQrFHbFt5kBCytw_/view?usp=sharing

| Thời điểm | Nội dung |
|---|---|
| 0:00 | Repo GitHub và sơ đồ kiến trúc |
| 0:35 | Dữ liệu trên S3, mã hóa SSE-KMS bằng khóa `trash-cls-cmk` |
| 1:05 | ECR `trash-train`: image v1, v2 và kết quả scan |
| 1:50 | Training Job Cải tiến A: cấu hình, KMS, network isolation, tag, log `test_acc` |
| 2:40 | Triển khai endpoint `trash-cls-endpoint`, xác nhận SNS, InService |
| 3:25 | Gửi ảnh: `metal10` → metal, `plastic1` → glass (ca sai) |
| 3:55 | Load test, CloudWatch Alarm, email cảnh báo |
| 4:40 | Dọn tài nguyên: không còn endpoint |
| 5:00 | Phân tích lỗi: confusion matrix, precision/recall, lưới ảnh sai, nguyên nhân |

Phần demo trực tiếp chạy thật:

| Mức tải | Lỗi | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|
| 120 ảnh/phút | 0/120 | 72,4 | 78,2 | 87,1 |
| 300 ảnh/phút | 0/300 | 70,0 | 92,5 | 106,0 |

Gửi 20 dữ liệu không phải ảnh → 20 lỗi 400 → alarm `trash-ep-4xx-errors` chuyển In alarm → email cảnh báo.

## 5. Tối ưu chi phí

### 5.1. So sánh `ml.m5.large` và `ml.c5.large`

CPU endpoint chỉ dùng khoảng 29% ở mức 300 ảnh/phút (tuần 3), nên nhóm thử loại máy rẻ hơn. Nhóm dựng endpoint trên `ml.c5.large` và chạy **đúng cấu hình load test của tuần 3** (60 → 120 → 300 ảnh/phút, mỗi mức 3 phút), sau đó xóa ngay.

| | `ml.m5.large` (23/12) | **`ml.c5.large` (27/12)** |
|---|---|---|
| vCPU / RAM | 2 / 8 GiB | 2 / 4 GiB |
| Giá real-time inference (us-east-1) | 0,115 USD/giờ | **khoảng 0,102 USD/giờ** |
| Lỗi | 0 / 1.440 | **0 / 1.440** |
| p95 phía client (60 / 120 / 300 ảnh/phút) | 85,6 / 77,9 / 73,1 ms | 80,2 / 72,1 / 81,6 ms |
| Thời gian model xử lý (CloudWatch), p50 | 58,5–62,0 ms | **53,7–56,1 ms** |
| Thời gian model xử lý (CloudWatch), p95 | 63,2–82,3 ms | **60,7–66,4 ms** |
| CPU cao nhất | khoảng 29% | khoảng 27% |
| RAM dùng | – | khoảng 19% |

**Kết luận:** phía server, c5 xử lý nhanh hơn khoảng 9% và ổn định hơn; phía client hai máy xen kẽ nhau, phần chênh do mạng và CloudShell. Model chỉ cần CPU, chưa dùng tới 1 GB RAM, nên **`ml.c5.large` là lựa chọn phù hợp hơn: rẻ hơn khoảng 11%**.

### 5.2. Các biện pháp tiết kiệm đã áp dụng

- Dùng **Batch Transform** cho 300 ảnh test thay vì để endpoint chạy liên tục.
- Endpoint chỉ bật khi thử nghiệm, **xóa ngay** bằng `teardown.py`.
- Train trên CPU (`ml.m5.xlarge`) với ResNet18 và early stopping; mỗi job 9–13 phút.
- **ECR lifecycle policy**: tự xóa image không tag sau 1 ngày, chỉ giữ tối đa 3 image.

- [02 – Endpoint c5](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/02_deploy_c5.png) · [03 – Load test c5](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/03_loadtest_c5.png) · [04 – Dashboard c5](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/04_dashboard_c5.png) · [05 – Xóa endpoint c5](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/05_teardown_c5.png) · [06 – ECR lifecycle policy](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/06_ecr_lifecycle.png)
- Số liệu gốc c5: [requests.csv](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/loadtest-20261227-085827/requests.csv) · [summary.json](https://github.com/TruongLongLe/trash-cls-sagemaker/blob/main/evidence/week-4/loadtest-20261227-085827/summary.json); số liệu m5: [evidence/week-3/loadtest-20261223-095827](https://github.com/TruongLongLe/trash-cls-sagemaker/tree/main/evidence/week-3/loadtest-20261223-095827)
- Giá tham khảo từ bảng giá AWS SageMaker us-east-1 và trang tổng hợp.

## 6. Chi phí cuối và dọn tài nguyên

| Thời điểm | Ngân sách đã dùng | Tăng thêm | Hoạt động chính |
|---|---|---|---|
| 16/12 (tuần 1–2) | 0,3 USD | 0,3 USD | 2 Training Job, build/push image |
| 24/12 (tuần 3) | 0,6 USD | 0,3 USD | Batch Transform, endpoint 30 phút, load test |
| 27/12 (tuần 4) | 0,7 USD | 0,1 USD | Endpoint quay video, endpoint c5 |
| 29/12 | 0,8 USD | 0,1 USD | Phần còn lại của 2 endpoint ngày 27/12 (số liệu Learner Lab cập nhật chậm), lưu trữ |
| **31/12 (cuối dự án)** | **0,9 USD / 50 USD** | 0,1 USD | Không chạy endpoint hay job nào từ 27/12; phí lưu trữ S3, ECR, khóa KMS và phần cập nhật chậm |

**Dọn tài nguyên:**
- Đã xóa: mọi endpoint, endpoint config, model SageMaker, alarm, dashboard, SNS topic.
- Giữ lại: bucket S3 (dữ liệu, model, kết quả), ECR `trash-train` (v1, v2) và khóa KMS. Ba tài nguyên này không tính tiền theo giờ; khoản đáng kể nhất là khóa KMS. Sau khi kết thúc học phần, nhóm xóa image, làm rỗng và xóa bucket, rồi lên lịch xóa khóa KMS.

## 7. Tổng kết dự án

| Yêu cầu của đề | Kết quả | Tuần |
|---|---|---|
| Transfer learning trên CPU, ≤ 2.000 ảnh trên S3 | ResNet18, 2.000 ảnh TrashNet; test accuracy 0,7933 → **0,8900** | 2 |
| Notebook, model artifact | `train_and_evaluate.ipynb`; `model.tar.gz` trên S3, mã hóa KMS | 2, 4 |
| Batch Transform / Endpoint | Batch Transform 300 ảnh (trùng 300/300 nhãn); endpoint `ml.m5.large` | 3 |
| Accuracy, confusion matrix | Có, cho cả 2 cấu hình và cho Batch Transform | 2, 3 |
| **Nâng cao 1:** pipeline container trên ECR | Một image cho train và serve, scan on push, tài liệu `pipeline.md` | 2, 3, 4 |
| **Nâng cao 2:** alarm và load test | 3 alarm + SNS (đã thử thực tế); 300 ảnh/phút, p95 73,1 ms, 0 lỗi | 3 |
| **Nâng cao 3:** KMS và least privilege | Khóa KMS riêng cho dữ liệu, model, ổ đĩa; rà soát LabRole, policy đề xuất 17 action | 1, 3 |
| **Nâng cao 4:** phân tích lỗi | Precision/recall, confusion matrix, 33/33 ảnh sai có nguyên nhân | 4 |
| Tối ưu chi phí, dọn tài nguyên | Thí nghiệm c5 (rẻ hơn khoảng 11%), ECR lifecycle, teardown sau mỗi buổi | 4 |
| Video demo ≤ 10 phút | 6 phút 42 giây | 4 |

**Hạn chế:**
- Learner Lab không cho tạo role và chặn đọc 3 policy chính của LabRole, nên policy least privilege mới dừng ở mức đề xuất và kiểm chứng bằng Policy Simulator.
- Bộ dữ liệu nhỏ (2.000 ảnh, ảnh 224 px), chưa đủ đa dạng cho vật liệu trong suốt và bìa carton.
- Image v2 còn 2 lỗ hổng CRITICAL của perl chưa có bản vá trên Debian 13 (ứng dụng không dùng perl).

## 8. Worklog và sử dụng AI

### 8.1. Worklog tuần 4

| Ngày | Thành viên | Công việc | Số giờ |
|---|---|---|---|
| 27/12 | Lê Trương Long | Chạy `error_analysis.py` trên CloudShell (xử lý lỗi cài matplotlib), đẩy script và kết quả lên git | 0,5 |
| 27/12 | Lê Trương Long | Cập nhật tiến độ tuần 3 trong README | 0,25 |
| 27/12 | Lê Trương Long | Chuẩn bị và quay demo: kiểm tra kết quả scan ECR, tìm log training trên CloudWatch, quay lại các đoạn lỗi | 1,5 |
| 27/12 | Lê Trương Long | Chuẩn bị và quay demo: chuẩn bị tab và lệnh, dựng endpoint, gửi ảnh, load test, thử alarm và SNS, teardown, quay lại sau lần lỗi; quay cảnh phân tích lỗi | 2,5 |
| 27/12 | Lê Trương Long | Kiểm tra và hoàn thiện video demo | 0,75 |
| 27/12 | Lê Trương Long | Thí nghiệm tối ưu chi phí: endpoint `ml.c5.large`, load test, so sánh với m5; đặt ECR lifecycle policy | 0,75 |
| 29/12 | Lê Trương Long | Kiểm tra chi phí cuối, rà soát tài nguyên còn lại | 0,5 |
| 31/12 | Lê Trương Long | Viết báo cáo phần video, tối ưu chi phí, chi phí cuối, dọn tài nguyên | 2 |
| 27/12 | Ngô Duy Thái | Xem 33 ảnh sai, kiểm tra phân nhóm nguyên nhân, đẩy `misclassified.csv`; thêm notebook, chạy lại trên máy cá nhân; thêm `.gitignore` | 2,5 |
| 28/12 | Ngô Duy Thái | Hoàn thiện README: kết quả chính, cấu trúc repo, cách chạy, video | 1 |
| 28/12 | Ngô Duy Thái | Viết `docs/pipeline.md`: hướng dẫn chạy lại toàn bộ pipeline | 2 |
| 29/12 | Ngô Duy Thái | Clone repo vào thư mục mới, chạy notebook, kiểm tra các link | 0,5 |
| 31/12 | Ngô Duy Thái | Viết báo cáo tuần 4 và tổng kết dự án, ghép phần của thành viên | 3 |
| 31/12 | Ngô Duy Thái | Tổng hợp danh sách hash commit, worklog, phần sử dụng AI | 1,5 |

| Thành viên | Tổng số giờ tuần 4 |
|---|---|
| Lê Trương Long | 8,75 |
| Ngô Duy Thái | 10,5 |

### 8.2. Commit tuần 4

| Hash | Người | Thời gian | Nội dung |
|---|---|---|---|
| [`0a4194a`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/0a4194aad0dfa455c1f0d024f2152afb0778de99) | Long | 27/12 01:55 | Thêm `error_analysis.py` |
| [`13af8f5`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/13af8f50da59d9c317a4eed42ea5da0965639b4f) | Long | 27/12 02:07 | Kết quả phân tích lỗi: biểu đồ, 33 ảnh sai |
| [`938f324`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/938f324f0d977eacb07bb0d4d3ab104e47bb5c61) | Thái | 27/12 10:25 | Thêm notebook `train_and_evaluate.ipynb` |
| [`2251ecc`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/2251ecce0b821495a810538e2ca169219f51875f) | Thái | 27/12 11:06 | Nguyên nhân 33 ảnh sai (`misclassified.csv`) |
| [`0299692`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/02996923572f28ed19a2fd569390a42ab790a0c8) | Thái | 27/12 11:14 | Chạy lại notebook trên máy cá nhân, thêm `.gitignore` |
| [`5758d47`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/5758d47cf4d313c276928324698d71b4f015c4f3) | Long | 27/12 12:35 | Cập nhật tiến độ tuần 3 trong README |
| [`e99c15e`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/e99c15ed56e06d2323c105bf15fdae6d51e917a7) | Long | 27/12 17:08 | Minh chứng tối ưu chi phí (c5, ECR lifecycle) |
| [`309dfd2`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/309dfd2c42a30532952a3417ff5578d858096c05) | Long | 27/12 17:24 | Thay thư mục load test đẩy nhầm bằng số liệu c5 (kèm 2 commit xóa `8ba8ae8`, `02ee3da`) |
| [`e943d74`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/e943d74675ef2bc14eddbe62dae4aec76bb83452) | Thái | 28/12 12:03 | Hoàn thiện README |
| [`3879561`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/38795618a635cdbe1c49652d00d4aab40ae45745) | Thái | 28/12 12:04 | Thêm `docs/pipeline.md` |
| [`0776a67`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/0776a67dd893a064f0258d312f939b6a9604aedd) | Thái | 31/12 20:52 | Thêm `docs/week4.md` |
| [`6063efb`](https://github.com/TruongLongLe/trash-cls-sagemaker/commit/6063efb1d4f08ab27ba9f4db9e9f245fbfef2456) | Long | 31/12 21:39 | Cập nhật chi phí cuối 0,9 USD trong README |

Toàn bộ commit tuần 4: https://github.com/TruongLongLe/trash-cls-sagemaker/commits/main/?since=2026-12-26&until=2027-01-01

### 8.3. Phần có sử dụng AI

Nhóm sử dụng Claude (Anthropic) làm công cụ hỗ trợ:

| Nội dung | Mức độ | Nhóm kiểm chứng |
|---|---|---|
| `error_analysis.py`, notebook, README, `pipeline.md` | AI viết bản đầu, nhóm đọc hiểu, chỉnh sửa | Chạy script trên CloudShell; chạy notebook trên máy cá nhân và trong bản clone mới; kiểm tra các link |
| Phân loại nguyên nhân 33 ảnh sai | AI đề xuất nhóm nguyên nhân | Xem từng ảnh và xác nhận cách phân nhóm |
| Gợi ý nội dung trình bày video, các lệnh demo và kiểm tra video demo | AI gợi ý | Tự demo lại trên Learner Lab |
| Thiết kế thí nghiệm c5, tra giá máy, nháp báo cáo | AI gợi ý, viết nháp | Nhóm chạy thật, số liệu lấy từ file gốc trong `evidence/week-4/` |
