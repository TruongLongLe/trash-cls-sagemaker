# Image Classification with Transfer Learning on SageMaker

Phân loại rác tái chế (TrashNet, 5 lớp) bằng transfer learning (ResNet18, chạy trên CPU) trên Amazon SageMaker – AWS Academy Learner Lab, region us-east-1.

**Môn học:** Cloud Computing đợt 2 – HK1 2026–2027 · **GVHD:** Huỳnh Xuân Phụng

| Thành viên | MSSV | Vai trò chính |
|---|---|---|
| Lê Trương Long | 24139028 | Dữ liệu, build/push image, chạy Training Job, Batch Transform, Endpoint, load test, alarm, tối ưu chi phí, video demo |
| Ngô Duy Thái | 24139049 | Code huấn luyện và serving, các script triển khai, rà soát LabRole, phân tích lỗi, notebook, tài liệu |

## Kết quả chính

| Hạng mục | Kết quả |
|---|---|
| Dữ liệu | 2.000 ảnh TrashNet (5 lớp × 400), chia 70/15/15, lưu trên S3, mã hóa SSE-KMS |
| Mô hình | ResNet18 ImageNet; fine-tune `layer4` + augmentation (Cải tiến A) |
| Test accuracy | Baseline **0,7933** → Cải tiến A **0,8900** (macro F1 0,8898) |
| Batch Transform 300 ảnh | accuracy 0,8900, trùng 300/300 nhãn với lúc đánh giá, 64 s trên `ml.m5.large` |
| Endpoint + load test | 300 ảnh/phút, 0 lỗi, p95 phía client 73,1 ms (`ml.m5.large`) |
| CloudWatch Alarm | 3 alarm (4xx, 5xx, p95); thử bằng 20 ảnh hỏng → In alarm → email SNS |
| Bảo mật | Khóa KMS `trash-cls-cmk` cho dữ liệu, model, ổ đĩa; network isolation; image v2 giảm HIGH từ 17 xuống 5; rà soát LabRole và đề xuất policy 17 action |
| Phân tích lỗi | 33 ảnh sai, xếp thành 6 nhóm nguyên nhân; nhầm nhiều nhất: cardboard → paper, plastic → glass |
| Tối ưu chi phí | `ml.c5.large` rẻ hơn khoảng 11% so với `ml.m5.large`, độ trễ phía server còn thấp hơn |
| Chi phí dự án | khoảng 0,9 USD / 50 USD (Learner Lab, tính đến 31/12) |

## Kiến trúc

![Kiến trúc](evidence/week-1/architecture.png)

- Pipeline huấn luyện: [docs/figures/training_pipeline.png](docs/figures/training_pipeline.png)
- Kiến trúc mô hình: [docs/figures/model_architecture.png](docs/figures/model_architecture.png)

## Cấu trúc repo

```
src/            train.py, model.py (huấn luyện), serve.py (Flask: /ping, /invocations), entrypoint.py (train | serve)
docker/         Dockerfile (một image dùng cho cả train và serve)
scripts/        prepare_data.py, start_training.py, fetch_results.py, plot_results.py,
                batch_transform.py, deploy.py, load_test.py, teardown.py,
                iam_review.py, error_analysis.py
notebooks/      train_and_evaluate.ipynb – toàn bộ quy trình, chạy offline từ kết quả trong evidence/
docs/           Week1–Week4.md (báo cáo tuần), pipeline.md (hướng dẫn chạy lại), least_privilege_policy.json, figures/
evidence/       week-1 … week-4: ảnh chụp Console/CLI (có Account ID, Region, giờ) và file kết quả gốc
```

## Cách chạy

- **Xem lại kết quả, không cần AWS:** mở `notebooks/train_and_evaluate.ipynb`, để `RUN_AWS = False`, chọn **Run All**. Chỉ cần Python, `matplotlib`, `ipykernel`.
- **Chạy lại toàn bộ trên AWS Learner Lab:** làm theo [docs/pipeline.md](docs/pipeline.md).

## Video demo

Video 6 phút 42 giây, quay trên AWS Learner Lab ngày 27/12/2026: https://drive.google.com/file/d/1SmYbjJhOQMHYKyyGGQrFHbFt5kBCytw_/view?usp=sharing

Nội dung: repo và kiến trúc → dữ liệu S3, khóa KMS → image ECR và kết quả scan → Training Job → triển khai Endpoint → gửi ảnh dự đoán → load test và CloudWatch Alarm → dọn tài nguyên → phân tích lỗi.

## Tiến độ

- [x] Tuần 1: tìm hiểu dịch vụ, kiến trúc, KMS/S3/ECR, tag – [docs/Week1.md](docs/Week1.md), `evidence/week-1/`
- [x] Tuần 2: dữ liệu, train.py, Docker/ECR, Training Job – [docs/Week2.md](docs/Week2.md), `evidence/week-2/`
- [x] Tuần 3: image v2, Batch Transform, Endpoint, load test, CloudWatch Alarm, rà soát LabRole – [docs/Week3.md](docs/Week3.md), `evidence/week-3/`
- [x] Tuần 4: phân tích lỗi, notebook, tối ưu chi phí, video demo, báo cáo cuối – `evidence/week-4/`
- Báo cáo tổng hợp (LaTeX): [report/Baocaotonghop.pdf](report/Baocaotonghop.pdf), mã nguồn `report/main.tex` (biên dịch bằng XeLaTeX)
## Sử dụng AI

Nhóm dùng Claude (Anthropic) để viết bản đầu của code, script, notebook và tài liệu. Nhóm đọc hiểu, chỉnh sửa và chạy thực tế toàn bộ trên AWS Learner Lab; số liệu trong báo cáo lấy từ file kết quả gốc trong `evidence/`. Chi tiết từng tuần nằm ở mục "Phần có sử dụng AI" của các báo cáo tuần.
