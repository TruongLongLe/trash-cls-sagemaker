# Hướng dẫn chạy lại toàn bộ pipeline

Tài liệu mô tả đầy đủ các bước để dựng lại dự án từ đầu trên **AWS Academy Learner Lab**, region **us-east-1**, chỉ dùng **AWS CloudShell**. Mọi tài nguyên chạy bằng **LabRole** và gắn tag `Project=trash-cls-sagemaker`, `Owner=24139028`.

```
TrashNet ──prepare_data.py──▶ S3 dataset/ (SSE-KMS)
                                   │
Dockerfile ──docker build/push──▶ ECR trash-train:v2 (scan on push)
                                   │
              start_training.py ──▶ SageMaker Training Job ──▶ S3 models/<job>/model.tar.gz
                                   │
         ┌─────────────────────────┴──────────────────────────┐
batch_transform.py ──▶ Batch Transform (300 ảnh)     deploy.py ──▶ Endpoint + Alarm + Dashboard + SNS
         │                                                   │
error_analysis.py ──▶ phân tích lỗi                 load_test.py ──▶ p50/p95/p99, thử alarm
                                                             │
                                                    teardown.py ──▶ xóa Endpoint, Alarm, Dashboard
```

## 0. Điều kiện ban đầu

| Tài nguyên | Tên | Ghi chú |
|---|---|---|
| Khóa KMS (customer managed) | alias `trash-cls-cmk` | Mã hóa dữ liệu S3, model, ổ đĩa máy train/endpoint, image ECR |
| S3 bucket | `trash-cls-026262619349` | Chặn truy cập công khai, versioning, mã hóa mặc định SSE-KMS bằng `trash-cls-cmk`; thư mục `dataset/`, `models/`, `batch/`, `reports/` |
| ECR repository | `trash-train` | Private, mã hóa KMS, bật scan on push |

Ba tài nguyên này được tạo trên Console ở tuần 1 (xem [Week1.md](Week1.md) mục 4). Nếu tạo lại ở tài khoản khác, cần sửa tên bucket và Account ID trong các script (`BUCKET`, `REGION` ở đầu mỗi file trong `scripts/`).

Mở CloudShell và lấy code:
```bash
git clone https://github.com/TruongLongLe/trash-cls-sagemaker.git
cd trash-cls-sagemaker
```

## 1. Chuẩn bị dữ liệu

```bash
python3 scripts/prepare_data.py          # tự tải TrashNet (~43 MB), lấy 400 ảnh/lớp, chia 70/15/15, seed 42
aws s3 sync trashnet-5cls/ s3://trash-cls-026262619349/dataset/
```
- Kết quả: `trashnet-5cls/{train,val,test}/<lớp>/` và `split.csv` (1.400 / 300 / 300 ảnh).
- Bucket mã hóa mặc định bằng `trash-cls-cmk`, nên ảnh tải lên được mã hóa SSE-KMS tự động.
- Kiểm tra: `aws s3 ls s3://trash-cls-026262619349/dataset/ --recursive | wc -l` → 2000.

## 2. Build và push Docker image

```bash
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REPO=$ACCOUNT.dkr.ecr.us-east-1.amazonaws.com/trash-train
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.us-east-1.amazonaws.com
docker build -f docker/Dockerfile -t trash-train:v2 .
docker tag trash-train:v2 $REPO:v2
docker push $REPO:v2
```
- Một image dùng cho cả huấn luyện và suy luận: `entrypoint.py` nhận tham số `train` (chạy `train.py`) hoặc `serve` (chạy gunicorn + Flask trên cổng 8080).
- Trọng số ResNet18 được tải sẵn khi build, nên Training Job chạy được khi bật network isolation.
- Xem kết quả scan:
  ```bash
  aws ecr describe-image-scan-findings --repository-name trash-train --image-id imageTag=v2 \
      --query imageScanFindings.findingSeverityCounts
  ```
- *(Không bắt buộc)* Thử serving ngay trên CloudShell trước khi push, với model đã train ở bước 3:
  ```bash
  aws s3 cp s3://trash-cls-026262619349/models/trash-improved-a-20261212-150327/output/model.tar.gz .
  mkdir -p model && tar xzf model.tar.gz -C model
  docker run -d --name serve-test -p 8080:8080 -v $PWD/model:/opt/ml/model trash-train:v2 serve
  curl localhost:8080/ping
  curl -s -X POST -H "Content-Type: image/jpeg" --data-binary @trashnet-5cls/test/metal/metal10.jpg localhost:8080/invocations
  docker rm -f serve-test
  ```

## 3. Huấn luyện

```bash
python3 scripts/start_training.py --config baseline   --tag v1 --wait
python3 scripts/start_training.py --config improved_a --tag v1 --wait
python3 scripts/fetch_results.py <job-baseline> <job-improved-a>
python3 scripts/plot_results.py
```

| Cấu hình | Backbone | Augmentation | Kết quả của nhóm |
|---|---|---|---|
| `baseline` | đóng băng toàn bộ, chỉ train lớp cuối | không | test acc 0,7933 |
| `improved_a` | train thêm `layer4` (lr × 0,1) | lật, xoay, đổi màu | test acc 0,8900 |

- Chung: 10 epoch, batch 32, Adam lr 0,001, early stopping (patience 3), seed 42, máy `ml.m5.xlarge`, mỗi job khoảng 9–13 phút.
- Mỗi job: LabRole, KMS cho model artifact và ổ đĩa, network isolation, tag Project/Owner/Config.
- Log và metric (`train_loss`, `val_acc`, `test_acc`…) có trên CloudWatch Logs, log group `/aws/sagemaker/TrainingJobs`.
- `fetch_results.py` tải `metrics.json`, `test_predictions.csv` về `results/<job>/`.
- Hai job của nhóm (`trash-baseline-20261212-144018`, `trash-improved-a-20261212-150327`) chạy bằng `--tag v1`. Image `v2` có cùng code huấn luyện, chỉ thêm phần serving và cập nhật gói hệ thống; nhóm chưa chạy lại huấn luyện bằng `v2`.

## 4. Batch Transform

```bash
python3 scripts/batch_transform.py --wait --compare
```
- Tạo SageMaker Model từ image `v2` (chế độ serve) và `model.tar.gz` của job Cải tiến A, chạy transform job trên 300 ảnh `dataset/test/` với `ml.m5.large`.
- Kết quả: mỗi ảnh một file `.out` (JSON nhãn và xác suất) trong `s3://…/batch/<job>/`, mã hóa KMS.
- `--compare` tính accuracy, confusion matrix và so từng ảnh với dự đoán lúc đánh giá, lưu ở `results/<job>/`.

## 5. Endpoint, giám sát và load test

**Endpoint tính tiền theo giờ: làm xong bước 5 phải chạy bước 7 ngay.**

```bash
python3 scripts/deploy.py --email <email-sinh-vien>          # mặc định ml.m5.large; thêm --instance ml.c5.large để tiết kiệm
# mở email, bấm "Confirm subscription"
python3 scripts/load_test.py                                  # 60 → 120 → 300 ảnh/phút, mỗi mức 3 phút
python3 scripts/load_test.py --bad 20                         # 20 ảnh hỏng → lỗi 400 → alarm trash-ep-4xx-errors
```
- `deploy.py` tạo Model, Endpoint config (ổ đĩa mã hóa KMS, network isolation), Endpoint `trash-cls-endpoint`, SNS topic `trash-cls-alerts`, 3 alarm (`trash-ep-4xx-errors` ≥ 5 lỗi/phút, `trash-ep-5xx-errors` ≥ 1 lỗi/phút, `trash-ep-latency-p95` > 500 ms trong 3 phút) và dashboard `trash-cls-endpoint`; sau đó gửi thử 1 ảnh mỗi lớp.
- Gửi một ảnh bằng AWS CLI:
  ```bash
  aws sagemaker-runtime invoke-endpoint --endpoint-name trash-cls-endpoint \
      --content-type image/jpeg --body fileb://metal10.jpg out.json && cat out.json
  ```
- `load_test.py` lưu từng request ở `results/loadtest-<thời gian>/requests.csv`, bảng p50/p95/p99 ở `summary.json`, và in số liệu CloudWatch (`ModelLatency`, `Invocations`, lỗi 4xx/5xx) theo từng phút.

## 6. Phân tích lỗi và rà soát quyền

```bash
python3 -m pip install matplotlib pillow
python3 scripts/error_analysis.py      # precision/recall từng lớp, 33 ảnh sai, 4 biểu đồ → results/error-analysis-<thời gian>/
python3 scripts/iam_review.py          # chỉ đọc: LabRole, key policy KMS, CloudTrail, Policy Simulator → results/iam-review-<thời gian>/
```
- `error_analysis.py` chỉ đọc S3, không tạo tài nguyên. Sau khi chạy, nhóm xem từng ảnh và điền cột `nhom`, `nguyen_nhan` trong `misclassified.csv`.
- `iam_review.py` so sánh quyền thực tế LabRole đã dùng với policy đề xuất [least_privilege_policy.json](least_privilege_policy.json).

## 7. Dọn tài nguyên

```bash
python3 scripts/teardown.py --all
```
- Xóa Endpoint, Endpoint config, Model, 3 alarm, dashboard, SNS topic; in danh sách Endpoint còn lại.
- Cuối mỗi buổi: **End Lab**.
- ECR có lifecycle policy tự xóa image không tag sau 1 ngày và chỉ giữ tối đa 3 image.
- Bucket S3, ECR và khóa KMS được giữ lại đến khi kết thúc môn học; khi không dùng nữa thì xóa image ECR, làm rỗng và xóa bucket, rồi lên lịch xóa khóa KMS.

## 8. Xem lại kết quả không cần AWS

Mở [notebooks/train_and_evaluate.ipynb](../notebooks/train_and_evaluate.ipynb), giữ `RUN_AWS = False`, chọn **Run All**. Notebook đọc kết quả gốc trong `evidence/` và vẽ lại toàn bộ bảng, biểu đồ.

## Chi phí ước tính một lần chạy đầy đủ

| Bước | Máy | Thời gian | Chi phí |
|---|---|---|---|
| 2 Training Job | `ml.m5.xlarge` | khoảng 22 phút | khoảng 0,08 USD |
| Batch Transform | `ml.m5.large` | khoảng 1 phút (tính tiền theo thời gian chạy job) | dưới 0,01 USD |
| Endpoint + load test | `ml.m5.large` (hoặc `ml.c5.large`) | khoảng 20 phút | khoảng 0,04 USD |
| S3, ECR, KMS, CloudWatch | — | theo tháng | khoảng 1 USD/tháng, chủ yếu là khóa KMS |
