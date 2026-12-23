#!/usr/bin/env python3
"""Triển khai model lên SageMaker real-time Endpoint, kèm CloudWatch Alarm và Dashboard.

Tạo các tài nguyên (đều gắn tag Project/Owner):
  - Model            trash-ep-model-<tag>-<thời gian>  (image ECR + model.tar.gz, network isolation)
  - Endpoint config  trash-ep-config-<tag>-<thời gian> (ml.m5.large, ổ đĩa mã hóa KMS)
  - Endpoint         trash-cls-endpoint
  - SNS topic        trash-cls-alerts (nếu có --email; Learner Lab có thể chặn SNS)
  - Alarm            trash-ep-4xx-errors, trash-ep-5xx-errors, trash-ep-latency-p95
  - Dashboard        trash-cls-endpoint
Sau khi Endpoint InService, gửi thử 1 ảnh test của mỗi lớp.

Endpoint tính tiền theo giờ: dùng xong chạy ngay  python3 scripts/teardown.py

Ví dụ (CloudShell, thư mục gốc repo):
  python3 scripts/deploy.py --email ten@student.hcmute.edu.vn
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

REGION = "us-east-1"
BUCKET = "trash-cls-026262619349"
REPO = "trash-train"
KMS_ALIAS = "alias/trash-cls-cmk"
TAGS = {"Project": "trash-cls-sagemaker", "Owner": "24139028"}
TRAINING_JOB = "trash-improved-a-20261212-150327"
ENDPOINT = "trash-cls-endpoint"
VARIANT = "AllTraffic"
TOPIC = "trash-cls-alerts"
DASHBOARD = "trash-cls-endpoint"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]


def tag_list(extra=None):
    return [{"Key": k, "Value": v} for k, v in dict(TAGS, **(extra or {})).items()]


def parse_args():
    p = argparse.ArgumentParser(description="Triển khai Endpoint trash-cls")
    p.add_argument("--tag", default="v2", help="Tag image trên ECR")
    p.add_argument("--training-job", default=TRAINING_JOB)
    p.add_argument("--instance", default="ml.m5.large")
    p.add_argument("--email", help="Email nhận cảnh báo qua SNS (tùy chọn)")
    p.add_argument("--dry-run", action="store_true", help="Chỉ in cấu hình")
    return p.parse_args()


def model_and_config(args, account, kms_arn, model_data, role_arn, stamp):
    model_name = f"trash-ep-model-{args.tag}-{stamp}"
    config_name = f"trash-ep-config-{args.tag}-{stamp}"
    model_req = {
        "ModelName": model_name,
        "PrimaryContainer": {"Image": f"{account}.dkr.ecr.{REGION}.amazonaws.com/{REPO}:{args.tag}",
                             "ModelDataUrl": model_data},
        "ExecutionRoleArn": role_arn,
        "EnableNetworkIsolation": True,
        "Tags": tag_list({"Source": args.training_job}),
    }
    config_req = {
        "EndpointConfigName": config_name,
        "ProductionVariants": [{"VariantName": VARIANT, "ModelName": model_name,
                                "InstanceType": args.instance, "InitialInstanceCount": 1}],
        "KmsKeyId": kms_arn,
        "Tags": tag_list(),
    }
    return model_req, config_req


def alarm_requests(topic_arn):
    dims = [{"Name": "EndpointName", "Value": ENDPOINT}, {"Name": "VariantName", "Value": VARIANT}]
    actions = {"AlarmActions": [topic_arn], "OKActions": [topic_arn]} if topic_arn else {}
    common = {"Namespace": "AWS/SageMaker", "Dimensions": dims, "Period": 60,
              "TreatMissingData": "notBreaching", "Tags": tag_list(), **actions}
    return [
        dict(common, AlarmName="trash-ep-4xx-errors", MetricName="Invocation4XXErrors",
             AlarmDescription="Endpoint trả lỗi 4xx (ảnh hỏng/không hợp lệ) >= 5 lần trong 1 phút",
             Statistic="Sum", Threshold=5, ComparisonOperator="GreaterThanOrEqualToThreshold",
             EvaluationPeriods=1),
        dict(common, AlarmName="trash-ep-5xx-errors", MetricName="Invocation5XXErrors",
             AlarmDescription="Endpoint trả lỗi 5xx (lỗi phía server) trong 1 phút",
             Statistic="Sum", Threshold=1, ComparisonOperator="GreaterThanOrEqualToThreshold",
             EvaluationPeriods=1),
        dict(common, AlarmName="trash-ep-latency-p95", MetricName="ModelLatency",
             AlarmDescription="Độ trễ model p95 > 500 ms trong 3 phút liên tiếp",
             ExtendedStatistic="p95", Threshold=500000, ComparisonOperator="GreaterThanThreshold",
             EvaluationPeriods=3),
    ]


def dashboard_body():
    def m(name, stat, label, ns="AWS/SageMaker"):
        return [ns, name, "EndpointName", ENDPOINT, "VariantName", VARIANT,
                {"stat": stat, "label": label}]

    def widget(x, y, title, metrics, unit_label=""):
        return {"type": "metric", "x": x, "y": y, "width": 12, "height": 6,
                "properties": {"title": title, "region": REGION, "period": 60, "view": "timeSeries",
                               "metrics": metrics, "yAxis": {"left": {"label": unit_label, "min": 0}}}}
    return json.dumps({"widgets": [
        widget(0, 0, "Số request mỗi phút", [m("Invocations", "Sum", "Invocations")], "request"),
        widget(12, 0, "Độ trễ model (micro giây)", [m("ModelLatency", "p50", "p50"),
                                                    m("ModelLatency", "p95", "p95"),
                                                    m("ModelLatency", "p99", "p99")], "µs"),
        widget(0, 6, "Lỗi 4xx / 5xx", [m("Invocation4XXErrors", "Sum", "4xx"),
                                       m("Invocation5XXErrors", "Sum", "5xx")], "lỗi"),
        widget(12, 6, "CPU / RAM của instance (%)",
               [m("CPUUtilization", "Average", "CPU", "/aws/sagemaker/Endpoints"),
                m("MemoryUtilization", "Average", "RAM", "/aws/sagemaker/Endpoints")], "%"),
    ]})


def setup_sns(session, email):
    sns = session.client("sns")
    try:
        arn = sns.create_topic(Name=TOPIC, Tags=tag_list())["TopicArn"]
        sns.subscribe(TopicArn=arn, Protocol="email", Endpoint=email)
        print(f"SNS: đã tạo {TOPIC} và gửi email xác nhận tới {email} (mở mail bấm Confirm subscription)")
        return arn
    except ClientError as e:
        print(f"SNS không dùng được ({e.response['Error']['Code']}): alarm vẫn tạo, chỉ không gửi email")
        return None


def smoke_test(session):
    s3, rt = session.client("s3"), session.client("sagemaker-runtime")
    print("\nGửi thử 1 ảnh test mỗi lớp:")
    for cls in CLASSES:
        key = s3.list_objects_v2(Bucket=BUCKET, Prefix=f"dataset/test/{cls}/", MaxKeys=1)["Contents"][0]["Key"]
        body = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        t = time.time()
        r = rt.invoke_endpoint(EndpointName=ENDPOINT, ContentType="image/jpeg", Body=body)
        pred = json.loads(r["Body"].read())
        print(f"  {key.split('/')[-1]:<16} thật={cls:<10} dự đoán={pred['label']:<10} "
              f"conf={pred['confidence']:.4f}  {1000 * (time.time() - t):.0f} ms")


def main():
    args = parse_args()
    session = boto3.Session(region_name=REGION)
    sm, cw = session.client("sagemaker"), session.client("cloudwatch")
    account = session.client("sts").get_caller_identity()["Account"]
    kms_arn = session.client("kms").describe_key(KeyId=KMS_ALIAS)["KeyMetadata"]["Arn"]
    tj = sm.describe_training_job(TrainingJobName=args.training_job)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    model_req, config_req = model_and_config(args, account, kms_arn,
                                             tj["ModelArtifacts"]["S3ModelArtifacts"], tj["RoleArn"], stamp)
    print(json.dumps({"Endpoint": ENDPOINT, "Model": model_req["ModelName"],
                      "Image": model_req["PrimaryContainer"]["Image"],
                      "EndpointConfig": config_req["EndpointConfigName"], "Instance": args.instance},
                     indent=2))
    if args.dry_run:
        return

    sm.create_model(**model_req)
    sm.create_endpoint_config(**config_req)
    sm.create_endpoint(EndpointName=ENDPOINT, EndpointConfigName=config_req["EndpointConfigName"],
                       Tags=tag_list())
    print(f"Đã tạo Endpoint {ENDPOINT}, đang chờ InService (khoảng 5-8 phút)...")
    t0 = time.time()
    while True:
        st = sm.describe_endpoint(EndpointName=ENDPOINT)
        status = st["EndpointStatus"]
        print(f"[{datetime.now(timezone.utc):%H:%M:%S} UTC] {status}", flush=True)
        if status == "InService":
            break
        if status == "Failed":
            raise SystemExit(f"Endpoint lỗi: {st.get('FailureReason')}  -> chạy teardown.py để dọn")
        time.sleep(30)
    print(f"Endpoint sẵn sàng sau {time.time() - t0:.0f} giây")

    topic_arn = setup_sns(session, args.email) if args.email else None
    for req in alarm_requests(topic_arn):
        cw.put_metric_alarm(**req)
        print("Đã tạo alarm:", req["AlarmName"])
    try:
        cw.put_dashboard(DashboardName=DASHBOARD, DashboardBody=dashboard_body())
        print("Đã tạo dashboard:", DASHBOARD)
    except ClientError as e:
        print("Không tạo được dashboard:", e.response["Error"]["Code"])

    Path("jobs").mkdir(exist_ok=True)
    Path(f"jobs/endpoint-{stamp}.json").write_text(json.dumps(
        {"endpoint": ENDPOINT, "model": model_req, "endpoint_config": config_req,
         "sns_topic": topic_arn}, indent=2, default=str))
    smoke_test(session)
    print("\nNHỚ: dùng xong chạy  python3 scripts/teardown.py  để xóa Endpoint (tính tiền theo giờ)")


if __name__ == "__main__":
    main()
