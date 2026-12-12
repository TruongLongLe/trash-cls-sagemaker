#!/usr/bin/env python3
"""Tạo SageMaker Training Job từ image ECR trash-train (chạy trên AWS CloudShell).

Ví dụ:
    python3 scripts/start_training.py --config baseline --wait
    python3 scripts/start_training.py --config improved_a --wait
    python3 scripts/start_training.py --config baseline --hp epochs=5 --dry-run

Cấu hình bảo mật áp dụng cho mọi job:
  - Execution role: LabRole (Learner Lab không cho tạo role mới)
  - Mã hóa model artifact (S3) và ổ đĩa của máy train bằng khóa KMS alias/trash-cls-cmk
  - Network isolation: container không ra được Internet (trọng số ResNet18 đã có sẵn trong image)
  - Tag Project/Owner/Config
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import boto3

REGION = "us-east-1"
BUCKET = "trash-cls-026262619349"
REPO = "trash-train"
KMS_ALIAS = "alias/trash-cls-cmk"
INSTANCE_TYPE = "ml.m5.xlarge"
TAGS = {"Project": "trash-cls-sagemaker", "Owner": "24139028"}

COMMON_HP = {"epochs": 10, "batch_size": 32, "lr": 0.001, "patience": 3,
             "seed": 42, "num_workers": 2}
CONFIGS = {
    # Baseline: đóng băng backbone, chỉ train lớp cuối, không augmentation
    "baseline": {"freeze": "all", "augment": 0, "head": "linear"},
    # Cải tiến A: fine-tune thêm layer4, có augmentation
    "improved_a": {"freeze": "layer4", "augment": 1, "head": "linear"},
}

# SageMaker đọc các dòng log của train.py để vẽ biểu đồ metric trên CloudWatch
METRICS = [
    {"Name": "train_loss", "Regex": "; train_loss=([0-9\\.]+)"},
    {"Name": "train_acc", "Regex": "; train_acc=([0-9\\.]+)"},
    {"Name": "val_loss", "Regex": "; val_loss=([0-9\\.]+)"},
    {"Name": "val_acc", "Regex": "; val_acc=([0-9\\.]+)"},
    {"Name": "test_acc", "Regex": "test_acc=([0-9\\.]+)"},
    {"Name": "test_macro_f1", "Regex": "test_macro_f1=([0-9\\.]+)"},
]


def parse_args():
    p = argparse.ArgumentParser(description="Tạo SageMaker Training Job cho trash-train")
    p.add_argument("--config", choices=sorted(CONFIGS), default="baseline")
    p.add_argument("--tag", default="v1", help="Tag của image trên ECR")
    p.add_argument("--hp", action="append", default=[], metavar="KEY=VALUE",
                   help="Ghi đè hyperparameter, ví dụ --hp epochs=5 (dùng nhiều lần được)")
    p.add_argument("--max-minutes", type=int, default=60,
                   help="Thời gian chạy tối đa, quá thời gian SageMaker tự dừng job")
    p.add_argument("--wait", action="store_true", help="Chờ job chạy xong và in kết quả")
    p.add_argument("--dry-run", action="store_true", help="Chỉ in cấu hình, không tạo job")
    return p.parse_args()


def build_request(args, account, kms_arn):
    hp = dict(COMMON_HP, **CONFIGS[args.config])
    for item in args.hp:
        key, _, value = item.partition("=")
        if not value:
            sys.exit(f"--hp phải có dạng KEY=VALUE, nhận được: {item}")
        hp[key] = value

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    job_name = f"trash-{args.config.replace('_', '-')}-{stamp}"
    s3 = f"s3://{BUCKET}"

    def channel(name):
        return {
            "ChannelName": name,
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": f"{s3}/dataset/{name}/",
                "S3DataDistributionType": "FullyReplicated",
            }},
        }

    return {
        "TrainingJobName": job_name,
        "AlgorithmSpecification": {
            "TrainingImage": f"{account}.dkr.ecr.{REGION}.amazonaws.com/{REPO}:{args.tag}",
            "TrainingInputMode": "File",
            "MetricDefinitions": METRICS,
        },
        "RoleArn": f"arn:aws:iam::{account}:role/LabRole",
        "HyperParameters": {k: str(v) for k, v in hp.items()},  # SageMaker yêu cầu giá trị là chuỗi
        "InputDataConfig": [channel("train"), channel("val"), channel("test")],
        "OutputDataConfig": {"S3OutputPath": f"{s3}/models/", "KmsKeyId": kms_arn},
        "ResourceConfig": {
            "InstanceType": INSTANCE_TYPE,
            "InstanceCount": 1,
            "VolumeSizeInGB": 10,
            "VolumeKmsKeyId": kms_arn,
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": args.max_minutes * 60},
        "EnableNetworkIsolation": True,
        "Tags": [{"Key": k, "Value": v} for k, v in {**TAGS, "Config": args.config}.items()],
    }


def wait_for_job(sm, job_name):
    last = None
    while True:
        desc = sm.describe_training_job(TrainingJobName=job_name)
        status = desc["TrainingJobStatus"]
        secondary = desc.get("SecondaryStatus")
        if (status, secondary) != last:
            now = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
            print(f"[{now}] {status} / {secondary}")
            last = (status, secondary)
        if status in ("Completed", "Failed", "Stopped"):
            return desc
        time.sleep(30)


def main():
    args = parse_args()
    session = boto3.Session(region_name=REGION)
    account = session.client("sts").get_caller_identity()["Account"]
    kms_arn = session.client("kms").describe_key(KeyId=KMS_ALIAS)["KeyMetadata"]["Arn"]
    request = build_request(args, account, kms_arn)
    job_name = request["TrainingJobName"]

    out_dir = Path("jobs")
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{job_name}.json").write_text(json.dumps(request, indent=2))
    print(json.dumps({"TrainingJobName": job_name, "HyperParameters": request["HyperParameters"],
                      "Image": request["AlgorithmSpecification"]["TrainingImage"],
                      "KmsKeyId": kms_arn}, indent=2))
    print(f"Đã lưu cấu hình đầy đủ vào jobs/{job_name}.json")
    if args.dry_run:
        print("Dry run: chưa tạo job.")
        return

    sm = session.client("sagemaker")
    sm.create_training_job(**request)
    print(f"Đã tạo Training Job: {job_name}")
    print(f"Console: https://{REGION}.console.aws.amazon.com/sagemaker/home?region={REGION}#/jobs/{job_name}")
    if not args.wait:
        return

    desc = wait_for_job(sm, job_name)
    print(f"Trạng thái cuối: {desc['TrainingJobStatus']}")
    if desc["TrainingJobStatus"] != "Completed":
        print("Lý do:", desc.get("FailureReason", "(không có)"))
        sys.exit(1)
    print(f"Thời gian tính tiền: {desc.get('BillableTimeInSeconds')} giây")
    print("Model artifact:", desc["ModelArtifacts"]["S3ModelArtifacts"])
    for m in desc.get("FinalMetricDataList", []):
        print(f"  {m['MetricName']:<14} {m['Value']:.4f}")
    print(f"Lấy kết quả chi tiết: python3 scripts/fetch_results.py {job_name}")


if __name__ == "__main__":
    main()
