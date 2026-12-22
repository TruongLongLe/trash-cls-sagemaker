#!/usr/bin/env python3
"""Chạy SageMaker Batch Transform trên 300 ảnh test và đối chiếu với kết quả Training Job tuần 2.

Các bước:
  1. Tạo SageMaker Model: image ECR trash-train:<tag> (chế độ serve) + model.tar.gz của Training Job
  2. Tạo Batch Transform job: đọc s3://<bucket>/dataset/test/, ghi kết quả vào s3://<bucket>/batch/<job>/
     (mỗi ảnh một file .out chứa JSON dự đoán), mã hóa output và ổ đĩa bằng KMS
  3. --compare: tải kết quả về, tính accuracy/confusion matrix, so từng ảnh với test_predictions.csv

Ví dụ (chạy trên CloudShell, trong thư mục repo):
  python3 scripts/batch_transform.py --wait --compare
  python3 scripts/batch_transform.py --compare-only trash-bt-v2-20261222-090000
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import boto3

REGION = "us-east-1"
BUCKET = "trash-cls-026262619349"
REPO = "trash-train"
KMS_ALIAS = "alias/trash-cls-cmk"
TAGS = {"Project": "trash-cls-sagemaker", "Owner": "24139028"}
DEFAULT_TRAINING_JOB = "trash-improved-a-20261212-150327"
WEEK2_PRED = "evidence/week-2/results/{job}/test_predictions.csv"


def parse_args():
    p = argparse.ArgumentParser(description="Batch Transform cho trash-train")
    p.add_argument("--training-job", default=DEFAULT_TRAINING_JOB, help="Training Job lấy model")
    p.add_argument("--tag", default="v2", help="Tag image trên ECR")
    p.add_argument("--instance", default="ml.m5.large")
    p.add_argument("--wait", action="store_true", help="Chờ job chạy xong")
    p.add_argument("--compare", action="store_true", help="Sau khi xong, đối chiếu kết quả")
    p.add_argument("--compare-only", metavar="TRANSFORM_JOB", help="Chỉ đối chiếu một job đã chạy")
    p.add_argument("--dry-run", action="store_true", help="Chỉ in cấu hình, không tạo gì")
    return p.parse_args()


def tag_list(extra=None):
    return [{"Key": k, "Value": v} for k, v in dict(TAGS, **(extra or {})).items()]


def build_requests(args, account, kms_arn, model_data, role_arn, stamp):
    model_name = f"trash-model-{args.tag}-{stamp}"
    job_name = f"trash-bt-{args.tag}-{stamp}"
    image = f"{account}.dkr.ecr.{REGION}.amazonaws.com/{REPO}:{args.tag}"
    model_req = {
        "ModelName": model_name,
        "PrimaryContainer": {"Image": image, "ModelDataUrl": model_data},
        "ExecutionRoleArn": role_arn,
        "EnableNetworkIsolation": True,
        "Tags": tag_list({"Source": args.training_job}),
    }
    job_req = {
        "TransformJobName": job_name,
        "ModelName": model_name,
        "BatchStrategy": "SingleRecord",
        "MaxConcurrentTransforms": 2,
        "MaxPayloadInMB": 6,
        "TransformInput": {
            "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix",
                                            "S3Uri": f"s3://{BUCKET}/dataset/test/"}},
            "ContentType": "image/jpeg",
            "SplitType": "None",
            "CompressionType": "None",
        },
        "TransformOutput": {
            "S3OutputPath": f"s3://{BUCKET}/batch/{job_name}/",
            "Accept": "application/json",
            "AssembleWith": "None",
            "KmsKeyId": kms_arn,
        },
        "TransformResources": {"InstanceType": args.instance, "InstanceCount": 1,
                               "VolumeKmsKeyId": kms_arn},
        "Tags": tag_list({"Source": args.training_job}),
    }
    return model_req, job_req


def wait_job(sm, job_name):
    while True:
        d = sm.describe_transform_job(TransformJobName=job_name)
        status = d["TransformJobStatus"]
        print(f"[{datetime.now(timezone.utc):%H:%M:%S} UTC] {status}", flush=True)
        if status in ("Completed", "Failed", "Stopped"):
            if status != "Completed":
                print("Lý do:", d.get("FailureReason", "?"))
            start, end = d.get("TransformStartTime"), d.get("TransformEndTime")
            if start and end:
                print(f"Thời gian chạy: {(end - start).total_seconds():.0f} giây")
            return status
        time.sleep(30)


def compare(s3, job_name, training_job):
    prefix = f"batch/{job_name}/"
    out_dir = Path("results") / job_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".out"):
                continue
            rel = key[len(prefix):-len(".out")]          # vd: metal/metal10.jpg
            true_cls, filename = rel.split("/", 1)
            pred = json.loads(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read())
            rows.append({"filename": filename, "true": true_cls, "pred": pred["label"],
                         "confidence": pred["confidence"]})
    if not rows:
        sys.exit(f"Không thấy file .out nào trong s3://{BUCKET}/{prefix}")
    rows.sort(key=lambda r: (r["true"], r["filename"]))
    with open(out_dir / "batch_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "true", "pred", "confidence", "correct"])
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, correct=int(r["true"] == r["pred"])))

    classes = sorted({r["true"] for r in rows})
    correct = sum(r["true"] == r["pred"] for r in rows)
    acc = correct / len(rows)
    cm = Counter((r["true"], r["pred"]) for r in rows)
    print(f"\n=== Batch Transform {job_name} ===")
    print(f"Số ảnh: {len(rows)} | đúng: {correct} | sai: {len(rows) - correct} | accuracy: {acc:.4f}")
    print("Confusion matrix (hàng = thật, cột = dự đoán):")
    print(" " * 10 + "".join(f"{c[:8]:>10}" for c in classes))
    for t in classes:
        print(f"{t:<10}" + "".join(f"{cm[(t, p)]:>10}" for p in classes))

    summary = {"transform_job": job_name, "images": len(rows), "correct": correct,
               "accuracy": round(acc, 4)}
    ref = Path(WEEK2_PRED.format(job=training_job))
    if ref.exists():
        week2 = {r["filename"]: r for r in csv.DictReader(open(ref))}
        same_label = sum(week2[r["filename"]]["pred"] == r["pred"] for r in rows if r["filename"] in week2)
        max_diff = max(abs(float(week2[r["filename"]]["confidence"]) - r["confidence"])
                       for r in rows if r["filename"] in week2)
        print(f"\nĐối chiếu với {ref}:")
        print(f"  Cùng nhãn dự đoán: {same_label}/{len(rows)} ảnh")
        print(f"  Chênh lệch confidence lớn nhất: {max_diff:.4f}")
        summary.update({"same_label_as_week2": same_label, "max_confidence_diff": round(max_diff, 4)})
    else:
        print(f"\n(Không thấy {ref} để đối chiếu, hãy chạy trong thư mục gốc của repo)")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nĐã lưu {out_dir}/batch_predictions.csv và summary.json")


def main():
    args = parse_args()
    session = boto3.Session(region_name=REGION)
    sm, s3 = session.client("sagemaker"), session.client("s3")
    if args.compare_only:
        compare(s3, args.compare_only, args.training_job)
        return

    account = session.client("sts").get_caller_identity()["Account"]
    kms_arn = session.client("kms").describe_key(KeyId=KMS_ALIAS)["KeyMetadata"]["Arn"]
    tj = sm.describe_training_job(TrainingJobName=args.training_job)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    model_req, job_req = build_requests(args, account, kms_arn,
                                        tj["ModelArtifacts"]["S3ModelArtifacts"], tj["RoleArn"], stamp)
    print(json.dumps({"Model": model_req["ModelName"], "Image": model_req["PrimaryContainer"]["Image"],
                      "ModelData": model_req["PrimaryContainer"]["ModelDataUrl"],
                      "TransformJob": job_req["TransformJobName"],
                      "Output": job_req["TransformOutput"]["S3OutputPath"],
                      "Instance": args.instance}, indent=2))
    if args.dry_run:
        return
    Path("jobs").mkdir(exist_ok=True)
    Path(f"jobs/{job_req['TransformJobName']}.json").write_text(
        json.dumps({"model": model_req, "transform": job_req}, indent=2, default=str))

    sm.create_model(**model_req)
    print("Đã tạo Model:", model_req["ModelName"])
    sm.create_transform_job(**job_req)
    print("Đã tạo Batch Transform job:", job_req["TransformJobName"])
    print(f"Console: https://{REGION}.console.aws.amazon.com/sagemaker/home?region={REGION}"
          f"#/transform-jobs/{job_req['TransformJobName']}")
    if args.wait or args.compare:
        status = wait_job(sm, job_req["TransformJobName"])
        if status == "Completed" and args.compare:
            compare(s3, job_req["TransformJobName"], args.training_job)


if __name__ == "__main__":
    main()
