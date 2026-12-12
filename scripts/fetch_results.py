#!/usr/bin/env python3
"""Tải kết quả Training Job (output.tar.gz) từ S3 và in bảng kết quả / bảng so sánh.

Ví dụ:
    python3 scripts/fetch_results.py trash-baseline-20261213-083000
    python3 scripts/fetch_results.py <job_baseline> <job_improved_a>     # so sánh nhiều job

Kết quả được giải nén vào results/<tên job>/: metrics.json, test_predictions.csv
"""
import argparse
import json
import tarfile
from pathlib import Path

REGION = "us-east-1"


def download(job_name):
    import boto3
    session = boto3.Session(region_name=REGION)
    desc = session.client("sagemaker").describe_training_job(TrainingJobName=job_name)
    if desc["TrainingJobStatus"] != "Completed":
        raise SystemExit(f"{job_name} đang ở trạng thái {desc['TrainingJobStatus']}, chưa có kết quả")
    model_uri = desc["ModelArtifacts"]["S3ModelArtifacts"]  # s3://bucket/models/<job>/output/model.tar.gz
    bucket, key = model_uri[len("s3://"):].split("/", 1)
    out_key = key.rsplit("/", 1)[0] + "/output.tar.gz"

    dest = Path("results") / job_name
    dest.mkdir(parents=True, exist_ok=True)
    tar_path = dest / "output.tar.gz"
    session.client("s3").download_file(bucket, out_key, str(tar_path))
    with tarfile.open(tar_path) as tar:
        tar.extractall(dest, filter="data")
    tar_path.unlink()
    info = {"job": job_name, "billable_seconds": desc.get("BillableTimeInSeconds"),
            "model_artifact": model_uri}
    (dest / "job_info.json").write_text(json.dumps(info, indent=2))
    return dest


def load(job_name, local):
    dest = Path(local) if local else download(job_name)
    metrics = json.loads((dest / "metrics.json").read_text())
    info_file = dest / "job_info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    return metrics, info, dest


def print_single(name, m, info, dest):
    t = m["test"]
    cfg = m["config"]
    print(f"\n=== {name} ===")
    print(f"Cấu hình: freeze={cfg['freeze']} augment={cfg['augment']} head={cfg['head']} "
          f"epochs={cfg['epochs']} lr={cfg['lr']}")
    print(f"Tham số train được: {m['params_trainable']:,} / {m['params_total']:,}")
    print(f"Best val_acc: {m['best_val_acc']:.4f} (epoch {m['best_epoch']}) | "
          f"thời gian train: {m['train_seconds']} s | tính tiền: {info.get('billable_seconds', '?')} s")
    print(f"TEST accuracy: {t['accuracy']:.4f} | macro F1: {t['macro_f1']:.4f}")
    print(f"{'Lớp':<10}{'precision':>10}{'recall':>8}{'f1':>8}")
    for cls, v in t["per_class"].items():
        print(f"{cls:<10}{v['precision']:>10.3f}{v['recall']:>8.3f}{v['f1']:>8.3f}")
    labels = t["labels"]
    print("Confusion matrix (hàng = thật, cột = dự đoán):")
    print(" " * 10 + "".join(f"{l[:8]:>9}" for l in labels))
    for l, row in zip(labels, t["confusion_matrix"]):
        print(f"{l:<10}" + "".join(f"{v:>9}" for v in row))
    wrong = sum(sum(r) for r in t["confusion_matrix"]) - sum(t["confusion_matrix"][i][i] for i in range(len(labels)))
    print(f"Số ảnh test bị đoán sai: {wrong} | file chi tiết: {dest}/test_predictions.csv")


def print_compare(rows):
    print("\n=== So sánh ===")
    head = f"{'Job':<36}{'freeze':>8}{'aug':>5}{'train params':>14}{'val_acc':>9}{'test_acc':>10}{'macroF1':>9}{'train_s':>9}"
    print(head)
    for name, m, info in rows:
        c = m["config"]
        print(f"{name[:35]:<36}{c['freeze']:>8}{c['augment']:>5}{m['params_trainable']:>14,}"
              f"{m['best_val_acc']:>9.4f}{m['test']['accuracy']:>10.4f}{m['test']['macro_f1']:>9.4f}"
              f"{m['train_seconds']:>9}")
    classes = list(rows[0][1]["test"]["per_class"])
    print("\nRecall từng lớp:")
    print(f"{'Lớp':<10}" + "".join(f"{r[0][-15:]:>17}" for r in rows))
    for cls in classes:
        print(f"{cls:<10}" + "".join(f"{r[1]['test']['per_class'][cls]['recall']:>17.3f}" for r in rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+", help="Tên Training Job")
    p.add_argument("--local", nargs="*", help="Dùng thư mục kết quả có sẵn thay vì tải từ S3 (để thử)")
    args = p.parse_args()
    locals_ = args.local or [None] * len(args.jobs)
    rows = []
    for job, local in zip(args.jobs, locals_):
        m, info, dest = load(job, local)
        print_single(job, m, info, dest)
        rows.append((job, m, info))
    if len(rows) > 1:
        print_compare(rows)


if __name__ == "__main__":
    main()
