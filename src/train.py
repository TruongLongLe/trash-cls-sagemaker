#!/usr/bin/env python3
"""Huấn luyện ResNet18 (transfer learning) phân loại 5 lớp rác TrashNet trên SageMaker.

Chạy trong container (Bring Your Own Container). SageMaker sẽ:
  - chép dữ liệu S3 vào /opt/ml/input/data/{train,val,test}/<lớp>/*.jpg
  - ghi hyperparameters vào /opt/ml/input/config/hyperparameters.json
  - sau khi script xong, nén /opt/ml/model thành model.tar.gz và /opt/ml/output/data thành output.tar.gz

Hyperparameters chính:
  freeze   all | layer4 | none   (all = baseline, chỉ train lớp cuối)
  augment  0 | 1                 (tăng cường dữ liệu cho tập train)
  head     linear | mlp
  epochs, batch_size, lr, backbone_lr_factor, patience, seed, num_workers, pretrained

Chạy thử ngoài SageMaker:
  python train.py --sm-root /tmp/fake_opt_ml --epochs 1 --pretrained 0
"""
import argparse
import csv
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import build_model, count_params  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sm-root", default=os.environ.get("SM_ROOT", "/opt/ml"),
                   help="Thư mục gốc kiểu SageMaker (mặc định /opt/ml)")
    p.add_argument("--freeze", default="all", choices=["all", "layer4", "none"])
    p.add_argument("--augment", type=int, default=0)
    p.add_argument("--head", default="linear", choices=["linear", "mlp"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone_lr_factor", type=float, default=0.1,
                   help="Learning rate của layer4 = lr * hệ số này (khi fine-tune)")
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=3,
                   help="Dừng sớm nếu val_acc không tăng sau số epoch này")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--pretrained", type=int, default=1)
    # SageMaker gọi container kèm đối số "train": parse_known_args để bỏ qua nó
    args, _ = p.parse_known_args()

    # Ghi đè bằng hyperparameters SageMaker truyền vào (mọi giá trị đều là chuỗi)
    hp_file = Path(args.sm_root) / "input/config/hyperparameters.json"
    if hp_file.exists():
        hp = json.loads(hp_file.read_text())
        for key, value in hp.items():
            key = key.replace("-", "_")
            if not hasattr(args, key):
                print(f"[cảnh báo] bỏ qua hyperparameter lạ: {key}")
                continue
            current = getattr(args, key)
            setattr(args, key, type(current)(value) if current is not None else value)
    return args


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def build_transforms(augment):
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    if not augment:
        return eval_tf, eval_tf
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Một vòng qua dữ liệu. Có optimizer thì là train, không có thì là đánh giá."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            count += labels.size(0)
    return total_loss / count, correct / count


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, probs = [], []
    for images, _ in loader:
        out = torch.softmax(model(images.to(device)), dim=1)
        conf, pred = out.max(1)
        preds += pred.tolist()
        probs += conf.tolist()
    return preds, probs


def classification_report(y_true, y_pred, classes):
    n = len(classes)
    cm = [[0] * n for _ in range(n)]  # cm[thật][dự đoán]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    per_class = {}
    for i, name in enumerate(classes):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": round(precision, 4), "recall": round(recall, 4),
                           "f1": round(f1, 4), "support": sum(cm[i])}
    accuracy = sum(cm[i][i] for i in range(n)) / len(y_true)
    macro_f1 = sum(v["f1"] for v in per_class.values()) / n
    return {"accuracy": round(accuracy, 4), "macro_f1": round(macro_f1, 4),
            "per_class": per_class, "confusion_matrix": cm, "labels": classes}


def main():
    args = parse_args()
    root = Path(args.sm_root)
    data_dir = root / "input/data"
    model_dir = root / "model"
    out_dir = root / "output/data"
    model_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = torch.device("cpu")
    print("Cấu hình:", json.dumps(vars(args), ensure_ascii=False))

    train_tf, eval_tf = build_transforms(args.augment)
    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tf)
    classes = train_ds.classes
    assert val_ds.classes == classes == test_ds.classes, "Các tập có danh sách lớp khác nhau"
    print(f"Lớp: {classes} | train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, generator=g)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.num_workers)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, num_workers=args.num_workers)

    model = build_model(len(classes), head=args.head, freeze=args.freeze,
                        pretrained=bool(args.pretrained)).to(device)
    total, trainable = count_params(model)
    print(f"Tham số: tổng={total:,} train được={trainable:,}")

    head_params = [p for n, p in model.named_parameters() if n.startswith("fc.") and p.requires_grad]
    body_params = [p for n, p in model.named_parameters() if not n.startswith("fc.") and p.requires_grad]
    groups = [{"params": head_params, "lr": args.lr}]
    if body_params:
        groups.append({"params": body_params, "lr": args.lr * args.backbone_lr_factor})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc, best_epoch, stale, history = -1.0, 0, 0, []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc})
        # Dòng này được CloudWatch đọc qua MetricDefinitions, giữ nguyên định dạng
        print(f"epoch={epoch}; train_loss={tr_loss:.4f}; train_acc={tr_acc:.4f}; "
              f"val_loss={va_loss:.4f}; val_acc={va_acc:.4f}; time={time.time() - t0:.1f}s")
        if va_acc > best_acc:
            best_acc, best_epoch, stale = va_acc, epoch, 0
            torch.save(model.state_dict(), model_dir / "model.pth")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"Dừng sớm ở epoch {epoch}: val_acc không tăng sau {args.patience} epoch")
                break
    train_seconds = time.time() - start
    print(f"best_val_acc={best_acc:.4f}; best_epoch={best_epoch}; train_seconds={train_seconds:.0f}")

    # Đánh giá tập test MỘT lần với mô hình tốt nhất theo val
    model.load_state_dict(torch.load(model_dir / "model.pth", map_location=device))
    y_pred, conf = predict(model, test_dl, device)
    y_true = [label for _, label in test_ds.samples]
    report = classification_report(y_true, y_pred, classes)
    print(f"test_acc={report['accuracy']:.4f}; test_macro_f1={report['macro_f1']:.4f}")
    for name, m in report["per_class"].items():
        print(f"  {name:<10} precision={m['precision']:.3f} recall={m['recall']:.3f} f1={m['f1']:.3f}")

    config = {k: v for k, v in vars(args).items() if k != "sm_root"}
    config.update({"classes": classes, "img_size": IMG_SIZE,
                   "mean": IMAGENET_MEAN, "std": IMAGENET_STD})
    (model_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

    metrics = {"config": config, "best_val_acc": round(best_acc, 4), "best_epoch": best_epoch,
               "train_seconds": round(train_seconds), "params_total": total,
               "params_trainable": trainable, "history": history, "test": report}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    with open(out_dir / "test_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "true", "pred", "confidence", "correct"])
        for (path, t), p, c in zip(test_ds.samples, y_pred, conf):
            w.writerow([Path(path).name, classes[t], classes[p], f"{c:.4f}", int(t == p)])
    wrong = sum(1 for t, p in zip(y_true, y_pred) if t != p)
    print(f"Đã lưu model.pth, config.json, metrics.json, test_predictions.csv ({wrong} ảnh test bị đoán sai)")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        msg = traceback.format_exc()
        print(msg, file=sys.stderr)
        failure = Path(os.environ.get("SM_ROOT", "/opt/ml")) / "output/failure"
        try:
            failure.parent.mkdir(parents=True, exist_ok=True)
            failure.write_text(msg)  # SageMaker hiển thị nội dung này làm lý do thất bại
        except OSError:
            pass
        sys.exit(1)
