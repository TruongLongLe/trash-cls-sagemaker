"""Phân tích lỗi mô hình Cải tiến A trên 300 ảnh test (tuần 4).

Đầu vào: kết quả Batch Transform tuần 3 (batch_predictions.csv), kết quả baseline tuần 2,
ảnh gốc trên S3 (dataset/test/<lớp>/<file>) và file .out của Batch Transform (xác suất 5 lớp).

Đầu ra (results/error-analysis-<stamp>/):
  per_class_metrics.csv   precision / recall / F1 từng lớp
  misclassified.csv       33 ảnh sai: nhãn thật, nhãn dự đoán, xác suất, baseline có sai không,
                          cột `nguyen_nhan` để nhóm điền sau khi xem ảnh
  misclassified/          ảnh sai đã tải về, tên <thật>__<dự đoán>__<file>
  fig_confusion_matrix.png, fig_per_class_pr.png, fig_confidence.png, fig_misclassified_grid.png
  report.md               tóm tắt số liệu

Chỉ đọc S3, không tạo tài nguyên nào, gần như không tốn tiền.

Ví dụ (CloudShell, thư mục gốc repo):
  pip install --user matplotlib pillow
  python3 scripts/error_analysis.py
  python3 scripts/error_analysis.py --local-dir ~/trashnet_test   # dùng ảnh có sẵn trên máy, không cần S3
"""
import argparse
import csv
import io
import json
import time
from collections import Counter
from pathlib import Path

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]
BUCKET = "trash-cls-026262619349"
BATCH_JOB = "trash-bt-v2-20261222-083822"
PRED_CSV = f"evidence/week-3/{BATCH_JOB}/batch_predictions.csv"
BASELINE_CSV = "evidence/week-2/results/trash-baseline-20261212-144018/test_predictions.csv"

# Màu theo bảng màu tham chiếu (đã kiểm tra mù màu): xanh = slot 1, cam = slot 2
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def read_preds(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["confidence"] = float(r["confidence"])
        r["correct"] = int(r["correct"])
    return rows


def metrics(rows):
    cm = {(t, p): 0 for t in CLASSES for p in CLASSES}
    for r in rows:
        cm[(r["true"], r["pred"])] += 1
    per = []
    for c in CLASSES:
        tp = cm[(c, c)]
        fp = sum(cm[(t, c)] for t in CLASSES if t != c)
        fn = sum(cm[(c, p)] for p in CLASSES if p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per.append({"lop": c, "precision": round(prec, 4), "recall": round(rec, 4),
                    "f1": round(f1, 4), "support": tp + fn, "tp": tp, "fp": fp, "fn": fn})
    return cm, per


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_confusion(cm, out, plt):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    m = [[cm[(t, p)] for p in CLASSES] for t in CLASSES]
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=60)
    for i in range(5):
        for j in range(5):
            v = m[i][j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                    color="#ffffff" if v > 30 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(5), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel("Nhãn dự đoán", color=INK2)
    ax.set_ylabel("Nhãn thật", color=INK2)
    ax.tick_params(colors=INK2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_confusion_matrix.png")
    plt.close(fig)


def fig_pr(per, out, plt):
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    x = range(len(CLASSES))
    w = 0.36
    for k, (key, color, label) in enumerate([("precision", BLUE, "Precision"),
                                              ("recall", ORANGE, "Recall")]):
        xs = [i + (k - 0.5) * (w + 0.02) for i in x]
        vals = [p[key] for p in per]
        ax.bar(xs, vals, width=w, color=color, label=label)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(list(x), CLASSES)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("Giá trị", color=INK2)
    style(ax)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(out / "fig_per_class_pr.png")
    plt.close(fig)


def fig_confidence(rows, out, plt):
    """Hai biểu đồ chung trục x: ảnh đúng (trên) và ảnh sai (dưới), mỗi biểu đồ một thang y riêng
    để 33 ảnh sai không bị che bởi 267 ảnh đúng."""
    right = [r["confidence"] for r in rows if r["correct"]]
    wrong = [r["confidence"] for r in rows if not r["correct"]]
    lo = min(0.4, min(r["confidence"] for r in rows))
    bins = [lo + 0.05 * i for i in range(int(round((1.0 - lo) / 0.05)) + 1)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.6), dpi=150, sharex=True)
    for ax, vals, color, label in [(a1, right, BLUE, f"Dự đoán đúng ({len(right)} ảnh)"),
                                   (a2, wrong, ORANGE, f"Dự đoán sai ({len(wrong)} ảnh)")]:
        ax.hist(vals, bins=bins, color=color, rwidth=0.9)
        ax.set_title(label, loc="left", fontsize=10, color=INK)
        ax.set_ylabel("Số ảnh", color=INK2)
        style(ax)
    a2.set_xlabel("Độ tin cậy của nhãn dự đoán", color=INK2)
    fig.tight_layout()
    fig.savefig(out / "fig_confidence.png")
    plt.close(fig)


def fig_grid(wrong, img_dir, out, plt):
    from PIL import Image, ImageOps
    cols = 6
    nrows = (len(wrong) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(cols * 2.3, nrows * 2.25), dpi=130)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, wrong):
        p = img_dir / r["saved_as"]
        if p.exists():
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            im.thumbnail((320, 320))
            ax.imshow(im)
        ax.set_title(f"{r['filename']}\n{r['true']} → {r['pred']} ({r['confidence']:.2f})",
                     fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_misclassified_grid.png")
    plt.close(fig)


def fetch_probs(s3, rows):
    """Đọc xác suất 5 lớp từ file .out của Batch Transform cho các ảnh sai."""
    for r in rows:
        key = f"batch/{BATCH_JOB}/{r['true']}/{r['filename']}.out"
        try:
            d = json.loads(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read())
            probs = d.get("probs", {})
            if isinstance(probs, list):
                probs = dict(zip(CLASSES, probs))
            r["p_true"] = round(float(probs.get(r["true"], 0)), 4)
            ranked = sorted(probs.items(), key=lambda kv: -float(kv[1]))
            r["top2"] = f"{ranked[1][0]} ({float(ranked[1][1]):.2f})" if len(ranked) > 1 else ""
        except Exception as e:  # noqa: BLE001 - thiếu file .out thì vẫn chạy tiếp
            r["p_true"], r["top2"] = "", ""
            print(f"  không đọc được {key}: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", default=PRED_CSV)
    ap.add_argument("--baseline", default=BASELINE_CSV)
    ap.add_argument("--local-dir", help="thư mục ảnh test có sẵn (<lớp>/<file>), bỏ qua tải từ S3")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"

    out = Path(args.out or f"results/error-analysis-{time.strftime('%Y%m%d-%H%M%S')}")
    img_dir = out / "misclassified"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = read_preds(args.pred)
    cm, per = metrics(rows)
    acc = sum(r["correct"] for r in rows) / len(rows)
    macro = {k: sum(p[k] for p in per) / len(per) for k in ("precision", "recall", "f1")}
    print(f"1. {len(rows)} ảnh, accuracy {acc:.4f}, macro P/R/F1 "
          f"{macro['precision']:.4f}/{macro['recall']:.4f}/{macro['f1']:.4f}")
    print(f"  {'lớp':<11}{'precision':>10}{'recall':>8}{'f1':>8}{'sai (FN)':>10}{'nhận nhầm (FP)':>16}")
    for p in per:
        print(f"  {p['lop']:<11}{p['precision']:>10.4f}{p['recall']:>8.4f}{p['f1']:>8.4f}"
              f"{p['fn']:>10}{p['fp']:>16}")

    wrong = [r for r in rows if not r["correct"]]
    pairs = Counter((r["true"], r["pred"]) for r in wrong)
    print(f"2. {len(wrong)} ảnh sai, các cặp nhầm lẫn:")
    for (t, p), n in pairs.most_common():
        print(f"  {t:>9} → {p:<9} {n}")

    base = {r["filename"]: r for r in read_preds(args.baseline)} if Path(args.baseline).exists() else {}
    for r in wrong:
        r["baseline_sai"] = ("có" if not base[r["filename"]]["correct"] else "không") if r["filename"] in base else ""
    base_wrong = {f for f, r in base.items() if not r["correct"]}
    fixed = len(base_wrong - {r["filename"] for r in wrong})
    new = len({r["filename"] for r in wrong} - base_wrong)
    if base:
        print(f"3. So với baseline: baseline sai {len(base_wrong)} ảnh; Cải tiến A sửa được {fixed}, "
              f"sai mới {new}, cả hai cùng sai {len(wrong) - new}")

    wrong.sort(key=lambda r: (-pairs[(r["true"], r["pred"])], r["true"], r["pred"], -r["confidence"]))
    for r in wrong:
        r["saved_as"] = f"{r['true']}__{r['pred']}__{r['filename']}"
    print("4. Lấy ảnh sai và xác suất ...")
    if args.local_dir:
        import shutil
        for r in wrong:
            src = Path(args.local_dir).expanduser() / r["true"] / r["filename"]
            if src.exists():
                shutil.copy(src, img_dir / r["saved_as"])
            else:
                print(f"  thiếu ảnh {src}")
        for r in wrong:
            r["p_true"], r["top2"] = "", ""
    else:
        import boto3
        s3 = boto3.client("s3")
        for r in wrong:
            s3.download_file(BUCKET, f"dataset/test/{r['true']}/{r['filename']}", str(img_dir / r["saved_as"]))
        fetch_probs(s3, wrong)
    high = [r for r in wrong if r["confidence"] >= 0.9]
    print(f"  {len(wrong)} ảnh đã lưu vào {img_dir}/; {len(high)} ảnh sai với độ tin cậy ≥ 0,90")

    with open(out / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)
    with open(out / "misclassified.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["filename", "true", "pred", "confidence", "p_true", "top2", "baseline_sai", "nguyen_nhan"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in wrong:
            w.writerow({**r, "nguyen_nhan": ""})

    print("5. Vẽ biểu đồ ...")
    fig_confusion(cm, out, plt)
    fig_pr(per, out, plt)
    fig_confidence(rows, out, plt)
    fig_grid(wrong, img_dir, out, plt)

    rep = ["# Phân tích lỗi – Cải tiến A trên 300 ảnh test", "",
           f"- Accuracy: **{acc:.4f}** ({len(rows) - len(wrong)}/{len(rows)})",
           f"- Macro precision / recall / F1: {macro['precision']:.4f} / {macro['recall']:.4f} / {macro['f1']:.4f}",
           "", "| Lớp | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    rep += [f"| {p['lop']} | {p['precision']:.4f} | {p['recall']:.4f} | {p['f1']:.4f} | {p['support']} |" for p in per]
    rep += ["", f"## {len(wrong)} ảnh sai theo cặp nhầm lẫn", "", "| Thật → Dự đoán | Số ảnh |", "|---|---|"]
    rep += [f"| {t} → {p} | {n} |" for (t, p), n in pairs.most_common()]
    rep += ["", f"- Ảnh sai với độ tin cậy ≥ 0,90: {len(high)}"]
    if base:
        rep += [f"- Baseline sai {len(base_wrong)} ảnh; Cải tiến A sửa được {fixed}, sai mới {new}, "
                f"cả hai cùng sai {len(wrong) - new}"]
    (out / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"\nĐã lưu kết quả vào {out}/")


if __name__ == "__main__":
    main()
