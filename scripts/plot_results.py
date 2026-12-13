"""Vẽ biểu đồ so sánh các Training Job từ thư mục results/ (do fetch_results.py tạo ra).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Bảng màu: xanh dương cho job thứ nhất, cam cho job thứ hai (thứ tự cố định).
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def label_of(m):
    """Tên ngắn cho chú thích; cấu hình chi tiết được giải thích trong báo cáo."""
    c = m["config"]
    head = c.get("head", "linear")
    if c["freeze"] == "all" and not c["augment"] and head == "linear":
        return "Baseline"
    if c["freeze"] == "layer4" and c["augment"] and head == "linear":
        return "Cải tiến A"
    if c["freeze"] == "layer4" and c["augment"]:
        return "Cải tiến B"
    return f"freeze={c['freeze']}, aug={c['augment']}, head={head}"


def load(results_dir):
    jobs = []
    for f in sorted(Path(results_dir).glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        m["job"] = f.parent.name
        m["label"] = label_of(m)
        jobs.append(m)
    if not jobs:
        raise SystemExit(f"Không tìm thấy */metrics.json trong {results_dir}")
    # baseline trước, các bản cải tiến sau (giữ màu cố định theo vai trò)
    jobs.sort(key=lambda m: (m["label"] != "Baseline", m["label"], m["job"]))
    return jobs


def plot_learning_curve(jobs, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in [(axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")]:
        for i, m in enumerate(jobs):
            ep = [h["epoch"] for h in m["history"]]
            color = SERIES[i]
            ax.plot(ep, [h[f"train_{key}"] for h in m["history"]], color=color, lw=2,
                    marker="o", ms=5, label=f"{m['label']} (train)")
            ax.plot(ep, [h[f"val_{key}"] for h in m["history"]], color=color, lw=2, ls="--",
                    marker="s", ms=5, label=f"{m['label']} (val)")
            best = m["best_epoch"]
            bv = m["history"][best - 1][f"val_{key}"]
            if key == "acc":
                ax.text(0.98, 0.04 + 0.08 * (len(jobs) - 1 - i), f"{m['label']}: best val {bv:.3f} (epoch {best})",
                        transform=ax.transAxes, ha="right", va="bottom", color=INK,
                        fontsize=9.5, fontweight="bold")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, max(len(m["history"]) for m in jobs) + 1))
    axes[1].set_ylim(0.4, 1.0)
    # Chú thích tách 2 ý: màu = mô hình, kiểu đường = train/val
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color=SERIES[i], label=m["label"]) for i, m in enumerate(jobs)]
    handles += [Line2D([], [], color=INK2, lw=2, marker="o", ms=5, label="Train"),
                Line2D([], [], color=INK2, lw=2, ls="--", marker="s", ms=5, label="Val")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.1),
               labelcolor=INK, handlelength=2.6, columnspacing=1.6)
    fig.savefig(out / "15_learning_curve.png")
    plt.close(fig)


def plot_confusion(jobs, out):
    fig, axes = plt.subplots(1, len(jobs), figsize=(5.2 * len(jobs), 4.6))
    axes = [axes] if len(jobs) == 1 else axes
    for ax, m in zip(axes, jobs):
        t = m["test"]
        labels, cm = t["labels"], t["confusion_matrix"]
        n = len(labels)
        ax.imshow(cm, cmap=BLUES, vmin=0, vmax=max(max(r) for r in cm))
        vmax = max(max(r) for r in cm)
        for r in range(n):
            for c in range(n):
                v = cm[r][c]
                ax.text(c, r, str(v), ha="center", va="center", fontsize=11,
                        color="#ffffff" if v > vmax * 0.55 else INK,
                        fontweight="bold" if r == c else "normal")
        ax.set_xticks(range(n), labels, rotation=30, ha="right")
        ax.set_yticks(range(n), labels)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        wrong = sum(cm[r][c] for r in range(n) for c in range(n) if r != c)
        ax.set_title(f"{m['label']} (acc {t['accuracy']:.4f}, sai {wrong}/{sum(map(sum, cm))})",
                     loc="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "16_confusion_matrix.png")
    plt.close(fig)


def plot_recall(jobs, out):
    labels = jobs[0]["test"]["labels"]
    n, k = len(labels), len(jobs)
    width = 0.8 / k
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, m in enumerate(jobs):
        xs = [x + (i - (k - 1) / 2) * width for x in range(n)]
        vals = [m["test"]["per_class"][c]["recall"] for c in labels]
        ax.bar(xs, vals, width=width - 0.03, color=SERIES[i], label=m["label"])
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(n), labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Recall")
    ax.grid(axis="x", visible=False)
    ax.set_title("Recall từng lớp", loc="left", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=k, labelcolor=INK)
    fig.savefig(out / "17_per_class_recall.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    candidates = [here / "results", here.parent / "evidence" / "week-2" / "results",
                  here.parent / "results", Path.cwd() / "results"]
    default_results = next((c for c in candidates if c.exists()), candidates[0])
    ap.add_argument("--results", default=str(default_results))
    ap.add_argument("--out", default=str(here / "figures" if default_results == candidates[0] else here.parent / "figures"))
    a = ap.parse_args()
    jobs = load(a.results)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_learning_curve(jobs, out)
    plot_confusion(jobs, out)
    plot_recall(jobs, out)
    for m in jobs:
        print(f"{m['job']}: {m['label']} | test_acc={m['test']['accuracy']:.4f} "
              f"macro_f1={m['test']['macro_f1']:.4f}")
    print(f"Đã lưu 3 hình vào {out}/")


if __name__ == "__main__":
    main()