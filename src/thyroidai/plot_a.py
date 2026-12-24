"""Model A toplu doğrulama grafikleri ve özet tablo üreticisi (ham görüntü içermez)."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_run(folder: Path) -> tuple[dict, list[dict], dict]:
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
    completion = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
    return meta, history, completion


def plot_learning_curves(runs: list[tuple[str, Path]], output: Path, title: str) -> None:
    n = len(runs)
    fig, axes = plt.subplots(n, 2, figsize=(10.5, 3.3 * n), squeeze=False)
    for row_idx, (label, folder) in enumerate(runs):
        _, history, completion = load_run(folder)
        epochs = [r["epoch"] for r in history]
        best_epoch = completion["best_epoch"]

        for col_idx, (metric, ylabel) in enumerate((("loss", "Ağırlıklı Kayıp (Loss)"), ("macro_f1", "Macro-F1"))):
            ax = axes[row_idx][col_idx]
            ax.plot(epochs, [r["train"][metric] for r in history], marker="o", label="Eğitim")
            ax.plot(epochs, [r["validation"][metric] for r in history], marker="s", label="Doğrulama")
            ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"Seçilen (E{best_epoch})")
            ax.set_title(f"{label} · {ylabel}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.set_xticks(epochs)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_search_comparison(runs: list[tuple[str, Path]], output: Path) -> None:
    labels = []
    f1_scores = []
    recalls = []
    for label, folder in runs:
        _, history, completion = load_run(folder)
        best = history[completion["best_epoch"] - 1]["validation"]
        labels.append(label)
        f1_scores.append(best["macro_f1"])
        recalls.append(best["recall_malignant"])

    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4))
    b1 = ax.bar([i - width / 2 for i in x], f1_scores, width=width, label="Val Macro-F1")
    b2 = ax.bar([i + width / 2 for i in x], recalls, width=width, label="Val Malign Recall")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Skor")
    ax.set_title("Model A · Doğrulama Ayar Araması Karşılaştırması (Seed 42)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def summarize_seeds(folders: list[Path]) -> dict:
    rows = []
    for folder in folders:
        meta, history, completion = load_run(folder)
        best = history[completion["best_epoch"] - 1]["validation"]
        rows.append({
            "seed": meta["seed"],
            "best_epoch": completion["best_epoch"],
            "epochs_ran": completion["epochs_ran"],
            "seconds": completion["total_seconds"],
            "metrics": best,
        })
    keys = ("macro_f1", "accuracy", "balanced_accuracy", "precision_malignant", "recall_malignant", "specificity", "roc_auc")
    agg = {}
    for key in keys:
        vals = [r["metrics"][key] for r in rows if r["metrics"][key] is not None]
        if vals:
            agg[key] = {
                "mean": round(mean(vals), 4),
                "sample_std": round(stdev(vals), 4) if len(vals) > 1 else 0.0,
            }
    return {"runs": rows, "summary": agg}


def main():
    parser = argparse.ArgumentParser(description="Model A toplu grafik ve özet üreticisi")
    parser.add_argument("--curves", nargs="+", help="etiket=dizin çiftleri (ör. A1=runs/a1-42)")
    parser.add_argument("--search-bars", nargs="+", help="etiket=dizin çiftleri (A1/A2/A3)")
    parser.add_argument("--seed-summary", nargs="+", type=Path, help="Üç final seed dizini")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="ThyroidAI · Model A Eğitim ve Doğrulama Eğrileri")
    args = parser.parse_args()

    def parse_pairs(items):
        pairs = []
        for item in items:
            label, path = item.split("=", 1)
            pairs.append((label, Path(path)))
        return pairs

    if args.curves:
        plot_learning_curves(parse_pairs(args.curves), args.output, args.title)
        print(f"Grafik kaydedildi: {args.output}")
    elif args.search_bars:
        plot_search_comparison(parse_pairs(args.search_bars), args.output)
        print(f"Grafik kaydedildi: {args.output}")
    elif args.seed_summary:
        summary = summarize_seeds(args.seed_summary)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        parser.error("--curves, --search-bars veya --seed-summary belirtilmelidir.")


if __name__ == "__main__":
    main()
