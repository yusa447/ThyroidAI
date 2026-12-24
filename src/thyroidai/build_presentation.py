"""Generate the 12-slide FET312 ThyroidAI final presentation (.pptx, .html) and speaker script.

Visual identity: warm editorial parchment palette inspired by the user's reference video
(parchment #F5EFE6, card #FBF8F3, ink #1D1B18, terracotta #D96B4B, teal #1F5B73, green #356847).
Privacy guarantee: strictly aggregate verified metrics; zero raw clinical images, patient IDs, or filenames.
"""

import base64
import html as html_lib
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


# ── Palette (warm editorial paper / parchment) ────────────────────────────────
HEX = {
    "bg": "#F5EFE6",
    "bg_deep": "#EBE2D3",
    "card": "#FBF8F3",
    "ink": "#1D1B18",
    "muted": "#5C554C",
    "border": "#D6CBB9",
    "grid": "#E4DACB",
    "terra": "#D96B4B",
    "terra_dark": "#A84A2E",
    "teal": "#1F5B73",
    "green": "#356847",
    "amber": "#C48A2C",
    "cream_text": "#FBF8F3",
}


def rgb(key: str) -> RGBColor:
    h = HEX[key].lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# Typography (installed Windows fonts; HTML loads web fonts with these exact fallbacks)
FONT_SERIF = "Georgia"
FONT_SANS = "Segoe UI"
FONT_MONO = "Cascadia Mono"

# Output paths
ROOT = Path(__file__).resolve().parents[2]
SCRATCH_CHARTS = Path(
    r"C:\Users\tekde\.gemini\antigravity\brain\265ff867-0b63-4e5d-8831-25d7ab873024\scratch\pres_charts"
)
OUT_DIR = ROOT / "docs" / "final"
PPTX_PATH = OUT_DIR / "ThyroidAI_FET312_Sunum.pptx"
HTML_PATH = OUT_DIR / "ThyroidAI_FET312_Sunum.html"
SCRIPT_PATH = OUT_DIR / "SUNUM_KONUSMA_METNI.md"

# Verified Model A manual search table (from docs/model-a/DENEY_GUNLUGU.md)
MODEL_A_SEARCH = [
    {"id": "A1", "blocks": "32→64→128", "params": 93_730, "lr": "1e-3", "ep": "2 / 6", "f1": 0.5828, "loss": 0.6654, "acc": 0.6378, "rec": 0.5209, "auc": 0.6429, "selected": False},
    {"id": "A2", "blocks": "32→64→128→256", "params": 389_410, "lr": "1e-3", "ep": "4 / 8", "f1": 0.6186, "loss": 0.6626, "acc": 0.7358, "rec": 0.3439, "auc": 0.6894, "selected": True},
    {"id": "A3", "blocks": "32→64→128→256", "params": 389_410, "lr": "3e-4", "ep": "1 / 5", "f1": 0.6028, "loss": 0.6684, "acc": 0.7013, "rec": 0.3857, "auc": 0.6590, "selected": False},
]


def fmt_tr(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}f}".replace(".", ",")


def fmt_pct(v: float, digits: int = 2) -> str:
    return f"%{v * 100:.{digits}f}".replace(".", ",")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ── Matplotlib chart helpers ──────────────────────────────────────────────────
def setup_mpl():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "figure.facecolor": HEX["bg"],
        "axes.facecolor": HEX["card"],
        "axes.edgecolor": HEX["border"],
        "axes.linewidth": 1.0,
        "axes.labelcolor": HEX["ink"],
        "axes.titlecolor": HEX["ink"],
        "xtick.color": HEX["muted"],
        "ytick.color": HEX["muted"],
        "text.color": HEX["ink"],
        "grid.color": HEX["grid"],
        "grid.linewidth": 0.8,
        "savefig.facecolor": HEX["bg"],
        "savefig.dpi": 300,
    })


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(HEX["border"])
    ax.spines["bottom"].set_color(HEX["border"])
    ax.grid(axis="y", color=HEX["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def build_charts(data: dict) -> dict[str, Path]:
    setup_mpl()
    SCRATCH_CHARTS.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Baseline C search chart
    bval = data["baseline_val"]
    c_rows = bval["logistic_search"]
    maj_f1 = bval["majority"]["validation"]["macro_f1"]
    maj_acc = bval["majority"]["validation"]["accuracy"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.8))
    labels_c = [f"C = {str(r['C']).replace('.', ',')}" for r in c_rows]
    x = np.arange(len(labels_c))
    f1s = [r["validation"]["macro_f1"] for r in c_rows]
    recs = [r["validation"]["recall_malignant"] for r in c_rows]
    accs = [r["validation"]["accuracy"] for r in c_rows]

    ax = axes[0]
    style_ax(ax)
    colors = [HEX["terra"], HEX["teal"], "#8C8377"]
    bars = ax.bar(x, f1s, width=0.58, color=colors, edgecolor=HEX["ink"], linewidth=0.7, zorder=3)
    ax.axhline(maj_f1, color=HEX["ink"], linestyle="--", linewidth=1.3, label=f"Çoğunluk ({fmt_tr(maj_f1, 3)})")
    for b, v in zip(bars, f1s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.014, fmt_tr(v, 4), ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x, labels_c)
    ax.set_ylim(0.32, 0.72)
    ax.set_title("Doğrulama Macro-F1", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)

    ax = axes[1]
    style_ax(ax)
    w = 0.34
    b1 = ax.bar(x - w / 2, [v * 100 for v in accs], width=w, color=HEX["teal"], edgecolor=HEX["ink"], linewidth=0.6, label="Doğruluk (%)")
    b2 = ax.bar(x + w / 2, [v * 100 for v in recs], width=w, color=HEX["amber"], edgecolor=HEX["ink"], linewidth=0.6, label="Malign Recall (%)")
    ax.axhline(maj_acc * 100, color=HEX["ink"], linestyle="--", linewidth=1.2, label=f"Çoğunluk Acc (%{maj_acc*100:.1f}".replace(".", ",") + ")")
    for b, v in zip(b1, accs):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1.2, f"{v*100:.1f}".replace(".", ","), ha="center", va="bottom", fontsize=8)
    for b, v in zip(b2, recs):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1.2, f"{v*100:.1f}".replace(".", ","), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels_c)
    ax.set_ylim(0, 88)
    ax.set_title("Doğruluk ve Malign Duyarlılığı (%)", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

    fig.tight_layout(pad=1.5)
    fig.subplots_adjust(bottom=0.23)
    p = SCRATCH_CHARTS / "chart_baseline_c.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    paths["baseline_c"] = p

    # 2. Model A manual search (A1 / A2 / A3)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    style_ax(ax)
    ids = [r["id"] for r in MODEL_A_SEARCH]
    x = np.arange(len(ids))
    w = 0.35
    b_f1 = ax.bar(x - w / 2, [r["f1"] for r in MODEL_A_SEARCH], width=w,
                  color=[HEX["teal"], HEX["terra"], HEX["teal"]], edgecolor=HEX["ink"], linewidth=0.7, label="Val Macro-F1")
    b_auc = ax.bar(x + w / 2, [r["auc"] for r in MODEL_A_SEARCH], width=w,
                   color=["#8BA9B5", HEX["amber"], "#8BA9B5"], edgecolor=HEX["ink"], linewidth=0.7, label="Val ROC-AUC")
    for b, r in zip(b_f1, MODEL_A_SEARCH):
        ax.text(b.get_x() + b.get_width() / 2, r["f1"] + 0.012, fmt_tr(r["f1"], 4), ha="center", va="bottom", fontsize=9, fontweight="bold")
    for b, r in zip(b_auc, MODEL_A_SEARCH):
        ax.text(b.get_x() + b.get_width() / 2, r["auc"] + 0.012, fmt_tr(r["auc"], 4), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, ["A1\n3 blok · 1e-3", "A2 (Seçilen)\n4 blok · 1e-3", "A3\n4 blok · 3e-4"])
    ax.set_ylim(0.45, 0.78)
    ax.set_title("Model A · Manuel Ayar Araması (Seed 42)", fontsize=12, fontweight="bold", pad=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(pad=1.4)
    p = SCRATCH_CHARTS / "chart_model_a_search.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    paths["model_a_search"] = p

    # 3. Model A 3-seed learning curves (2 rows x 3 cols)
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 4.35), sharex=False)
    for col, (seed, folder) in enumerate(((42, "a2-42"), (123, "final-123"), (2026, "final-2026"))):
        hist = data["a_hist"][seed]
        best_ep = data["a_comp"][seed]["best_epoch"]
        eps = [r["epoch"] for r in hist]

        ax_l = axes[0, col]
        style_ax(ax_l)
        ax_l.plot(eps, [r["train"]["loss"] for r in hist], marker="o", ms=4, lw=2.2, color=HEX["teal"], label="Eğitim")
        ax_l.plot(eps, [r["validation"]["loss"] for r in hist], marker="s", ms=4, lw=2.2, color=HEX["terra"], label="Doğrulama")
        ax_l.axvline(best_ep, color=HEX["muted"], ls="--", lw=1.2, label=f"Seçilen (E{best_ep})")
        ax_l.set_title(f"Seed {seed} · Kayıp", fontsize=11, fontweight="bold", pad=8)
        ax_l.set_ylim(0.58, 1.06)
        ax_l.set_xticks(eps)
        if col == 0:
            ax_l.set_ylabel("Ağırlıklı Kayıp")
            ax_l.legend(frameon=False, fontsize=8, loc="upper left")

        ax_f = axes[1, col]
        style_ax(ax_f)
        ax_f.plot(eps, [r["train"]["macro_f1"] for r in hist], marker="o", ms=4, lw=2.2, color=HEX["teal"], label="Eğitim")
        ax_f.plot(eps, [r["validation"]["macro_f1"] for r in hist], marker="s", ms=4, lw=2.2, color=HEX["terra"], label="Doğrulama")
        ax_f.axvline(best_ep, color=HEX["muted"], ls="--", lw=1.2)
        bval_f1 = hist[best_ep - 1]["validation"]["macro_f1"]
        ax_f.annotate(
            f"E{best_ep}: {fmt_tr(bval_f1, 4)}", xy=(best_ep, bval_f1), xytext=(best_ep + 0.18, 0.70),
            fontsize=8.2, fontweight="bold", color=HEX["terra_dark"],
            bbox=dict(boxstyle="round,pad=0.18", fc=HEX["card"], ec="none", alpha=0.95),
        )
        ax_f.set_title(f"Seed {seed} · Macro-F1", fontsize=11, fontweight="bold", pad=8)
        ax_f.set_xlabel("Epoch")
        ax_f.set_ylim(0.18, 0.74)
        ax_f.set_xticks(eps)
        if col == 0:
            ax_f.set_ylabel("Macro-F1")

    fig.tight_layout(pad=1.2, h_pad=1.35, w_pad=1.1)
    p = SCRATCH_CHARTS / "chart_model_a_curves.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    paths["model_a_curves"] = p

    # 4. Model B Seed 42 learning curves (B1 / B2 / B3)
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 4.35), sharex=False)
    for col, (sc, title_sc) in enumerate((("b1", "B1 · Yalnız fc"), ("b2", "B2 · layer4 + fc"), ("b3", "B3 · Tüm ağ"))):
        hist = data["b42_hist"][sc]
        best_ep = data["b42_comp"][sc]["best_epoch"]
        eps = [r["epoch"] for r in hist]

        ax_l = axes[0, col]
        style_ax(ax_l)
        ax_l.plot(eps, [r["train"]["loss"] for r in hist], marker="o", ms=4, lw=2.2, color=HEX["teal"], label="Eğitim")
        ax_l.plot(eps, [r["validation"]["loss"] for r in hist], marker="s", ms=4, lw=2.2, color=HEX["terra"], label="Doğrulama")
        ax_l.axvline(best_ep, color=HEX["muted"], ls="--", lw=1.2, label=f"Seçilen (E{best_ep})")
        ax_l.set_title(f"{title_sc} · Kayıp", fontsize=11, fontweight="bold", pad=8)
        ax_l.set_ylim(0.26, 0.76)
        ax_l.set_xlim(0.6, 12.4)
        ax_l.set_xticks(range(1, 13))
        if col == 0:
            ax_l.set_ylabel("Ağırlıklı Kayıp")
            ax_l.legend(frameon=False, fontsize=8, loc="lower right")

        ax_f = axes[1, col]
        style_ax(ax_f)
        ax_f.plot(eps, [r["train"]["macro_f1"] for r in hist], marker="o", ms=4, lw=2.2, color=HEX["teal"], label="Eğitim")
        ax_f.plot(eps, [r["validation"]["macro_f1"] for r in hist], marker="s", ms=4, lw=2.2, color=HEX["terra"], label="Doğrulama")
        ax_f.axvline(best_ep, color=HEX["muted"], ls="--", lw=1.2)
        bval_f1 = hist[best_ep - 1]["validation"]["macro_f1"]
        if sc == "b1":
            txt_xy, ha = (best_ep + 0.45, bval_f1 - 0.01), "left"
        elif sc == "b2":
            txt_xy, ha = (best_ep - 0.35, 0.56), "right"
        else:
            txt_xy, ha = (best_ep - 0.35, 0.67), "right"
        ax_f.annotate(
            f"E{best_ep}: {fmt_tr(bval_f1, 4)}", xy=(best_ep, bval_f1), xytext=txt_xy,
            ha=ha, va="center", fontsize=8.4, fontweight="bold", color=HEX["terra_dark"],
            arrowprops=dict(arrowstyle="-", color=HEX["terra_dark"], lw=0.8, alpha=0.7) if sc != "b1" else None,
            bbox=dict(boxstyle="round,pad=0.2", fc=HEX["card"], ec=HEX["border"], lw=0.6, alpha=0.96),
        )
        ax_f.set_title(f"{title_sc} · Macro-F1", fontsize=11, fontweight="bold", pad=8)
        ax_f.set_xlabel("Aşama Epoch'u")
        ax_f.set_ylim(0.50, 0.90)
        ax_f.set_xlim(0.6, 12.4)
        ax_f.set_xticks(range(1, 13))
        if col == 0:
            ax_f.set_ylabel("Macro-F1")

    fig.tight_layout(pad=1.2, h_pad=1.35, w_pad=1.1)
    p = SCRATCH_CHARTS / "chart_model_b_curves.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    paths["model_b_curves"] = p

    # 5. Official test comparison chart (Macro-F1 & ROC-AUC across all 6 models)
    rows = data["ea"]["comparison_table"]
    short_names = ["Çoğunluk\nsınıfı", "Lojistik\nreg.", "Model A\n(CNN)", "B1\n(fc)", "B2\n(l4+fc)", "B3\n(tüm ağ)"]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.05))
    x = np.arange(len(rows))
    for ax, (metric, title_m, is_pct, base_col) in zip(axes, (
        ("macro_f1", "Resmî Test Macro-F1", False, HEX["teal"]),
        ("accuracy", "Resmî Test Doğruluk (%)", True, HEX["green"]),
        ("roc_auc", "Resmî Test ROC-AUC", False, HEX["amber"]),
    )):
        style_ax(ax)
        means = [r["test_metrics"][metric]["mean"] for r in rows]
        stds = [r["test_metrics"][metric]["sample_std"] or 0.0 for r in rows]
        scale = 100.0 if is_pct else 1.0
        cols = [base_col if i < 5 else HEX["terra"] for i in range(6)]
        bars = ax.bar(x, [m * scale for m in means], width=0.62, color=cols, edgecolor=HEX["ink"], linewidth=0.65,
                      yerr=[s * scale for s in stds], capsize=3, error_kw={"elinewidth": 1.2, "ecolor": HEX["ink"]}, zorder=3)
        for idx, (m, s) in enumerate(zip(means, stds)):
            val = m * scale
            y_txt = val + s * scale + (2.0 if is_pct else 0.022)
            lbl = f"{val:.1f}".replace(".", ",") if is_pct else fmt_tr(val, 3)
            ax.text(idx, y_txt, lbl, ha="center", va="bottom", fontsize=8.0,
                    fontweight="bold" if idx == 5 else "normal",
                    color=HEX["terra_dark"] if idx == 5 else HEX["ink"])
        ax.set_xticks(x, short_names, fontsize=8.2)
        ax.set_ylim(0, 104 if is_pct else 1.08)
        ax.set_title(title_m, fontsize=11, fontweight="bold", pad=8)

    fig.tight_layout(pad=1.0, w_pad=1.2)
    p = SCRATCH_CHARTS / "chart_official_test.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    paths["official_test"] = p

    # 6. Error Analysis: Confusion matrices (A vs B3) + Paired error overlap
    ea = data["ea"]["error_analysis_a_vs_b3"]
    cm_a = np.array(ea["confusion_matrices"]["a_mean"])
    cm_b3 = np.array(ea["confusion_matrices"]["b3_mean"])
    paired = ea["paired_summary"]

    fig = plt.figure(figsize=(11.8, 3.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.35], wspace=0.52)

    for idx, (mat, ttl, cmap_rgb) in enumerate((
        (cm_a, "Model A · Karışıklık (3 seed ort.)", (217, 107, 75)),
        (cm_b3, "Model B3 · Karışıklık (3 seed ort.)", (31, 91, 115)),
    )):
        ax = fig.add_subplot(gs[0, idx])
        ax.set_facecolor(HEX["card"])
        row_sums = mat.sum(axis=1, keepdims=True)
        pcts = (mat / row_sums) * 100.0
        for r in range(2):
            for c in range(2):
                p_val = pcts[r, c]
                alpha = 0.18 + 0.72 * (p_val / 100.0)
                col_hex = f"#{cmap_rgb[0]:02x}{cmap_rgb[1]:02x}{cmap_rgb[2]:02x}" if r == c else "#D96B4B"
                if idx == 0 and r == c:
                    col_hex = HEX["teal"]
                rect = Rectangle((c, 1 - r), 1, 1, facecolor=col_hex, alpha=alpha, edgecolor=HEX["bg"], linewidth=3)
                ax.add_patch(rect)
                tc = "white" if alpha > 0.62 else HEX["ink"]
                tag = ("TN", "FP", "FN", "TP")[r * 2 + c]
                ax.text(c + 0.5, 1.5 - r + 0.14, fmt_tr(mat[r, c], 1), ha="center", va="center", fontsize=15, fontweight="bold", color=tc)
                ax.text(c + 0.5, 1.5 - r - 0.12, f"%{fmt_tr(p_val, 1)}", ha="center", va="center", fontsize=10.5, fontweight="bold", color=tc)
                ax.text(c + 0.5, 1.5 - r - 0.30, tag, ha="center", va="center", fontsize=8.5, color=tc, alpha=0.9)
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks([0.5, 1.5], ["Tahmin\nBenign", "Tahmin\nMalign"], fontsize=8.8)
        ax.set_yticks([0.5, 1.5], ["Gerçek\nMalign", "Gerçek\nBenign"], fontsize=8.8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(ttl, fontsize=10.8, fontweight="bold", pad=10)

    ax_ov = fig.add_subplot(gs[0, 2])
    style_ax(ax_ov)
    ax_ov.grid(axis="x", color=HEX["grid"], linewidth=0.8, zorder=0)
    ax_ov.grid(axis="y", visible=False)
    ov_items = [
        ("Yalnız B3\nyanlış", paired["only_b3_wrong"]["mean"], HEX["teal"]),
        ("İkisi de\nyanlış", paired["both_wrong"]["mean"], HEX["terra_dark"]),
        ("Yalnız A\nyanlış", paired["only_a_wrong"]["mean"], HEX["amber"]),
        ("İkisi de\ndoğru", paired["both_correct"]["mean"], HEX["green"]),
    ]
    ys = np.arange(len(ov_items))
    vals = [v[1] for v in ov_items]
    bars = ax_ov.barh(ys, vals, height=0.58, color=[v[2] for v in ov_items], edgecolor=HEX["ink"], linewidth=0.6, zorder=3)
    for b, v in zip(bars, vals):
        pct = 100.0 * v / 2094.0
        ax_ov.text(v + 30, b.get_y() + b.get_height() / 2, f"{fmt_tr(v, 1)} (%{fmt_tr(pct, 1)})",
                   va="center", ha="left", fontsize=8.6, fontweight="bold")
    ax_ov.set_yticks(ys, [v[0] for v in ov_items], fontsize=8.8)
    ax_ov.set_xlim(0, 1820)
    ax_ov.set_xlabel("Ort. test görüntüsü (toplam 2.094) · Ortak yanlış: 136,3 FN + 57,3 FP", fontsize=8.0)
    ax_ov.set_title("A vs B3 · Eşleştirilmiş Hata Örtüşmesi", fontsize=10.8, fontweight="bold", pad=10)

    p = SCRATCH_CHARTS / "chart_error_analysis.png"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    paths["error_analysis"] = p

    return paths


# ── Slide data (single source of truth for PPTX, HTML, and script) ────────────
def load_all_data() -> dict:
    return {
        "ea": read_json(ROOT / "runs" / "official-test" / "error_analysis.json"),
        "baseline_val": read_json(ROOT / "runs" / "baseline-validation" / "metrics.json"),
        "a_hist": {s: read_json(ROOT / "runs" / f / "history.json") for s, f in ((42, "a2-42"), (123, "final-123"), (2026, "final-2026"))},
        "a_comp": {s: read_json(ROOT / "runs" / f / "completed.json") for s, f in ((42, "a2-42"), (123, "final-123"), (2026, "final-2026"))},
        "b42_hist": {sc: read_json(ROOT / "runs" / f / "history.json") for sc, f in (("b1", "b1-42"), ("b2", "b2-42-retry"), ("b3", "b3-42"))},
        "b42_comp": {sc: read_json(ROOT / "runs" / f / "completed.json") for sc, f in (("b1", "b1-42"), ("b2", "b2-42-retry"), ("b3", "b3-42"))},
    }


SPEAKER_SCRIPTS = [
    ("Hamza Yazıcı", "0:20", "Merhaba hocam. Biz ThyroidAI ekibi: Yuşa Tekdemir, Hogır Tasman ve ben Hamza Yazıcı. Derin Öğrenme dersi final projemizde, tiroid ultrason görüntülerinde aktarım öğrenmesinin sıfırdan eğitilen bir CNN ve basit temel modellere kıyasla performansını adil ve sızıntısız bir protokolle değerlendirdik. Çalışmamız yalnızca akademik model değerlendirmesidir; klinik tanı amacı taşımaz."),
    ("Hamza Yazıcı", "0:40", "Çalıştığımız görev B-mode tiroid ultrason görüntülerinde ikili sınıflandırma: iyi huylu (benign, 0) ve kötü huylu (malignant, 1). Maske, TI-RADS veya hasta bilgisi gibi yardımcı veriler modele girmiyor; yalnızca ham görüntü kullanılıyor. Araştırma sorumuz şu: Aynı hasta bazlı ThyroidXL bölümlerinde ImageNet ön eğitimli ResNet-18'in B1, B2 ve B3 uyarlamaları, sıfırdan eğitilen özel CNN'e ve basit temel modellere göre görüntü düzeyinde Macro-F1'i ne kadar değiştirir? Geliştirme verisinde malign sınıfı yalnızca %26 olduğu için doğruluk yanıltıcı olabiliyor; bu yüzden ana metriğimiz Macro-F1, yanında doğruluk, malign duyarlılığı, özgüllük ve ROC-AUC raporluyoruz."),
    ("Hogır Tasman", "0:55", "Veri setimiz MICCAI 2025'te yayımlanan ThyroidXL. Sabitlediğimiz Hugging Face revizyonu ve tek ortak manifest SHA-256 ile üç dalın tamamı birebir aynı bölünmeyi kullandı. Resmî test kümesi olan 2.094 görüntü ve 739 hastayı en sonda bir kez açmak üzere kilitledik. Kalan 9.541 görüntüyü hasta kimliği bazında %80/%20 eğitim ve doğrulama olarak böldük. Aynı hastanın tüm görüntüleri tek bölmede tutuldu; bölümler arası hasta, dosya adı ve birebir SHA-256 çakışması sıfır olarak doğrulandı. Tüm derin modeller aynı 224×224 en-boy oranı korunmuş letterbox girdisini, eğitimde hafif veri artırmayı ve en fazla 15 epoch ile 3 tohumlu (42, 123, 2026) ortak bütçeyi kullandı."),
    ("Hogır Tasman", "0:45", "İlk olarak iki temel model kurduk. Çoğunluk sınıfı kuralı her görüntüye benign diyerek doğrulamada %73,64 doğruluk elde etti ama 503 malign görüntünün hiçbirini yakalayamadı; resmî testte ise Macro-F1 yalnızca 0,3485 oldu. İkinci olarak 32×32 gri tonlu piksel vektörleriyle ve yalnızca eğitimde fit edilen StandardScaler ile dengeli L-BFGS lojistik regresyon eğittik. Üç C adayı arasından doğrulama Macro-F1'e göre C=0,1 seçildi (0,6100 ± 0,0000). Bu basit model 1.025 parametreyle resmî testte 0,6689 Macro-F1 ve 0,7348 ROC-AUC üreterek ileride göreceğiniz üzere sıfırdan CNN'i bile zorlayan güçlü bir alt sınır oluşturdu."),
    ("Hogır Tasman", "0:50", "Model A'yı PyTorch'ta sıfırdan ve rastgele ağırlıklarla tasarladık. Her blok 3×3 konvolüsyon, BatchNorm, ReLU ve MaxPool katmanlarından oluşuyor; sonunda global ortalama havuzlama, 0,3 Dropout ve 2 sınıflı doğrusal başlık var. Seed 42'de üç adımlı manuel ayar araması yaptık. Üç bloklu A1 0,5828 Macro-F1'de kaldı; dördüncü bloğu eklediğimiz A2 0,6186 ile en iyi sonucu verdi. Öğrenme hızını 3e-4'e düşürdüğümüz A3 ise 0,6028 aldı. Seçilen 4 bloklu, 389.410 parametreli A2 yapılandırmasını üç tohumla eğittiğimizde doğrulama Macro-F1 ortalamamız 0,6311 ± 0,0142 oldu."),
    ("Hogır Tasman", "0:40", "Model A'nın üç tohumdaki eğitim ve doğrulama eğrilerine baktığımızda, eğitim kaybı düzenli düşerken doğrulama kaybında ve Macro-F1'de epoch'lar arasında belirgin dalgalanmalar görüyoruz. Sınıf ağırlıklı çapraz entropi altında model eşiği bazen neredeyse tüm örnekleri malign veya benign tahmin edecek şekilde salınıyor. Erken durdurma 8–9. epoch'larda devreye girdi ve en iyi doğrulama ağırlıklarını 4. ve 5. epoch'larda yakaladık. Bu tablo, sıfırdan eğitilen küçük bir CNN'in 15 epoch bütçede kararlı bir temsile oturmakta zorlandığını gösteriyor. Şimdi Model B ve final test sonuçları için sözü Yuşa'ya bırakıyorum."),
    ("Yuşa Tekdemir", "1:00", "Teşekkürler Hogır. Model B için torchvision IMAGENET1K_V1 ağırlıklı ResNet-18 kullandık ve ağın ne kadarının uyarlanmasının etkisini görmek için üç senaryo çalıştırdık. B1'de tüm omurgayı dondurup yalnız yeni başlığı 3 epoch eğittik; 1.026 eğitilebilir parametreyle doğrulamada 0,6142 aldık. Ardından B2 ve B3'ü rastgele gradyanlardan korumak için her tohumda aynı B1 checkpoint'inden başlattık. B2'de layer4 ve başlık çözüldü, doğrulama Macro-F1 0,7670'e sıçradı. B3'te ise tüm ağı küçük öğrenme oranlarıyla (1e-4 / 1e-5) açtık ve 0,8038 ± 0,0048 ile en yüksek ve en kararlı doğrulama skorunu elde ettik. Ayrıca hocamızın istediği ön eğitim örtüşmeme kontrolünü üç köken kanıtıyla belgeledik: ImageNet-1K 2012 yılına ait, doğal nesne fotoğrafları içeren açık bir veri setiyken ThyroidXL MICCAI 2025'te yayımlanan izinli ve tek merkezli klinik ultrason veri setidir. ImageNet'in 1,28 milyon ham görüntüsü yerel ortama indirilip piksel/hash taraması yapılmamıştır; ancak bu üç yapısal ayrım örtüşme olasılığını pratik olarak dışlamaktadır."),
    ("Yuşa Tekdemir", "0:50", "Seed 42 eğitim eğrilerimiz ince ayarın dinamiklerini çok net gösteriyor. B1 üç epoch'ta 0,6415'e kadar çıkıp doygunluğa ulaştı. B2'de eğitim skoru hızla yükselirken doğrulama performansı 6. epoch'ta 0,7965 zirvesini gördükten sonra dalgalanarak geriledi; yani aşırı öğrenme başladı ve en iyi checkpoint'i doğrulamayla kurtardık. B3 ise tüm katmanlar küçük öğrenme oranıyla güncellendiği için 11. epoch'a kadar dengeli biçimde iyileşip 0,8033'e ulaştı. Aynı örüntü seed 123 ve 2026'da da tekrarlandı ve B3'ün üç tohum arası standart sapması yalnızca 0,0048 oldu."),
    ("Yuşa Tekdemir", "1:10", "Ayarları kilitledikten sonra 2.094 görüntü ve 739 hastadan oluşan resmî test kümesini tek seferde çalıştırdık. Çoğunluk sınıfı 0,3485 Macro-F1 aldı. İlginç ve dürüst bir bulgu olarak, güçlü L2 düzenlileştirmeli lojistik regresyon 0,6689 Macro-F1 ile hem Model A'nın (0,6374 ± 0,0503) hem de yalnız başlığı eğitilen B1'in (0,6572 ± 0,0101) hafifçe önünde yer aldı. Omurga çözüldükçe tablo kökten değişti: B2 0,7701 Macro-F1'e çıktı, B3 ise 0,8136 ± 0,0123 Macro-F1, %81,61 doğruluk, %75,50 malign duyarlılığı ve 0,9039 ROC-AUC ile tüm ölçütlerde açık ara lider oldu. Doğrulamayla test arasında performans kaybı yaşanmadı. Ayrıca her hastanın görüntülerinin ortalama olasılığını alıp 0,5 eşiğiyle baktığımızda, 739 hastada B3 Macro-F1'i 0,8452'ye ve ROC-AUC'yi 0,9321'e yükseldi. Şimdi hata analizi ve kapanış için sözü Hamza'ya devrediyorum."),
    ("Hamza Yazıcı", "0:55", "Teşekkürler Yuşa. Veri kullanım iznimiz gereği ham hasta görüntülerini yayımlamadık; hata analizini aynı test tahminleri üzerinden anonim ve toplu metriklerle gerçekleştirdik. Karışıklık matrislerinde her iki modelin de ağırlıklı olarak yanlış negatif yönünde hata yaptığını görüyoruz: Model A ortalama 481,7 malign görüntüyü kaçırırken B3 bunu 238,7'ye düşürerek yarıdan fazla azalttı. Eşleştirilmiş karşılaştırmada test görüntülerinin %56,2'sinde ikisi de doğru, %25,4'ünde yalnız A yanlış, %9,1'inde yalnız B3 yanlış ve %9,2'sinde (193,7 görüntü) ikisi de yanlış. Bu ortak hataların %70,4'ü zorlu malign görüntüler. Önemli bir kalibrasyon farkı da var: Model A olasılıkları 0,5 civarına sıkıştırdığı için neredeyse hiç yüksek güvenli hata yapmıyor; B3 ise çok daha keskin ayrım yapıyor ama yanıldığında 58 yüksek güvenli FP ve 89 yüksek güvenli FN üretiyor. Ayrıca çoklu görüntülü 707 hastada her iki model de yaklaşık %28 oranında aynı hastanın farklı kesitlerine çelişkili tahmin verdi; hasta düzeyi ortalamanın neden skor artırdığını da bu doğrudan açıklıyor."),
    ("Hamza Yazıcı", "0:45", "Araştırma sorumuzun yanıtı nettir: Evet, aktarım öğrenmesi büyük katkı sağlamıştır — ancak yalnızca omurga ince ayarlandığında. B3, Model A'ya göre +0,1763, lojistik regresyona göre +0,1447 ve dondurulmuş B1'e göre +0,1565 Macro-F1 artışı sağladı. Dürüstçe belirtmemiz gereken dört sınırlılık var: birincisi, Model A (389 bin) ile ResNet-18 (11,18 milyon) mimari kapasite bakımından da farklıdır; bu yüzden fark yalnız ön eğitime indirgenemez, gelecekte sıfırdan ResNet-18 ablasyonu eklenebilir. İkincisi, veri tek merkezlidir ve malign oranı eğitimde %26 iken resmî testte %46,5'tir; bu ön olasılık kayması eşikleri ve FN oranını etkilemektedir. Üçüncüsü, eğitimler farklı dizüstü GPU'larda yürütüldü ancak ortak 15 epoch bütçesi korundu. Dördüncüsü, bu çalışma akademik bir prototiptir ve gelecek sürümde yakın kopya ile ultrason işaret taraması da eklenebilir."),
    ("Hamza Yazıcı", "0:30", "Tüm kodlar, üç teslim not defterimiz, sabit veri revizyonu, manifest hash'i, ortam dosyası ve anonim sonuç raporları GitHub main dalımızda yer alıyor. Raporumuzda kullandığımız veri seti, ImageNet-1K, ResNet-18 ve kütüphaneler IEEE biçiminde atıflanmıştır. Hem GitHub depomuzu hem de bu sunum videosu bağlantısını rapor kapağına ekledik ve tüm teslimleri tek ZIP olarak ALMS'ye yükleyeceğiz. Bizi dinlediğiniz için teşekkür ederiz."),
]


# ── PPTX helper primitives ────────────────────────────────────────────────────
def set_slide_bg(slide, color_key: str = "bg"):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color_key)


def add_rect(slide, x, y, w, h, fill_key: str | None = None, line_key: str | None = None, line_pt: float = 0.75):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill_key:
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill_key)
    else:
        shape.fill.background()
    if line_key:
        shape.line.color.rgb = rgb(line_key)
        shape.line.width = Pt(line_pt)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_text(slide, x, y, w, h, text: str, font=FONT_SANS, size=13, color="ink", bold=False, italic=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.color.rgb = rgb(color)
    run.font.bold = bold
    run.font.italic = italic
    return tb


def add_bullets(slide, x, y, w, h, items: list[tuple[str, str]], size=12, space_after=7, line_spacing=1.18):
    """items: list of (bold_prefix, rest_text)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (head, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        r_dot = p.add_run()
        r_dot.text = "▪  "
        r_dot.font.name = FONT_SANS
        r_dot.font.size = Pt(size - 1)
        r_dot.font.color.rgb = rgb("terra")
        r_dot.font.bold = True
        if head:
            r_h = p.add_run()
            r_h.text = head
            r_h.font.name = FONT_SANS
            r_h.font.size = Pt(size)
            r_h.font.color.rgb = rgb("ink")
            r_h.font.bold = True
        if body:
            r_b = p.add_run()
            r_b.text = body
            r_b.font.name = FONT_SANS
            r_b.font.size = Pt(size)
            r_b.font.color.rgb = rgb("ink")
    return tb


def add_callout(slide, x, y, w, h, title: str, body: str, accent="terra", body_size=11.5, title_size=11.5):
    add_rect(slide, x, y, w, h, fill_key="card", line_key="border", line_pt=0.75)
    add_rect(slide, x, y, 0.08, h, fill_key=accent)
    add_text(slide, x + 0.22, y + 0.12, w - 0.34, 0.30, title, font=FONT_SANS, size=title_size, color=accent if accent != "ink" else "ink", bold=True)
    add_text(slide, x + 0.22, y + 0.40, w - 0.34, h - 0.48, body, font=FONT_SANS, size=body_size, color="ink", line_spacing=1.22)


def add_header(slide, num: int, section: str, title: str, speaker: str, duration: str):
    set_slide_bg(slide, "bg")
    # Top terracotta hairline
    add_rect(slide, 0, 0, 13.333, 0.06, fill_key="terra")
    # Meta strip (wide enough so Turkish section labels never wrap onto the title)
    add_text(slide, 0.60, 0.24, 8.80, 0.30, f"{num:02d} / 12  ·  {section.upper()}", font=FONT_MONO, size=9.5, color="muted", bold=True)
    # Speaker pill
    pill_w = 2.85
    add_rect(slide, 13.333 - 0.60 - pill_w, 0.21, pill_w, 0.32, fill_key="bg_deep", line_key="border", line_pt=0.6)
    add_text(slide, 13.333 - 0.60 - pill_w + 0.08, 0.23, pill_w - 0.16, 0.28,
             f"{speaker}  ·  ~{duration}", font=FONT_MONO, size=9.0, color="ink", align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    # Title (editorial serif)
    add_text(slide, 0.60, 0.56, 12.13, 0.60, title, font=FONT_SERIF, size=23, color="ink", bold=True)
    # Thin rule under header
    add_rect(slide, 0.60, 1.22, 12.13, 0.02, fill_key="ink")
    # Subtle footer
    add_rect(slide, 0.60, 7.06, 12.13, 0.012, fill_key="border")
    add_text(slide, 0.60, 7.12, 8.0, 0.26, "ThyroidAI  ·  FET312 Derin Öğrenme Final Projesi  ·  ThyroidXL (MICCAI 2025)", font=FONT_SANS, size=8.5, color="muted")
    add_text(slide, 9.60, 7.12, 3.13, 0.26, "İstanbul Topkapı Üniversitesi", font=FONT_SANS, size=8.5, color="muted", align=PP_ALIGN.RIGHT)


def _insert_sld_child(slide, el, before_tags: tuple[str, ...]):
    sld = slide._element
    for idx, child in enumerate(list(sld)):
        if etree.QName(child.tag).localname in before_tags:
            sld.insert(idx, el)
            return
    sld.append(el)


def add_push_transition(slide, direction: str = "l", speed: str = "med"):
    """Insert a schema-valid horizontal push transition (<p:transition><p:push dir="l"/></p:transition>)."""
    sld = slide._element
    existing = sld.find(qn("p:transition"))
    if existing is not None:
        sld.remove(existing)
    ns_p = "http://schemas.openxmlformats.org/presentationml/2006/main"
    trans = etree.Element(f"{{{ns_p}}}transition", spd=speed, advClick="1")
    etree.SubElement(trans, f"{{{ns_p}}}push", dir=direction)
    _insert_sld_child(slide, trans, ("timing", "extLst"))


def add_click_slide_in_animations(slide, groups: list[list[int]], dur_ms: int = 480):
    """Attach ECMA-376 valid Float-In (Slide-Up + Fade) animations grouped per Next click."""
    valid_groups = [[spid for spid in g if spid is not None] for g in groups]
    valid_groups = [g for g in valid_groups if g]
    if not valid_groups:
        return
    sld = slide._element
    existing = sld.find(qn("p:timing"))
    if existing is not None:
        sld.remove(existing)

    ns_p = "http://schemas.openxmlformats.org/presentationml/2006/main"
    nxt = 0

    def cid() -> str:
        nonlocal nxt
        nxt += 1
        return str(nxt)

    timing = etree.Element(f"{{{ns_p}}}timing")
    tn_lst = etree.SubElement(timing, f"{{{ns_p}}}tnLst")
    root_par = etree.SubElement(tn_lst, f"{{{ns_p}}}par")
    root_ctn = etree.SubElement(root_par, f"{{{ns_p}}}cTn", id=cid(), dur="indefinite", restart="never", nodeType="tmRoot")
    root_children = etree.SubElement(root_ctn, f"{{{ns_p}}}childTnLst")
    seq = etree.SubElement(root_children, f"{{{ns_p}}}seq", concurrent="1", nextAc="seek")
    seq_ctn = etree.SubElement(seq, f"{{{ns_p}}}cTn", id=cid(), dur="indefinite", nodeType="mainSeq")
    seq_children = etree.SubElement(seq_ctn, f"{{{ns_p}}}childTnLst")

    for group in valid_groups:
        click_par = etree.SubElement(seq_children, f"{{{ns_p}}}par")
        click_ctn = etree.SubElement(click_par, f"{{{ns_p}}}cTn", id=cid(), fill="hold")
        st = etree.SubElement(click_ctn, f"{{{ns_p}}}stCondLst")
        etree.SubElement(st, f"{{{ns_p}}}cond", delay="indefinite")
        click_children = etree.SubElement(click_ctn, f"{{{ns_p}}}childTnLst")

        grp_par = etree.SubElement(click_children, f"{{{ns_p}}}par")
        grp_ctn = etree.SubElement(grp_par, f"{{{ns_p}}}cTn", id=cid(), fill="hold")
        gst = etree.SubElement(grp_ctn, f"{{{ns_p}}}stCondLst")
        etree.SubElement(gst, f"{{{ns_p}}}cond", delay="0")
        grp_children = etree.SubElement(grp_ctn, f"{{{ns_p}}}childTnLst")

        for idx, spid in enumerate(group):
            node_type = "clickEffect" if idx == 0 else "withEffect"
            sp_par = etree.SubElement(grp_children, f"{{{ns_p}}}par")
            sp_ctn = etree.SubElement(
                sp_par, f"{{{ns_p}}}cTn",
                id=cid(), presetID="42", presetClass="entr", presetSubtype="0",
                fill="hold", nodeType=node_type,
            )
            sp_st = etree.SubElement(sp_ctn, f"{{{ns_p}}}stCondLst")
            etree.SubElement(sp_st, f"{{{ns_p}}}cond", delay="0")
            sp_children = etree.SubElement(sp_ctn, f"{{{ns_p}}}childTnLst")

            # 1) Make visible at trigger
            p_set = etree.SubElement(sp_children, f"{{{ns_p}}}set")
            set_bhvr = etree.SubElement(p_set, f"{{{ns_p}}}cBhvr")
            set_ctn = etree.SubElement(set_bhvr, f"{{{ns_p}}}cTn", id=cid(), dur="1", fill="hold")
            set_st = etree.SubElement(set_ctn, f"{{{ns_p}}}stCondLst")
            etree.SubElement(set_st, f"{{{ns_p}}}cond", delay="0")
            set_tgt = etree.SubElement(set_bhvr, f"{{{ns_p}}}tgtEl")
            etree.SubElement(set_tgt, f"{{{ns_p}}}spTgt", spid=str(spid))
            set_attrs = etree.SubElement(set_bhvr, f"{{{ns_p}}}attrNameLst")
            etree.SubElement(set_attrs, f"{{{ns_p}}}attrName").text = "style.visibility"
            set_to = etree.SubElement(p_set, f"{{{ns_p}}}to")
            etree.SubElement(set_to, f"{{{ns_p}}}strVal", val="visible")

            # 2) Smooth fade in
            p_eff = etree.SubElement(sp_children, f"{{{ns_p}}}animEffect", transition="in", filter="fade")
            eff_bhvr = etree.SubElement(p_eff, f"{{{ns_p}}}cBhvr")
            etree.SubElement(eff_bhvr, f"{{{ns_p}}}cTn", id=cid(), dur=str(dur_ms))
            eff_tgt = etree.SubElement(eff_bhvr, f"{{{ns_p}}}tgtEl")
            etree.SubElement(eff_tgt, f"{{{ns_p}}}spTgt", spid=str(spid))

            # 3) Smooth vertical slide up (Float-In)
            p_anim = etree.SubElement(sp_children, f"{{{ns_p}}}anim", calcmode="lin", valueType="num")
            anim_bhvr = etree.SubElement(p_anim, f"{{{ns_p}}}cBhvr")
            etree.SubElement(anim_bhvr, f"{{{ns_p}}}cTn", id=cid(), dur=str(dur_ms), decel="50000")
            anim_tgt = etree.SubElement(anim_bhvr, f"{{{ns_p}}}tgtEl")
            etree.SubElement(anim_tgt, f"{{{ns_p}}}spTgt", spid=str(spid))
            anim_attrs = etree.SubElement(anim_bhvr, f"{{{ns_p}}}attrNameLst")
            etree.SubElement(anim_attrs, f"{{{ns_p}}}attrName").text = "ppt_y"
            tav_lst = etree.SubElement(p_anim, f"{{{ns_p}}}tavLst")
            tav0 = etree.SubElement(tav_lst, f"{{{ns_p}}}tav", tm="0")
            etree.SubElement(etree.SubElement(tav0, f"{{{ns_p}}}val"), f"{{{ns_p}}}strVal", val="#ppt_y+0.06")
            tav1 = etree.SubElement(tav_lst, f"{{{ns_p}}}tav", tm="100000")
            etree.SubElement(etree.SubElement(tav1, f"{{{ns_p}}}val"), f"{{{ns_p}}}strVal", val="#ppt_y")

    prev_c = etree.SubElement(seq, f"{{{ns_p}}}prevCondLst")
    pc = etree.SubElement(prev_c, f"{{{ns_p}}}cond", evt="onPrev", delay="0")
    etree.SubElement(etree.SubElement(pc, f"{{{ns_p}}}tgtEl"), f"{{{ns_p}}}sldTgt")
    next_c = etree.SubElement(seq, f"{{{ns_p}}}nextCondLst")
    nc = etree.SubElement(next_c, f"{{{ns_p}}}cond", evt="onNext", delay="0")
    etree.SubElement(etree.SubElement(nc, f"{{{ns_p}}}tgtEl"), f"{{{ns_p}}}sldTgt")

    _insert_sld_child(slide, timing, ("extLst",))


def shape_ids_since(slide, start_idx: int) -> list[int]:
    return [sh.shape_id for sh in list(slide.shapes)[start_idx:]]


def set_cell_border(cell, border_color="D6CBB9", width_emu="6350"):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        existing = tcPr.find(qn(tag))
        if existing is not None:
            tcPr.remove(existing)
        ln = OxmlElement(tag)
        ln.set("w", width_emu)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solid = OxmlElement("a:solidFill")
        srgb = OxmlElement("a:srgbClr")
        srgb.set("val", border_color)
        solid.append(srgb)
        ln.append(solid)
        tcPr.append(ln)


def add_styled_table(slide, x, y, w, h, headers: list[str], rows: list[list[str]], col_widths: list[float],
                     font_size=10.0, header_size=9.5, highlight_row: int | None = None, aligns=None, bold_cols=None):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    tbl.first_row = False
    tbl.horz_banding = False
    for c_idx, cw in enumerate(col_widths):
        tbl.columns[c_idx].width = Inches(cw)
    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            set_cell_border(cell, "D6CBB9" if r_idx > 0 else "1D1B18", "6350")
            p = cell.text_frame.paragraphs[0]
            p.alignment = aligns[c_idx] if aligns else (PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER)
            run = p.add_run()
            if r_idx == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb("ink")
                run.text = headers[c_idx]
                run.font.name = FONT_SANS
                run.font.size = Pt(header_size)
                run.font.bold = True
                run.font.color.rgb = rgb("cream_text")
            else:
                is_hl = highlight_row is not None and (r_idx - 1) == highlight_row
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb("bg_deep") if is_hl else (rgb("card") if r_idx % 2 == 1 else rgb("bg"))
                run.text = rows[r_idx - 1][c_idx]
                run.font.name = FONT_MONO if (c_idx > 0 and all(ch.isdigit() or ch in ".,±% /+-():yp" for ch in run.text[:8])) else FONT_SANS
                run.font.size = Pt(font_size)
                run.font.bold = is_hl or (bold_cols is not None and c_idx in bold_cols)
                run.font.color.rgb = rgb("terra_dark") if (is_hl and c_idx == 0) else rgb("ink")
    return shape


def set_notes(slide, speaker: str, duration: str, script: str):
    notes = slide.notes_slide.notes_text_frame
    notes.text = f"[{speaker} · Hedef süre: ~{duration}]\n\n{script}"


# ── Build PPTX deck ───────────────────────────────────────────────────────────
def build_pptx(data: dict, charts: dict[str, Path]):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    ea = data["ea"]
    ct = {r["scenario"]: r for r in ea["comparison_table"]}
    pm = ea["patient_level_aggregation"]
    err = ea["error_analysis_a_vs_b3"]

    # ── Slide 1: Cover ────────────────────────────────────────────────────────
    s = prs.slides.add_slide(blank)
    set_slide_bg(s, "bg")
    add_rect(s, 0, 0, 0.24, 7.5, fill_key="terra")
    add_rect(s, 0.90, 0.72, 11.75, 0.02, fill_key="ink")
    add_text(s, 0.90, 0.92, 8.5, 0.32, "DERİN ÖĞRENME (FET312)  ·  FİNAL PROJESİ SUNUMU", font=FONT_MONO, size=10.5, color="terra_dark", bold=True)
    add_text(s, 0.90, 1.34, 11.75, 1.30, "Tiroid Nodüllerinde Aktarım Öğrenmesi\nDaha Başarılı mı?", font=FONT_SERIF, size=34, color="ink", bold=True, line_spacing=1.14)
    add_text(s, 0.90, 2.84, 11.0, 0.82, "ThyroidXL B-mode ultrason görüntülerinde temel modeller, sıfırdan özel CNN (Model A)\nve ImageNet ön eğitimli ResNet-18 (B1 / B2 / B3) karşılaştırması", font=FONT_SANS, size=15.5, color="muted", line_spacing=1.32)

    # Metric highlight strip & team row (click 1 slides in smoothly)
    k1 = len(s.shapes)
    add_rect(s, 0.90, 4.22, 11.75, 1.05, fill_key="card", line_key="border", line_pt=0.8)
    for i, (k, v, sub) in enumerate((
        ("VERİ SETİ", "11.635 görüntü", "4.093 hasta · ThyroidXL"),
        ("EN İYİ TEST MACRO-F1", "0,8136 ± 0,0123", "Model B3 (görüntü düzeyi)"),
        ("HASTA DÜZEYİ ROC-AUC", "0,9321 ± 0,0068", "Model B3 (739 test hastası)"),
        ("TOHUM & PROTOKOL", "3 tohum · Sızıntısız", "42, 123, 2026 · tek test"),
    )):
        cx = 1.15 + i * 2.90
        if i > 0:
            add_rect(s, cx - 0.16, 4.42, 0.015, 0.65, fill_key="border")
        add_text(s, cx, 4.36, 2.6, 0.24, k, font=FONT_MONO, size=8.5, color="terra_dark", bold=True)
        add_text(s, cx, 4.60, 2.6, 0.34, v, font=FONT_SERIF, size=18, color="ink", bold=True)
        add_text(s, cx, 4.93, 2.6, 0.24, sub, font=FONT_SANS, size=9.5, color="muted")

    # Team row
    add_rect(s, 0.90, 5.66, 11.75, 0.02, fill_key="ink")
    for i, (name, sid, role) in enumerate((
        ("Yuşa Tekdemir", "23040101033", "Model B · Entegrasyon · Resmî Test"),
        ("Hogır Tasman", "24040101013", "Veri Hattı · Baseline · Model A"),
        ("Hamza Yazıcı", "23040101120", "Problem · Hata Analizi · Sonuç"),
    )):
        cx = 0.90 + i * 3.98
        add_text(s, cx, 5.84, 3.7, 0.30, name, font=FONT_SERIF, size=14.5, color="ink", bold=True)
        add_text(s, cx, 6.14, 3.7, 0.24, sid, font=FONT_MONO, size=10, color="terra_dark")
        add_text(s, cx, 6.38, 3.7, 0.24, role, font=FONT_SANS, size=9.8, color="muted")
    g_cover = shape_ids_since(s, k1)
    add_text(s, 0.90, 6.95, 11.75, 0.28, "İstanbul Topkapı Üniversitesi  ·  24 Aralık 2026  ·  Akademik değerlendirme prototipidir; klinik tanı amacıyla kullanılamaz.", font=FONT_SANS, size=9, color="muted", italic=True)
    add_click_slide_in_animations(s, [g_cover])
    set_notes(s, *SPEAKER_SCRIPTS[0])

    # ── Slide 2: Problem & Research Question ──────────────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 2, "Problem Tanımı", "Problem, Görev ve Araştırma Sorusu", *SPEAKER_SCRIPTS[1][:2])
    add_push_transition(s)
    k1 = len(s.shapes)
    add_callout(
        s, 0.60, 1.50, 12.13, 1.32,
        "ARAŞTIRMA SORUSU",
        "Aynı hasta bazlı ThyroidXL bölümlerinde ImageNet ön eğitimli ResNet-18'in B1, B2 ve B3 uyarlamaları, "
        "tiroid nodülü malignite sınıflandırmasında (benign = 0 / malignant = 1) sıfırdan eğitilen özel CNN'e (Model A) "
        "ve basit temel modellere göre görüntü düzeyinde Macro-F1'i ne kadar değiştirir?",
        accent="terra", body_size=13, title_size=10,
    )
    g1 = shape_ids_since(s, k1)
    # 3 editorial cards
    k2 = len(s.shapes)
    cards = (
        ("GÖREV & GİRDİ", "teal", [
            ("Veri türü: ", "B-mode tiroid ultrason görüntüsü (PNG)."),
            ("Görev: ", "İkili sınıflandırma (2 logit, argmax)."),
            ("Yalnız görüntü: ", "Maske, bbox, TI-RADS veya hasta bilgisi yok."),
            ("Amaç: ", "Klinik tanı değil, adil akademik kıyas."),
        ]),
        ("NEDEN MACRO-F1?", "terra", [
            ("Dengesizlik: ", "Eğitim/doğrulamada malign oranı ~%26."),
            ("Tuzak: ", "Her şeye benign demek %73,6 doğruluk alır."),
            ("Adalet: ", "Macro-F1 iki sınıfa da eşit ağırlık verir."),
            ("İkincil: ", "Accuracy, malign recall, özgüllük, ROC-AUC."),
        ]),
        ("ÜÇ MODEL AİLESİ", "green", [
            ("Baseline: ", "Çoğunluk sınıfı ve 32×32 lojistik regresyon."),
            ("Model A: ", "Sıfırdan rastgele ağırlıklı özel CNN."),
            ("Model B: ", "ResNet-18 (IMAGENET1K_V1): B1, B2 ve B3."),
            ("Tek protokol: ", "Aynı bölme, 15 epoch, 3 tohum."),
        ]),
    )
    for i, (ttl, acc, bullets) in enumerate(cards):
        cx = 0.60 + i * 4.14
        add_rect(s, cx, 3.16, 3.85, 3.35, fill_key="card", line_key="border", line_pt=0.8)
        add_rect(s, cx, 3.16, 3.85, 0.07, fill_key=acc)
        add_text(s, cx + 0.22, 3.38, 3.4, 0.30, ttl, font=FONT_MONO, size=10.5, color=acc, bold=True)
        add_bullets(s, cx + 0.22, 3.82, 3.42, 2.50, bullets, size=12, space_after=11, line_spacing=1.22)
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[1])

    # ── Slide 3: Dataset & Leakage-Free Protocol ──────────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 3, "Veri ve Protokol", "Veri Seti (ThyroidXL) ve Sızıntısız Ortak Protokol", *SPEAKER_SCRIPTS[2][:2])
    add_push_transition(s)
    k1 = len(s.shapes)
    add_styled_table(
        s, 0.60, 1.56, 12.13, 2.05,
        ["Bölüm", "Görüntü", "Hasta", "Benign", "Malign", "Malign %", "Kullanım Amacı"],
        [
            ["Eğitim (Train)", "7.633", "2.684", "5.647", "1.986", "%26,0", "Eğitim, scaler ve sınıf ağırlığı"],
            ["Doğrulama (Val)", "1.908", "670", "1.405", "503", "%26,4", "Hiperparametre, epoch ve senaryo seçimi"],
            ["Resmî Test (Kilitli)", "2.094", "739", "1.120", "974", "%46,5", "En sonda bir kez final değerlendirme"],
            ["Toplam", "11.635", "4.093", "8.172", "3.463", "%29,8", "Tek merkezli patoloji doğrulamalı veri"],
        ],
        col_widths=[2.25, 1.15, 1.05, 1.10, 1.10, 1.10, 4.38],
        font_size=11, header_size=10, highlight_row=2,
    )
    g1 = shape_ids_since(s, k1)
    k2 = len(s.shapes)
    add_rect(s, 0.60, 3.92, 5.88, 2.75, fill_key="card", line_key="border", line_pt=0.8)
    add_rect(s, 0.60, 3.92, 0.08, 2.75, fill_key="teal")
    add_text(s, 0.86, 4.10, 5.4, 0.30, "SIZINTISIZLIK VE BÜTÜNLÜK KONTROLLERİ", font=FONT_MONO, size=10, color="teal", bold=True)
    add_bullets(s, 0.86, 4.50, 5.4, 2.0, [
        ("Hasta bazlı bölme: ", "Random(42) ile sınıfa göre katmanlı %20 doğrulama."),
        ("Sıfır çakışma: ", "Train / val / test arası hasta = 0, dosya = 0, SHA-256 = 0."),
        ("Kilitli revizyon: ", "HF rev. b15fe293… · manifest SHA-256 21847fd9…"),
        ("Gizlilik: ", "Ham veri ve hasta kimlikleri repoda yer almaz (gated erişim)."),
    ], size=11.5, space_after=9)

    add_rect(s, 6.85, 3.92, 5.88, 2.75, fill_key="card", line_key="border", line_pt=0.8)
    add_rect(s, 6.85, 3.92, 0.08, 2.75, fill_key="terra")
    add_text(s, 7.11, 4.10, 5.4, 0.30, "ORTAK EĞİTİM VE ÖN İŞLEME BÜTÇESİ", font=FONT_MONO, size=10, color="terra", bold=True)
    add_bullets(s, 7.11, 4.50, 5.4, 2.0, [
        ("Girdi geometrisi: ", "En-boy oranı korunmuş 224×224 RGB letterbox."),
        ("Normalleştirme: ", "Sabit ImageNet mean/std (testten hesaplanmadı)."),
        ("Artırma (yalnız train): ", "Yatay çevirme, ±7° dönüş, %3 öteleme, parlaklık/kontrast."),
        ("Adil bütçe: ", "Batch 16, AdamW, ağırlıklı CE, 15 epoch, 3 tohum (42, 123, 2026)."),
    ], size=11.5, space_after=9)
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[2])

    # ── Slide 4: Baseline ─────────────────────────────────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 4, "Temel Modeller", "Baseline: Çoğunluk Sınıfı ve Lojistik Regresyon", *SPEAKER_SCRIPTS[3][:2])
    add_push_transition(s)
    k1 = len(s.shapes)
    s.shapes.add_picture(str(charts["baseline_c"]), Inches(0.56), Inches(1.62), width=Inches(7.05))
    g1 = shape_ids_since(s, k1)
    k2 = len(s.shapes)
    add_styled_table(
        s, 7.82, 1.62, 4.91, 2.20,
        ["Model", "Param.", "Val F1", "Test F1", "Test AUC"],
        [
            ["Çoğunluk (benign)", "0", "0,4241", "0,3485", "0,5000"],
            ["Lojistik (C=0,1)", "1.025", "0,6100", "0,6689", "0,7348"],
        ],
        col_widths=[1.75, 0.72, 0.80, 0.80, 0.84],
        font_size=10, header_size=9.2, highlight_row=1,
    )
    add_callout(
        s, 7.82, 4.06, 4.91, 1.38,
        "C SEÇİMİ VE YAKINSAMA",
        "32×32 gri piksel vektörü (1.024 öznitelik) + train-only StandardScaler + dengeli L-BFGS. "
        "C=0,1 en yüksek val Macro-F1 (0,6100) ve uyarısız yakınsama (319 iter.) verdi. C=10 iterasyon sınırına takıldı.",
        accent="teal", body_size=10.3, title_size=9.5,
    )
    add_callout(
        s, 7.82, 5.62, 4.91, 1.12,
        "NEDEN GÜÇLÜ ALT SINIR?",
        "Çoğunluk kuralı %73,64 val doğruluğa rağmen 0 malign yakaladı. Lojistik regresyon testte %62,83 malign recall elde etti.",
        accent="terra", body_size=10.3, title_size=9.5,
    )
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[3])

    # ── Slide 5: Model A Architecture & Search ────────────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 5, "Model A · Sıfırdan CNN", "Model A: Özel Mimari ve Manuel Ayar Araması", *SPEAKER_SCRIPTS[4][:2])
    add_push_transition(s)
    k1 = len(s.shapes)
    add_rect(s, 0.60, 1.56, 6.20, 1.65, fill_key="card", line_key="border", line_pt=0.8)
    add_rect(s, 0.60, 1.56, 0.08, 1.65, fill_key="teal")
    add_text(s, 0.84, 1.72, 5.7, 0.28, "MİMARİ · RASTGELE BAŞLANGIÇ (PRETRAINED YOK)", font=FONT_MONO, size=9.5, color="teal", bold=True)
    add_bullets(s, 0.84, 2.04, 5.75, 1.10, [
        ("4 blok: ", "32 → 64 → 128 → 256 (Conv3×3 → BN → ReLU → MaxPool)."),
        ("Başlık: ", "AdaptiveAvgPool(1) → Flatten → Dropout(0,3) → Linear(256, 2)."),
        ("Parametre: ", "389.410 eğitilebilir parametre (3 bloklu A1: 93.730)."),
    ], size=11, space_after=6)

    add_styled_table(
        s, 0.60, 3.44, 6.20, 1.98,
        ["Deneme", "Bloklar", "LR", "Epoch", "Val F1", "Val AUC"],
        [
            ["A1", "32→64→128", "1e-3", "2 / 6", "0,5828", "0,6429"],
            ["A2 ★", "32→64→128→256", "1e-3", "4 / 8", "0,6186", "0,6894"],
            ["A3", "32→64→128→256", "3e-4", "1 / 5", "0,6028", "0,6590"],
        ],
        col_widths=[0.95, 1.95, 0.72, 0.82, 0.88, 0.88],
        font_size=10, header_size=9.5, highlight_row=1,
    )
    add_callout(
        s, 0.60, 5.66, 6.20, 1.05,
        "FİNAL 3 TOHUM DOĞRULAMA ÖZETİ (A2)",
        "Val Macro-F1: 0,6311 ± 0,0142  ·  Doğruluk: %71,03 ± 3,01 yp  ·  Malign Recall: %48,31 ± 12,82 yp  ·  ROC-AUC: 0,7068 ± 0,0228",
        accent="terra", body_size=10.3, title_size=9.5,
    )
    g1 = shape_ids_since(s, k1)
    k2 = len(s.shapes)
    s.shapes.add_picture(str(charts["model_a_search"]), Inches(7.02), Inches(1.80), width=Inches(5.72))
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[4])

    # ── Slide 6: Model A Learning Curves ──────────────────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 6, "Model A · Eğitim Dinamiği", "Model A Öğrenme Eğrileri (3 Tohum)", *SPEAKER_SCRIPTS[5][:2])
    add_push_transition(s)
    k1 = len(s.shapes)
    s.shapes.add_picture(str(charts["model_a_curves"]), Inches(0.55), Inches(1.48), width=Inches(12.22))
    g1 = shape_ids_since(s, k1)
    k2 = len(s.shapes)
    add_rect(s, 0.60, 6.08, 12.13, 0.82, fill_key="card", line_key="border", line_pt=0.8)
    add_rect(s, 0.60, 6.08, 0.08, 0.82, fill_key="terra")
    add_text(
        s, 0.84, 6.18, 11.7, 0.64,
        "Gözlem: Eğitim kaybı düzenli düşerken doğrulama kaybı ve Macro-F1 epoch'lar arasında sert salınımlar gösterdi "
        "(sınıf ağırlıklı CE altında karar eşiği kayması). Erken durdurma 8–9. epoch'larda tetiklendi; en iyi ağırlıklar E4 (seed 42, 123) ve E5'te (seed 2026) yakalandı.",
        font=FONT_SANS, size=11.3, color="ink", line_spacing=1.22,
    )
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[5])

    # ── Slide 7: Model B + ImageNet Non-Overlap ───────────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 7, "Model B · Aktarım Öğrenmesi", "Model B (ResNet-18) ve Ön Eğitim Örtüşmeme Kontrolü", *SPEAKER_SCRIPTS[6][:2])
    add_push_transition(s)
    k1 = len(s.shapes)
    add_styled_table(
        s, 0.60, 1.56, 12.13, 2.15,
        ["Senaryo", "Eğitilen Katmanlar", "Eğitilebilir / Toplam", "Başlık / Omurga LR", "Max Epoch", "Val Macro-F1 (3 seed)"],
        [
            ["B1 · Öznitelik çıkarma", "Yalnız fc (omurga dondurulmuş)", "1.026 / 11.177.538", "1e-3 / —", "3", "0,6142 ± 0,0245"],
            ["B2 · Kısmi ince ayar", "layer4 + fc (B1'den başlar)", "8.394.754 / 11.177.538", "3e-4 / 1e-4", "B1 + 12", "0,7670 ± 0,0344"],
            ["B3 · Tam ince ayar ★", "Tüm ağ (B1'den başlar)", "11.177.538 / 11.177.538", "1e-4 / 1e-5", "B1 + 12", "0,8038 ± 0,0048"],
        ],
        col_widths=[2.35, 2.95, 2.20, 1.65, 1.05, 1.93],
        font_size=10.5, header_size=9.5, highlight_row=2,
    )
    add_text(s, 0.60, 3.80, 12.13, 0.28, "Kaynak ağırlıklar: torchvision.models.ResNet18_Weights.IMAGENET1K_V1  ·  Başlık: Dropout(0,3) → Linear(512, 2)  ·  Dondurulan BatchNorm katmanları eval() modunda tutuldu.", font=FONT_SANS, size=10.5, color="muted", italic=True)
    g1 = shape_ids_since(s, k1)

    # Dedicated provenance / non-overlap box
    k2 = len(s.shapes)
    add_rect(s, 0.60, 4.22, 12.13, 2.55, fill_key="card", line_key="border", line_pt=0.9)
    add_rect(s, 0.60, 4.22, 0.09, 2.55, fill_key="teal")
    add_text(s, 0.88, 4.38, 11.5, 0.30, "ÖN EĞİTİM VERİSİ (IMAGENET-1K) – THYROIDXL RESMÎ TEST ÖRTÜŞMEME KONTROLÜ", font=FONT_MONO, size=10, color="teal", bold=True)
    for i, (h, b) in enumerate((
        ("1. Kronolojik Ayrım", "IMAGENET1K_V1 ağırlıkları 2012 (ILSVRC-2012) verisinde eğitildi; ThyroidXL MICCAI 2025'te yayımlandı."),
        ("2. Alan & Modalite Ayrımı", "ImageNet-1K doğal nesne fotoğrafları içerir; B-mode tiroid ultrasonografisi sınıfı yoktur."),
        ("3. Erişim & Kaynak Ayrımı", "ImageNet açık web derlemesidir; ThyroidXL tek merkezli, izinli (gated) hastane verisidir."),
    )):
        cx = 0.88 + i * 3.88
        add_text(s, cx, 4.82, 3.60, 0.28, h, font=FONT_SANS, size=11.5, color="ink", bold=True)
        add_text(s, cx, 5.12, 3.60, 0.85, b, font=FONT_SANS, size=10.5, color="muted", line_spacing=1.22)
    add_rect(s, 0.88, 6.08, 11.55, 0.012, fill_key="border")
    add_text(
        s, 0.88, 6.18, 11.55, 0.48,
        "Kontrolün kapsamı (açık sınırlılık): Bu doğrulama kaynak dokümantasyonuna dayalı bir köken (provenance) incelemesidir. "
        "ImageNet-1K'nin ~1,28M ham görüntüsü yerel ortama indirilip piksel/hash taraması yapılmamıştır; ThyroidXL iç bölme sızıntısı (SHA-256 = 0) ayrıca doğrulanmıştır.",
        font=FONT_SANS, size=9.5, color="ink", italic=True, line_spacing=1.18,
    )
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[6])

    # ── Slide 8: Model B Learning Curves ──────────────────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 8, "Model B · Eğitim Dinamiği", "Model B Öğrenme Eğrileri (Seed 42: B1 → B2 → B3)", *SPEAKER_SCRIPTS[7][:2])
    add_push_transition(s)
    k1 = len(s.shapes)
    s.shapes.add_picture(str(charts["model_b_curves"]), Inches(0.55), Inches(1.48), width=Inches(12.22))
    g1 = shape_ids_since(s, k1)
    k2 = len(s.shapes)
    add_rect(s, 0.60, 6.08, 12.13, 0.82, fill_key="card", line_key="border", line_pt=0.8)
    add_rect(s, 0.60, 6.08, 0.08, 0.82, fill_key="teal")
    add_text(
        s, 0.84, 6.18, 11.7, 0.64,
        "Gözlem: B1 3 epoch'ta doygunluğa ulaştı. B2, E6'daki 0,7965 zirvesinden sonra aşırı öğrenme belirtisi gösterdi (train artarken val düştü). "
        "B3 küçük oranlarla (1e-4 / 1e-5) E11'e kadar dengeli iyileşti; aynı örüntü Seed 123 ve 2026'da da tekrarlandı (B3 val SS = ±0,0048).",
        font=FONT_SANS, size=11.3, color="ink", line_spacing=1.22,
    )
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[7])

    # ── Slide 9: Official Test Comparison ─────────────────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 9, "Resmî Test · Ana Sonuçlar", "Birleşik Karşılaştırma Tablosu (2.094 Test Görüntüsü)", *SPEAKER_SCRIPTS[8][:2])
    add_push_transition(s)
    t_rows = []
    for r in ea["comparison_table"]:
        def fs(m):
            val = m["mean"]
            sd = m["sample_std"]
            return f"{fmt_tr(val, 4)} ± {fmt_tr(sd, 4)}" if sd is not None else fmt_tr(val, 4)
        def fp(m):
            val = m["mean"] * 100
            sd = m["sample_std"]
            return f"%{val:.2f} ± {sd*100:.2f}".replace(".", ",") if sd is not None else f"%{val:.2f}".replace(".", ",")
        t_rows.append([
            r["label"],
            f"{r['trainable_parameters']:,}".replace(",", "."),
            fs(r["val_macro_f1"]),
            fs(r["test_metrics"]["macro_f1"]),
            fp(r["test_metrics"]["accuracy"]),
            fp(r["test_metrics"]["recall_malignant"]),
            fs(r["test_metrics"]["roc_auc"]),
        ])
    k1 = len(s.shapes)
    add_styled_table(
        s, 0.60, 1.44, 12.13, 2.26,
        ["Model / Senaryo", "Eğitil. Param.", "Val Macro-F1", "Test Macro-F1", "Test Doğruluk", "Malign Recall", "Test ROC-AUC"],
        t_rows,
        col_widths=[2.65, 1.35, 1.65, 1.75, 1.55, 1.60, 1.58],
        font_size=9.5, header_size=9.2, highlight_row=5,
    )
    g1 = shape_ids_since(s, k1)
    k2 = len(s.shapes)
    s.shapes.add_picture(str(charts["official_test"]), Inches(1.30), Inches(3.78), height=Inches(2.56))
    # Bottom insight strip (patient-level + honest logistic note)
    add_rect(s, 0.60, 6.40, 12.13, 0.56, fill_key="card", line_key="border", line_pt=0.75)
    add_rect(s, 0.60, 6.40, 0.08, 0.56, fill_key="green")
    b3_pm = pm["b3"]["metrics"]
    add_text(
        s, 0.82, 6.44, 11.75, 0.48,
        f"Ek hasta düzeyi (n=739, ort. olasılık ≥ 0,5):  B3 Macro-F1 {fmt_tr(b3_pm['macro_f1']['mean'], 4)} ± {fmt_tr(b3_pm['macro_f1']['sample_std'], 4)}  ·  "
        f"Doğruluk {fmt_pct(b3_pm['accuracy']['mean'])}  ·  ROC-AUC {fmt_tr(b3_pm['roc_auc']['mean'], 4)}\n"
        "Dürüst not: Lojistik regresyon (0,6689), resmî testte Model A (0,6374) ve B1'i (0,6572) geçti.",
        font=FONT_SANS, size=9.8, color="ink", bold=True, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18,
    )
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[8])

    # ── Slide 10: Error Analysis ──────────────────────────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 10, "Hata Analizi", "Model A vs Model B3 · Anonim Hata Analizi", *SPEAKER_SCRIPTS[9][:2])
    add_push_transition(s)
    k1 = len(s.shapes)
    s.shapes.add_picture(str(charts["error_analysis"]), Inches(0.95), Inches(1.40), height=Inches(3.76))
    g1 = shape_ids_since(s, k1)
    k2 = len(s.shapes)
    ea_cards = (
        ("FN AĞIRLIKLI ASİMETRİ", "terra",
         "Model A ort. 481,7 malign görüntüyü kaçırdı (B3: 238,7). Ortak 193,7 hatanın %70,4'ü (136,3) her iki modelin benign sandığı zorlu malign vakalardır."),
        ("OLASILIK KESKİNLİĞİ", "teal",
         "Model A olasılıkları 0,5 civarına sıkıştırdığı için 'çekingen' tahmin yapar. B3 daha keskindir: 58,0 yüksek güv. FP (p≥0,80) ve 89,0 yüksek güv. FN (p≤0,20)."),
        ("ÇOKLU GÖRÜNTÜ TUTARSIZLIĞI", "amber",
         "707 çoklu görüntülü test hastasında aynı hastanın farklı kesitlerine çelişkili tahmin: Model A %27,5 ± 3,4 · B3 %28,3 ± 0,8. Hasta ortalaması skoru artırır."),
    )
    for i, (ttl, acc, txt) in enumerate(ea_cards):
        cx = 0.60 + i * 4.14
        add_callout(s, cx, 5.40, 3.85, 1.48, ttl, txt, accent=acc, body_size=9.8, title_size=9.3)
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[9])

    # ── Slide 11: Answer & Limitations ────────────────────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 11, "Değerlendirme & Sınırlılıklar", "Araştırma Sorusunun Yanıtı ve Sınırlılıklar", *SPEAKER_SCRIPTS[10][:2])
    add_push_transition(s)
    k1 = len(s.shapes)
    add_callout(
        s, 0.60, 1.52, 12.13, 1.38,
        "SORUNUN DOĞRUDAN YANITI",
        "Evet — aktarım öğrenmesi büyük katkı sağlamıştır; ancak omurganın ince ayarlanması (B2 ve B3) kritik olmuştur. "
        "B3, görüntü düzeyinde Model A'ya göre +0,1763, lojistik regresyona göre +0,1447 ve donuk omurgalı B1'e göre +0,1565 Macro-F1 artışı sağladı "
        "(0,8136 vs 0,6374 / 0,6689 / 0,6572).",
        accent="green", body_size=13.0, title_size=10,
    )
    g1 = shape_ids_since(s, k1)
    k2 = len(s.shapes)
    lims = (
        ("01 · MİMARİ KAPASİTE FARKI", "Model A (389.410 param.) ve ResNet-18 (11,18M param.) farklı kapasitededir; performans farkı yalnız ön eğitime nedensel olarak atfedilemez. Gelecek adım: sıfırdan ResNet18(weights=None) ablasyonu."),
        ("02 · TEK MERKEZ & ORAN KAYMASI", "ThyroidXL tek merkezli veridir. Malign oranı geliştirmede %26,0 iken resmî testte %46,5'tir; bu ön olasılık kayması karar eşiğini ve FN sayısını doğrudan etkiler."),
        ("03 · DONANIM VE EŞİK KALİBRASYONU", "Model A RTX 4060'ta, Model B RTX 3050'de, Baseline CPU'da çalıştı; adil bütçe 15 epoch üst sınırı ile korundu. B3 sabit 0,5 eşiğinde her ~4 malign'den 1'ini kaçırmaktadır."),
        ("04 · KLİNİK KULLANIM & TARAMA SINIRI", "Akademik prototiptir; klinik tanı amacıyla kullanılamaz. Birebir SHA-256 ve hasta/dosya adı sızıntı kontrolü tamamlandı; yakın kopya ve ultrason overlay taraması gelecek çalışmadır."),
    )
    for i, (ttl, txt) in enumerate(lims):
        row = i // 2
        col = i % 2
        cx = 0.60 + col * 6.21
        cy = 3.22 + row * 1.82
        add_rect(s, cx, cy, 5.92, 1.56, fill_key="card", line_key="border", line_pt=0.8)
        add_rect(s, cx, cy, 5.92, 0.06, fill_key="terra" if row == 0 else "teal")
        add_text(s, cx + 0.22, cy + 0.18, 5.48, 0.28, ttl, font=FONT_MONO, size=10, color="terra_dark" if row == 0 else "teal", bold=True)
        add_text(s, cx + 0.22, cy + 0.50, 5.48, 0.96, txt, font=FONT_SANS, size=10.8, color="ink", line_spacing=1.22)
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[10])

    # ── Slide 12: Reproducibility & IEEE References ───────────────────────────
    s = prs.slides.add_slide(blank)
    add_header(s, 12, "Yeniden Üretilebilirlik & Kaynakça", "Yeniden Üretilebilirlik, Teslim ve Kaynakça (IEEE)", *SPEAKER_SCRIPTS[11][:2])
    add_push_transition(s)
    k1 = len(s.shapes)
    add_rect(s, 0.60, 1.56, 5.10, 4.95, fill_key="card", line_key="border", line_pt=0.8)
    add_rect(s, 0.60, 1.56, 0.08, 4.95, fill_key="green")
    add_text(s, 0.86, 1.76, 4.6, 0.28, "YENİDEN ÜRETİLEBİLİRLİK & TESLİM", font=FONT_MONO, size=10, color="green", bold=True)
    add_bullets(s, 0.86, 2.18, 4.6, 4.0, [
        ("Depo: ", "github.com/yusa447/ThyroidAI (main dalı)"),
        ("Not defterleri: ", "ThyroidAI_FET312_1 / _2 / _3.ipynb"),
        ("Veri revizyonu: ", "b15fe293bd74f1a8a4f05bf88bcdf06a1934125f"),
        ("Manifest hash: ", "21847fd9… (tüm dallarda birebir aynı)"),
        ("Tohumlar: ", "42, 123, 2026 (ort. ± örnek SS)"),
        ("Ortam: ", "README.md, requirements.txt, config YAML"),
        ("Gizlilik: ", "Ham veri ve checkpoint'ler repoda yok"),
    ], size=11.0, space_after=11, line_spacing=1.20)
    g1 = shape_ids_since(s, k1)

    k2 = len(s.shapes)
    add_rect(s, 6.02, 1.56, 6.71, 4.95, fill_key="card", line_key="border", line_pt=0.8)
    add_rect(s, 6.02, 1.56, 0.08, 4.95, fill_key="terra")
    add_text(s, 6.28, 1.76, 6.2, 0.28, "KAYNAKÇA (IEEE)", font=FONT_MONO, size=10, color="terra", bold=True)
    refs = (
        '[1] V. H. Duong vd., "ThyroidXL: Advancing Thyroid Nodule Diagnosis with an Expert-Labeled, Pathology-Validated Dataset," in Proc. MICCAI, 2025, doi: 10.1007/978-3-032-05182-0_60.',
        '[2] VNPT-AI, "ThyroidXL (Dataset)," Hugging Face, rev. b15fe293bd74f1a8a4f05bf88bcdf06a1934125f. Erişim: https://huggingface.co/datasets/VNPT-AI/ThyroidXL',
        '[3] O. Russakovsky vd., "ImageNet Large Scale Visual Recognition Challenge," Int. J. Comput. Vis., c. 115, s. 3, ss. 211–252, 2015, doi: 10.1007/s11263-015-0816-y.',
        '[4] K. He, X. Zhang, S. Ren ve J. Sun, "Deep Residual Learning for Image Recognition," in Proc. IEEE CVPR, 2016, ss. 770–778, doi: 10.1109/CVPR.2016.90.',
        '[5] PyTorch Contributors, "ResNet18 — Torchvision Models (IMAGENET1K_V1)." Erişim: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html',
        '[6] F. Pedregosa vd., "Scikit-learn: Machine Learning in Python," J. Mach. Learn. Res., c. 12, ss. 2825–2830, 2011.',
    )
    tb = s.shapes.add_textbox(Inches(6.28), Inches(2.14), Inches(6.22), Inches(4.15))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, ref in enumerate(refs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(9)
        p.line_spacing = 1.18
        run = p.add_run()
        run.text = ref
        run.font.name = FONT_SANS
        run.font.size = Pt(9.4)
        run.font.color.rgb = rgb("ink")

    add_text(s, 0.60, 6.66, 12.13, 0.30, "Teşekkür ederiz — Sorularınız için hazırız.", font=FONT_SERIF, size=14, color="terra_dark", bold=True, align=PP_ALIGN.CENTER)
    g2 = shape_ids_since(s, k2)
    add_click_slide_in_animations(s, [g1, g2])
    set_notes(s, *SPEAKER_SCRIPTS[11])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(PPTX_PATH)
    return PPTX_PATH


# ── Build self-contained fullscreen HTML deck ─────────────────────────────────
def b64_img(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build_html(data: dict, charts: dict[str, Path]):
    ea = data["ea"]
    pm = ea["patient_level_aggregation"]
    b3_pm = pm["b3"]["metrics"]

    def esc(s: str) -> str:
        return html_lib.escape(s)

    def make_table(headers, rows, hl_row=None):
        th = "".join(f"<th>{esc(h)}</th>" for h in headers)
        trs = []
        for idx, r in enumerate(rows):
            cls = ' class="hl"' if hl_row is not None and idx == hl_row else ""
            tds = "".join(f"<td>{esc(c)}</td>" for c in r)
            trs.append(f"<tr{cls}>{tds}</tr>")
        return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"

    t_rows = []
    for r in ea["comparison_table"]:
        def fs(m):
            return f"{fmt_tr(m['mean'], 4)} ± {fmt_tr(m['sample_std'], 4)}" if m["sample_std"] is not None else fmt_tr(m["mean"], 4)
        def fp(m):
            val = m["mean"] * 100
            sd = m["sample_std"]
            return f"%{val:.2f} ± {sd*100:.2f}".replace(".", ",") if sd is not None else f"%{val:.2f}".replace(".", ",")
        t_rows.append([
            r["label"],
            f"{r['trainable_parameters']:,}".replace(",", "."),
            fs(r["val_macro_f1"]),
            fs(r["test_metrics"]["macro_f1"]),
            fp(r["test_metrics"]["accuracy"]),
            fp(r["test_metrics"]["recall_malignant"]),
            fs(r["test_metrics"]["roc_auc"]),
        ])

    slides_html = [
        # 1. Cover
        f"""
        <section class="slide cover active" data-speaker="{esc(SPEAKER_SCRIPTS[0][0])}" data-time="{SPEAKER_SCRIPTS[0][1]}" data-note="{esc(SPEAKER_SCRIPTS[0][2])}">
          <div class="cover-bar"></div>
          <div class="cover-inner">
            <div class="eyebrow">DERİN ÖĞRENME (FET312) · FİNAL PROJESİ SUNUMU</div>
            <h1 class="cover-title">Tiroid Nodüllerinde Aktarım Öğrenmesi<br>Daha Başarılı mı?</h1>
            <p class="cover-sub">ThyroidXL B-mode ultrason görüntülerinde temel modeller, sıfırdan özel CNN (Model A) ve ImageNet ön eğitimli ResNet-18 (B1 / B2 / B3) karşılaştırması</p>
            <div class="kpi-strip" data-step="1">
              <div class="kpi"><span>VERİ SETİ</span><strong>11.635 görüntü</strong><small>4.093 hasta · ThyroidXL</small></div>
              <div class="kpi"><span>EN İYİ TEST MACRO-F1</span><strong>0,8136 ± 0,0123</strong><small>Model B3 (görüntü düzeyi)</small></div>
              <div class="kpi"><span>HASTA DÜZEYİ ROC-AUC</span><strong>0,9321 ± 0,0068</strong><small>Model B3 (739 test hastası)</small></div>
              <div class="kpi"><span>TOHUM & PROTOKOL</span><strong>3 tohum · Sızıntısız</strong><small>42, 123, 2026 · tek test</small></div>
            </div>
            <div class="team-row" data-step="1">
              <div><strong>Yuşa Tekdemir</strong><code>23040101033</code><small>Model B · Entegrasyon · Resmî Test</small></div>
              <div><strong>Hogır Tasman</strong><code>24040101013</code><small>Veri Hattı · Baseline · Model A</small></div>
              <div><strong>Hamza Yazıcı</strong><code>23040101120</code><small>Problem · Hata Analizi · Sonuç</small></div>
            </div>
            <div class="cover-foot">İstanbul Topkapı Üniversitesi · 24 Aralık 2026 · Akademik değerlendirme prototipidir; klinik tanı amacıyla kullanılamaz.</div>
          </div>
        </section>""",
        # 2. Problem
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[1][0])}" data-time="{SPEAKER_SCRIPTS[1][1]}" data-note="{esc(SPEAKER_SCRIPTS[1][2])}">
          {slide_hdr_html(2, "PROBLEM TANIMI", "Problem, Görev ve Araştırma Sorusu", SPEAKER_SCRIPTS[1][0], SPEAKER_SCRIPTS[1][1])}
          <div class="callout terra" data-step="1">
            <div class="callout-label">ARAŞTIRMA SORUSU</div>
            <p class="lead">Aynı hasta bazlı ThyroidXL bölümlerinde ImageNet ön eğitimli ResNet-18’in B1, B2 ve B3 uyarlamaları, tiroid nodülü malignite sınıflandırmasında (benign = 0 / malignant = 1) sıfırdan eğitilen özel CNN’e (Model A) ve basit temel modellere göre görüntü düzeyinde Macro-F1’i ne kadar değiştirir?</p>
          </div>
          <div class="grid-3" data-step="2">
            <div class="card top-teal"><div class="card-tag teal">GÖREV & GİRDİ</div><ul>
              <li><b>Veri türü:</b> B-mode tiroid ultrason görüntüsü (PNG).</li>
              <li><b>Görev:</b> İkili sınıflandırma (2 logit, argmax).</li>
              <li><b>Yalnız görüntü:</b> Maske, bbox, TI-RADS veya hasta bilgisi yok.</li>
              <li><b>Amaç:</b> Klinik tanı değil, adil akademik kıyas.</li>
            </ul></div>
            <div class="card top-terra"><div class="card-tag terra">NEDEN MACRO-F1?</div><ul>
              <li><b>Dengesizlik:</b> Eğitim/doğrulamada malign oranı ~%26.</li>
              <li><b>Tuzak:</b> Her şeye benign demek %73,6 doğruluk alır.</li>
              <li><b>Adalet:</b> Macro-F1 iki sınıfa da eşit ağırlık verir.</li>
              <li><b>İkincil:</b> Accuracy, malign recall, özgüllük, ROC-AUC.</li>
            </ul></div>
            <div class="card top-green"><div class="card-tag green">ÜÇ MODEL AİLESİ</div><ul>
              <li><b>Baseline:</b> Çoğunluk sınıfı ve 32×32 lojistik regresyon.</li>
              <li><b>Model A:</b> Sıfırdan rastgele ağırlıklı özel CNN.</li>
              <li><b>Model B:</b> ResNet-18 (IMAGENET1K_V1): B1, B2 ve B3.</li>
              <li><b>Tek protokol:</b> Aynı bölme, 15 epoch, 3 tohum.</li>
            </ul></div>
          </div>
        </section>""",
        # 3. Dataset
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[2][0])}" data-time="{SPEAKER_SCRIPTS[2][1]}" data-note="{esc(SPEAKER_SCRIPTS[2][2])}">
          {slide_hdr_html(3, "VERİ VE PROTOKOL", "Veri Seti (ThyroidXL) ve Sızıntısız Ortak Protokol", SPEAKER_SCRIPTS[2][0], SPEAKER_SCRIPTS[2][1])}
          <div data-step="1">{make_table(
            ["Bölüm", "Görüntü", "Hasta", "Benign", "Malign", "Malign %", "Kullanım Amacı"],
            [
              ["Eğitim (Train)", "7.633", "2.684", "5.647", "1.986", "%26,0", "Eğitim, scaler ve sınıf ağırlığı"],
              ["Doğrulama (Val)", "1.908", "670", "1.405", "503", "%26,4", "Hiperparametre, epoch ve senaryo seçimi"],
              ["Resmî Test (Kilitli)", "2.094", "739", "1.120", "974", "%46,5", "En sonda bir kez final değerlendirme"],
              ["Toplam", "11.635", "4.093", "8.172", "3.463", "%29,8", "Tek merkezli patoloji doğrulamalı veri"],
            ], hl_row=2
          )}</div>
          <div class="grid-2 mt-lg" data-step="2">
            <div class="card left-teal"><div class="card-tag teal">SIZINTISIZLIK VE BÜTÜNLÜK KONTROLLERİ</div><ul>
              <li><b>Hasta bazlı bölme:</b> Random(42) ile sınıfa göre katmanlı %20 doğrulama.</li>
              <li><b>Sıfır çakışma:</b> Train / val / test arası hasta = 0, dosya = 0, SHA-256 = 0.</li>
              <li><b>Kilitli revizyon:</b> <code>b15fe293…</code> · manifest <code>21847fd9…</code></li>
              <li><b>Gizlilik:</b> Ham veri ve hasta kimlikleri repoda yer almaz (gated erişim).</li>
            </ul></div>
            <div class="card left-terra"><div class="card-tag terra">ORTAK EĞİTİM VE ÖN İŞLEME BÜTÇESİ</div><ul>
              <li><b>Girdi geometrisi:</b> En-boy oranı korunmuş 224×224 RGB letterbox.</li>
              <li><b>Normalleştirme:</b> Sabit ImageNet mean/std (testten hesaplanmadı).</li>
              <li><b>Artırma (yalnız train):</b> Yatay çevirme, ±7° dönüş, %3 öteleme, parlaklık/kontrast.</li>
              <li><b>Adil bütçe:</b> Batch 16, AdamW, ağırlıklı CE, 15 epoch, 3 tohum (42, 123, 2026).</li>
            </ul></div>
          </div>
        </section>""",
        # 4. Baseline
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[3][0])}" data-time="{SPEAKER_SCRIPTS[3][1]}" data-note="{esc(SPEAKER_SCRIPTS[3][2])}">
          {slide_hdr_html(4, "TEMEL MODELLER", "Baseline: Çoğunluk Sınıfı ve Lojistik Regresyon", SPEAKER_SCRIPTS[3][0], SPEAKER_SCRIPTS[3][1])}
          <div class="split-wide">
            <img class="chart" data-step="1" src="{b64_img(charts['baseline_c'])}" alt="Baseline C seçimi">
            <div class="stack" data-step="2">
              {make_table(
                ["Model", "Param.", "Val F1", "Test F1", "Test AUC"],
                [["Çoğunluk (benign)", "0", "0,4241", "0,3485", "0,5000"], ["Lojistik (C=0,1)", "1.025", "0,6100", "0,6689", "0,7348"]],
                hl_row=1
              )}
              <div class="callout teal compact"><div class="callout-label">C SEÇİMİ VE YAKINSAMA</div><p>32×32 gri piksel vektörü (1.024 öznitelik) + train-only StandardScaler + dengeli L-BFGS. <b>C=0,1</b> en yüksek val Macro-F1 (0,6100) ve uyarısız yakınsama (319 iter.) verdi. C=10 iterasyon sınırına takıldı.</p></div>
              <div class="callout terra compact"><div class="callout-label">NEDEN GÜÇLÜ ALT SINIR?</div><p>Çoğunluk kuralı %73,64 val doğruluğa rağmen 0 malign yakaladı. Lojistik regresyon testte %62,83 malign recall elde etti.</p></div>
            </div>
          </div>
        </section>""",
        # 5. Model A
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[4][0])}" data-time="{SPEAKER_SCRIPTS[4][1]}" data-note="{esc(SPEAKER_SCRIPTS[4][2])}">
          {slide_hdr_html(5, "MODEL A · SIFIRDAN CNN", "Model A: Özel Mimari ve Manuel Ayar Araması", SPEAKER_SCRIPTS[4][0], SPEAKER_SCRIPTS[4][1])}
          <div class="split-even">
            <div class="stack" data-step="1">
              <div class="card left-teal compact"><div class="card-tag teal">MİMARİ · RASTGELE BAŞLANGIÇ</div><ul>
                <li><b>4 blok:</b> 32 → 64 → 128 → 256 (Conv3×3 → BN → ReLU → MaxPool).</li>
                <li><b>Başlık:</b> AdaptiveAvgPool(1) → Flatten → Dropout(0,3) → Linear(256, 2).</li>
                <li><b>Parametre:</b> 389.410 eğitilebilir parametre (3 bloklu A1: 93.730).</li>
              </ul></div>
              {make_table(
                ["Deneme", "Bloklar", "LR", "Epoch", "Val F1", "Val AUC"],
                [
                  ["A1", "32→64→128", "1e-3", "2 / 6", "0,5828", "0,6429"],
                  ["A2 ★", "32→64→128→256", "1e-3", "4 / 8", "0,6186", "0,6894"],
                  ["A3", "32→64→128→256", "3e-4", "1 / 5", "0,6028", "0,6590"],
                ], hl_row=1
              )}
              <div class="callout terra compact"><div class="callout-label">FİNAL 3 TOHUM DOĞRULAMA ÖZETİ (A2)</div><p>Val Macro-F1: <b>0,6311 ± 0,0142</b> · Doğruluk: %71,03 ± 3,01 yp · Malign Recall: %48,31 ± 12,82 yp · ROC-AUC: 0,7068 ± 0,0228</p></div>
            </div>
            <img class="chart" data-step="2" src="{b64_img(charts['model_a_search'])}" alt="Model A manuel ayar araması">
          </div>
        </section>""",
        # 6. Model A curves
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[5][0])}" data-time="{SPEAKER_SCRIPTS[5][1]}" data-note="{esc(SPEAKER_SCRIPTS[5][2])}">
          {slide_hdr_html(6, "MODEL A · EĞİTİM DİNAMİĞİ", "Model A Öğrenme Eğrileri (3 Tohum)", SPEAKER_SCRIPTS[5][0], SPEAKER_SCRIPTS[5][1])}
          <img class="chart full" data-step="1" src="{b64_img(charts['model_a_curves'])}" alt="Model A 3 seed eğrileri">
          <div class="callout terra compact mt-sm" data-step="2"><p><b>Gözlem:</b> Eğitim kaybı düzenli düşerken doğrulama kaybı ve Macro-F1 epoch’lar arasında sert salınımlar gösterdi (sınıf ağırlıklı CE altında karar eşiği kayması). Erken durdurma 8–9. epoch’larda tetiklendi; en iyi ağırlıklar E4 (seed 42, 123) ve E5’te (seed 2026) yakalandı.</p></div>
        </section>""",
        # 7. Model B + Non-Overlap
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[6][0])}" data-time="{SPEAKER_SCRIPTS[6][1]}" data-note="{esc(SPEAKER_SCRIPTS[6][2])}">
          {slide_hdr_html(7, "MODEL B · AKTARIM ÖĞRENMESİ", "Model B (ResNet-18) ve Ön Eğitim Örtüşmeme Kontrolü", SPEAKER_SCRIPTS[6][0], SPEAKER_SCRIPTS[6][1])}
          <div data-step="1">{make_table(
            ["Senaryo", "Eğitilen Katmanlar", "Eğitilebilir / Toplam", "Başlık / Omurga LR", "Max Epoch", "Val Macro-F1 (3 seed)"],
            [
              ["B1 · Öznitelik çıkarma", "Yalnız fc (omurga dondurulmuş)", "1.026 / 11.177.538", "1e-3 / —", "3", "0,6142 ± 0,0245"],
              ["B2 · Kısmi ince ayar", "layer4 + fc (B1’den başlar)", "8.394.754 / 11.177.538", "3e-4 / 1e-4", "B1 + 12", "0,7670 ± 0,0344"],
              ["B3 · Tam ince ayar ★", "Tüm ağ (B1’den başlar)", "11.177.538 / 11.177.538", "1e-4 / 1e-5", "B1 + 12", "0,8038 ± 0,0048"],
            ], hl_row=2
          )}
          <p class="tiny-note">Kaynak ağırlıklar: <code>torchvision.models.ResNet18_Weights.IMAGENET1K_V1</code> · Başlık: <code>Dropout(0,3) → Linear(512, 2)</code> · Dondurulan BatchNorm katmanları <code>eval()</code> modunda tutuldu.</p></div>
          <div class="card left-teal mt-sm" data-step="2">
            <div class="card-tag teal">ÖN EĞİTİM VERİSİ (IMAGENET-1K) – THYROIDXL RESMÎ TEST ÖRTÜŞMEME KONTROLÜ</div>
            <div class="grid-3 tight">
              <div><strong>1. Kronolojik Ayrım</strong><p>IMAGENET1K_V1 ağırlıkları 2012 (ILSVRC-2012) verisinde eğitildi; ThyroidXL MICCAI 2025’te yayımlandı.</p></div>
              <div><strong>2. Alan & Modalite Ayrımı</strong><p>ImageNet-1K doğal nesne fotoğrafları içerir; B-mode tiroid ultrasonografisi sınıfı yoktur.</p></div>
              <div><strong>3. Erişim & Kaynak Ayrımı</strong><p>ImageNet açık web derlemesidir; ThyroidXL tek merkezli, izinli (gated) hastane verisidir.</p></div>
            </div>
            <div class="scope-note"><b>Kontrolün kapsamı (açık sınırlılık):</b> Bu doğrulama kaynak dokümantasyonuna dayalı bir köken (provenance) incelemesidir. ImageNet-1K’nin ~1,28M ham görüntüsü yerel ortama indirilip piksel/hash taraması yapılmamıştır; ThyroidXL iç bölme sızıntısı (SHA-256 = 0) ayrıca doğrulanmıştır.</div>
          </div>
        </section>""",
        # 8. Model B curves
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[7][0])}" data-time="{SPEAKER_SCRIPTS[7][1]}" data-note="{esc(SPEAKER_SCRIPTS[7][2])}">
          {slide_hdr_html(8, "MODEL B · EĞİTİM DİNAMİĞİ", "Model B Öğrenme Eğrileri (Seed 42: B1 → B2 → B3)", SPEAKER_SCRIPTS[7][0], SPEAKER_SCRIPTS[7][1])}
          <img class="chart full" data-step="1" src="{b64_img(charts['model_b_curves'])}" alt="Model B Seed 42 eğrileri">
          <div class="callout teal compact mt-sm" data-step="2"><p><b>Gözlem:</b> B1 3 epoch’ta doygunluğa ulaştı. B2, E6’daki 0,7965 zirvesinden sonra aşırı öğrenme belirtisi gösterdi (train artarken val düştü). B3 küçük oranlarla (1e-4 / 1e-5) E11’e kadar dengeli iyileşti; aynı örüntü Seed 123 ve 2026’da da tekrarlandı (B3 val SS = ±0,0048).</p></div>
        </section>""",
        # 9. Official test
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[8][0])}" data-time="{SPEAKER_SCRIPTS[8][1]}" data-note="{esc(SPEAKER_SCRIPTS[8][2])}">
          {slide_hdr_html(9, "RESMÎ TEST · ANA SONUÇLAR", "Birleşik Karşılaştırma Tablosu (2.094 Test Görüntüsü)", SPEAKER_SCRIPTS[8][0], SPEAKER_SCRIPTS[8][1])}
          <div class="tbl-compact" data-step="1">
          {make_table(
            ["Model / Senaryo", "Eğitil. Param.", "Val Macro-F1", "Test Macro-F1", "Test Doğruluk", "Malign Recall", "Test ROC-AUC"],
            t_rows, hl_row=5
          )}
          </div>
          <img class="chart mid" data-step="2" src="{b64_img(charts['official_test'])}" alt="Resmî test karşılaştırması">
          <div class="callout green slim" data-step="2"><p><b>Ek hasta düzeyi (n=739, ort. olasılık ≥ 0,5):</b> B3 Macro-F1 <b>{fmt_tr(b3_pm['macro_f1']['mean'], 4)} ± {fmt_tr(b3_pm['macro_f1']['sample_std'], 4)}</b> · Doğruluk <b>{fmt_pct(b3_pm['accuracy']['mean'])}</b> · ROC-AUC <b>{fmt_tr(b3_pm['roc_auc']['mean'], 4)}</b> &nbsp;|&nbsp; Dürüst not: Lojistik regresyon (0,6689), testte Model A (0,6374) ve B1’i (0,6572) geçti.</p></div>
        </section>""",
        # 10. Error analysis
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[9][0])}" data-time="{SPEAKER_SCRIPTS[9][1]}" data-note="{esc(SPEAKER_SCRIPTS[9][2])}">
          {slide_hdr_html(10, "HATA ANALİZİ", "Model A vs Model B3 · Anonim Hata Analizi", SPEAKER_SCRIPTS[9][0], SPEAKER_SCRIPTS[9][1])}
          <img class="chart full-sm" data-step="1" src="{b64_img(charts['error_analysis'])}" alt="Karışıklık matrisleri ve hata örtüşmesi">
          <div class="grid-3 mt-sm" data-step="2">
            <div class="callout terra compact"><div class="callout-label">FN AĞIRLIKLI ASİMETRİ</div><p>Model A ort. 481,7 malign görüntüyü kaçırdı (B3: 238,7). Ortak 193,7 hatanın %70,4’ü (136,3) her iki modelin benign sandığı zorlu malign vakalardır.</p></div>
            <div class="callout teal compact"><div class="callout-label">OLASILIK KESKİNLİĞİ</div><p>Model A olasılıkları 0,5 civarına sıkıştırdığı için “çekingen” tahmin yapar. B3 daha keskindir: 58,0 yüksek güv. FP (p≥0,80) ve 89,0 yüksek güv. FN (p≤0,20).</p></div>
            <div class="callout amber compact"><div class="callout-label">ÇOKLU GÖRÜNTÜ TUTARSIZLIĞI</div><p>707 çoklu görüntülü test hastasında aynı hastanın farklı kesitlerine çelişkili tahmin: Model A %27,5 ± 3,4 · B3 %28,3 ± 0,8. Hasta ortalaması skoru artırır.</p></div>
          </div>
        </section>""",
        # 11. Answer & limitations
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[10][0])}" data-time="{SPEAKER_SCRIPTS[10][1]}" data-note="{esc(SPEAKER_SCRIPTS[10][2])}">
          {slide_hdr_html(11, "DEĞERLENDİRME & SINIRLILIKLAR", "Araştırma Sorusunun Yanıtı ve Sınırlılıklar", SPEAKER_SCRIPTS[10][0], SPEAKER_SCRIPTS[10][1])}
          <div class="callout green" data-step="1">
            <div class="callout-label">SORUNUN DOĞRUDAN YANITI</div>
            <p class="lead">Evet — aktarım öğrenmesi büyük katkı sağlamıştır; ancak <b>omurganın ince ayarlanması (B2 ve B3) kritik olmuştur.</b> B3, görüntü düzeyinde Model A’ya göre <b>+0,1763</b>, lojistik regresyona göre <b>+0,1447</b> ve donuk omurgalı B1’e göre <b>+0,1565</b> Macro-F1 artışı sağladı (0,8136 vs 0,6374 / 0,6689 / 0,6572).</p>
          </div>
          <div class="grid-2 mt-md" data-step="2">
            <div class="card top-terra compact"><div class="card-tag terra">01 · MİMARİ KAPASİTE FARKI</div><p>Model A (389.410 param.) ve ResNet-18 (11,18M param.) farklı kapasitededir; fark yalnız ön eğitime nedensel olarak atfedilemez. Gelecek adım: sıfırdan ResNet18(weights=None) ablasyonu.</p></div>
            <div class="card top-terra compact"><div class="card-tag terra">02 · TEK MERKEZ & ORAN KAYMASI</div><p>ThyroidXL tek merkezli veridir. Malign oranı geliştirmede %26,0 iken resmî testte %46,5’tir; bu ön olasılık kayması karar eşiğini ve FN sayısını doğrudan etkiler.</p></div>
            <div class="card top-teal compact"><div class="card-tag teal">03 · DONANIM & EŞİK KALİBRASYONU</div><p>Model A RTX 4060’ta, Model B RTX 3050’de, Baseline CPU’da çalıştı; adil bütçe 15 epoch üst sınırı ile korundu. B3 sabit 0,5 eşiğinde her ~4 malign’den 1’ini kaçırmaktadır.</p></div>
            <div class="card top-teal compact"><div class="card-tag teal">04 · KLİNİK KULLANIM & TARAMA SINIRI</div><p>Akademik prototiptir; klinik tanı amacıyla kullanılamaz. SHA-256 ve hasta/dosya adı kontrolü tamamlandı; yakın kopya ve ultrason overlay taraması gelecek çalışmadır.</p></div>
          </div>
        </section>""",
        # 12. Repro & IEEE
        f"""
        <section class="slide" data-speaker="{esc(SPEAKER_SCRIPTS[11][0])}" data-time="{SPEAKER_SCRIPTS[11][1]}" data-note="{esc(SPEAKER_SCRIPTS[11][2])}">
          {slide_hdr_html(12, "YENİDEN ÜRETİLEBİLİRLİK & KAYNAKÇA", "Yeniden Üretilebilirlik, Teslim ve Kaynakça (IEEE)", SPEAKER_SCRIPTS[11][0], SPEAKER_SCRIPTS[11][1])}
          <div class="split-repro">
            <div class="card left-green" data-step="1"><div class="card-tag green">YENİDEN ÜRETİLEBİLİRLİK & TESLİM</div><ul>
              <li><b>Depo:</b> github.com/yusa447/ThyroidAI (main)</li>
              <li><b>Not defterleri:</b> ThyroidAI_FET312_1 / _2 / _3.ipynb</li>
              <li><b>Veri revizyonu:</b> <code>b15fe293…</code></li>
              <li><b>Manifest hash:</b> <code>21847fd9…</code> (tüm dallarda aynı)</li>
              <li><b>Tohumlar:</b> 42, 123, 2026 (ort. ± örnek SS)</li>
              <li><b>Ortam:</b> README.md, requirements.txt, YAML</li>
              <li><b>Gizlilik:</b> Ham veri ve ağırlıklar repoda yok</li>
            </ul></div>
            <div class="card left-terra" data-step="2"><div class="card-tag terra">KAYNAKÇA (IEEE)</div><ol class="refs">
              <li>V. H. Duong vd., “ThyroidXL: Advancing Thyroid Nodule Diagnosis with an Expert-Labeled, Pathology-Validated Dataset,” in <i>Proc. MICCAI</i>, 2025, doi: 10.1007/978-3-032-05182-0_60.</li>
              <li>VNPT-AI, “ThyroidXL (Dataset),” Hugging Face, rev. <code>b15fe293bd74f1a8a4f05bf88bcdf06a1934125f</code>. Erişim: huggingface.co/datasets/VNPT-AI/ThyroidXL</li>
              <li>O. Russakovsky vd., “ImageNet Large Scale Visual Recognition Challenge,” <i>Int. J. Comput. Vis.</i>, c. 115, s. 3, ss. 211–252, 2015, doi: 10.1007/s11263-015-0816-y.</li>
              <li>K. He, X. Zhang, S. Ren ve J. Sun, “Deep Residual Learning for Image Recognition,” in <i>Proc. IEEE CVPR</i>, 2016, ss. 770–778, doi: 10.1109/CVPR.2016.90.</li>
              <li>PyTorch Contributors, “ResNet18 — Torchvision Models (IMAGENET1K_V1).” docs.pytorch.org</li>
              <li>F. Pedregosa vd., “Scikit-learn: Machine Learning in Python,” <i>J. Mach. Learn. Res.</i>, c. 12, ss. 2825–2830, 2011.</li>
            </ol></div>
          </div>
          <div class="thanks" data-step="2">Teşekkür ederiz — Sorularınız için hazırız.</div>
        </section>""",
    ]

    page = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ThyroidAI · FET312 Final Sunumu</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Newsreader:opsz,wght@6..72,500;6..72,700&family=Plus+Jakarta+Sans:wght@400;600;700&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg: {HEX['bg']};
    --bg-deep: {HEX['bg_deep']};
    --card: {HEX['card']};
    --ink: {HEX['ink']};
    --muted: {HEX['muted']};
    --border: {HEX['border']};
    --terra: {HEX['terra']};
    --terra-dark: {HEX['terra_dark']};
    --teal: {HEX['teal']};
    --green: {HEX['green']};
    --amber: {HEX['amber']};
    --serif: 'Newsreader', Georgia, serif;
    --sans: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif;
    --mono: 'JetBrains Mono', 'Cascadia Mono', Consolas, monospace;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: #171513; color: var(--ink); font-family: var(--sans); overflow: hidden;
  }}
  .stage {{
    position: relative; width: 100vw; height: 100vh;
    display: flex; align-items: center; justify-content: center;
  }}
  .deck {{
    position: relative;
    width: min(100vw, calc(100vh * 16 / 9));
    height: min(100vh, calc(100vw * 9 / 16));
    background: var(--bg);
    box-shadow: 0 24px 80px rgba(0,0,0,0.45);
    overflow: hidden;
  }}
  .deck::before {{
    content: ""; position: absolute; inset: 0; pointer-events: none; z-index: 0;
    background-image: radial-gradient(rgba(29,27,24,0.03) 1px, transparent 0);
    background-size: 22px 22px;
  }}
  .slide {{
    position: absolute; inset: 0; padding: 2.3% 4.5% 4.2%;
    display: none; flex-direction: column; z-index: 1;
    border-top: 5px solid var(--terra);
  }}
  .slide.active {{ display: flex; animation: slideInRight .42s cubic-bezier(.22,1,.36,1) both; }}
  @keyframes slideInRight {{
    from {{ opacity: 0.2; transform: translateX(36px); }}
    to {{ opacity: 1; transform: translateX(0); }}
  }}
  [data-step] {{
    opacity: 0; transform: translateY(22px); pointer-events: none;
    transition: opacity .42s ease, transform .48s cubic-bezier(.22,1,.36,1);
  }}
  [data-step].shown {{ opacity: 1; transform: translateY(0); pointer-events: auto; }}
  .slide.cover {{ padding: 0; border-top: none; }}
  .cover-bar {{ position: absolute; left: 0; top: 0; bottom: 0; width: 1.8%; background: var(--terra); }}
  .cover-inner {{ padding: 6.5% 7% 4% 7%; display: flex; flex-direction: column; height: 100%; }}
  .eyebrow {{ border-top: 2px solid var(--ink); padding-top: 1.1%; font-family: var(--mono); font-size: clamp(10px, 1vw, 13px); font-weight: 700; color: var(--terra-dark); letter-spacing: .06em; }}
  .cover-title {{ font-family: var(--serif); font-size: clamp(28px, 4.3vw, 56px); line-height: 1.1; margin: 2.5% 0 1.4%; font-weight: 700; }}
  .cover-sub {{ font-size: clamp(13px, 1.55vw, 20px); color: var(--muted); max-width: 82%; line-height: 1.38; margin: 0; }}
  .kpi-strip {{
    margin-top: auto; display: grid; grid-template-columns: repeat(4, 1fr);
    background: var(--card); border: 1px solid var(--border); padding: 1.8% 2%;
  }}
  .kpi {{ padding: 0 6%; border-left: 1px solid var(--border); display: flex; flex-direction: column; gap: 3px; }}
  .kpi:first-child {{ border-left: none; padding-left: 2%; }}
  .kpi span {{ font-family: var(--mono); font-size: clamp(8px, .78vw, 11px); font-weight: 700; color: var(--terra-dark); }}
  .kpi strong {{ font-family: var(--serif); font-size: clamp(15px, 1.65vw, 23px); }}
  .kpi small {{ font-size: clamp(9px, .88vw, 12px); color: var(--muted); }}
  .team-row {{
    margin-top: 3%; border-top: 2px solid var(--ink); padding-top: 1.6%;
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 2%;
  }}
  .team-row > div {{ display: flex; flex-direction: column; gap: 2px; }}
  .team-row strong {{ font-family: var(--serif); font-size: clamp(13px, 1.35vw, 18px); }}
  .team-row code {{ font-family: var(--mono); font-size: clamp(10px, .95vw, 13px); color: var(--terra-dark); }}
  .team-row small {{ font-size: clamp(10px, .9vw, 12.5px); color: var(--muted); }}
  .cover-foot {{ margin-top: 2.2%; font-size: clamp(9px, .85vw, 11.5px); color: var(--muted); font-style: italic; }}

  .hdr-meta {{ display: flex; justify-content: space-between; align-items: center; }}
  .sec-tag {{ font-family: var(--mono); font-size: clamp(9px, .88vw, 12px); font-weight: 700; color: var(--muted); letter-spacing: .04em; }}
  .pill {{ font-family: var(--mono); font-size: clamp(9px, .86vw, 12px); background: var(--bg-deep); border: 1px solid var(--border); padding: 3px 12px; color: var(--ink); }}
  .slide h2 {{ font-family: var(--serif); font-size: clamp(20px, 2.5vw, 33px); margin: 0.6% 0 0.7%; padding-bottom: 0.65%; border-bottom: 2px solid var(--ink); font-weight: 700; }}
  .s-foot {{ position: absolute; left: 4.5%; right: 4.5%; bottom: 1.2%; border-top: 1px solid var(--border); padding-top: 0.45%; display: flex; justify-content: space-between; font-size: clamp(8px, .78vw, 10.5px); color: var(--muted); }}

  .callout {{ background: var(--card); border: 1px solid var(--border); border-left: 5px solid var(--terra); padding: 1.4% 1.8%; margin-top: 1.5%; }}
  .callout.teal {{ border-left-color: var(--teal); }}
  .callout.green {{ border-left-color: var(--green); }}
  .callout.amber {{ border-left-color: var(--amber); }}
  .callout.compact {{ padding: 1.1% 1.4%; margin-top: 0; }}
  .callout.slim {{ padding: 0.85% 1.4%; margin-top: 1.0%; font-size: clamp(10px, .95vw, 13px); }}
  .callout-label {{ font-family: var(--mono); font-size: clamp(8.5px, .8vw, 11px); font-weight: 700; color: var(--terra-dark); margin-bottom: 4px; letter-spacing: .04em; }}
  .callout.teal .callout-label {{ color: var(--teal); }}
  .callout.green .callout-label {{ color: var(--green); }}
  .callout.amber .callout-label {{ color: #8c5d12; }}
  .callout p {{ margin: 0; font-size: clamp(10px, 1.02vw, 14px); line-height: 1.38; }}
  .callout p.lead {{ font-size: clamp(12px, 1.25vw, 17px); line-height: 1.42; }}

  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 2%; margin-top: 2.1%; flex: 1; }}
  .grid-3.tight {{ margin-top: 1%; flex: initial; }}
  .grid-3.tight p {{ margin: 4px 0 0; font-size: clamp(10px, .96vw, 13px); color: var(--muted); line-height: 1.35; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 2.2%; }}
  .split-wide {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 2.2%; align-items: start; margin-top: 1.8%; }}
  .split-even {{ display: grid; grid-template-columns: 1.08fr 1fr; gap: 2.2%; align-items: start; margin-top: 1.6%; }}
  .split-repro {{ display: grid; grid-template-columns: 0.78fr 1.22fr; gap: 2.2%; margin-top: 1.8%; flex: 1; }}
  .stack {{ display: flex; flex-direction: column; gap: 1.4%; }}

  .card {{ background: var(--card); border: 1px solid var(--border); padding: 1.8% 2.1%; }}
  .card.compact {{ padding: 1.4% 1.8%; }}
  .card.top-teal {{ border-top: 4px solid var(--teal); }}
  .card.top-terra {{ border-top: 4px solid var(--terra); }}
  .card.top-green {{ border-top: 4px solid var(--green); }}
  .card.left-teal {{ border-left: 5px solid var(--teal); }}
  .card.left-terra {{ border-left: 5px solid var(--terra); }}
  .card.left-green {{ border-left: 5px solid var(--green); }}
  .card-tag {{ font-family: var(--mono); font-size: clamp(8.5px, .82vw, 11.5px); font-weight: 700; margin-bottom: 8px; }}
  .card-tag.teal {{ color: var(--teal); }}
  .card-tag.terra {{ color: var(--terra-dark); }}
  .card-tag.green {{ color: var(--green); }}
  .card ul {{ margin: 0; padding-left: 16px; display: flex; flex-direction: column; gap: 8px; font-size: clamp(10.5px, 1.06vw, 14.5px); line-height: 1.32; }}
  .card li::marker {{ color: var(--terra); }}
  .card p {{ margin: 0; font-size: clamp(10px, 1.02vw, 13.8px); line-height: 1.36; }}
  .scope-note {{ margin-top: 1.2%; border-top: 1px solid var(--border); padding-top: 0.9%; font-size: clamp(9.5px, .9vw, 12px); color: var(--ink); font-style: italic; }}
  .tiny-note {{ margin: 0.8% 0 0; font-size: clamp(9px, .88vw, 12px); color: var(--muted); font-style: italic; }}
  code {{ font-family: var(--mono); font-size: 0.92em; background: var(--bg-deep); padding: 0 4px; }}

  table {{ width: 100%; border-collapse: collapse; margin-top: 1.3%; font-size: clamp(9.5px, .98vw, 13.2px); background: var(--card); }}
  .tbl-compact table {{ margin-top: 0.9%; font-size: clamp(8.8px, .88vw, 12px); }}
  th {{ background: var(--ink); color: var(--card); font-weight: 600; padding: 0.7% 0.8%; border: 1px solid var(--ink); text-align: center; }}
  th:first-child, td:first-child {{ text-align: left; }}
  td {{ padding: 0.65% 0.8%; border: 1px solid var(--border); text-align: center; }}
  tbody tr:nth-child(even) td {{ background: var(--bg); }}
  tbody tr.hl td {{ background: var(--bg-deep); font-weight: 700; }}
  tbody tr.hl td:first-child {{ color: var(--terra-dark); }}

  img.chart {{ width: 100%; height: auto; display: block; }}
  img.chart.full {{ max-height: 60%; object-fit: contain; margin-top: 1.1%; }}
  img.chart.full-sm {{ max-height: 51%; object-fit: contain; margin-top: 0.9%; }}
  img.chart.mid {{ max-height: 40%; object-fit: contain; margin-top: 0.8%; }}

  ol.refs {{ margin: 0; padding-left: 20px; display: flex; flex-direction: column; gap: 9px; font-size: clamp(9px, .88vw, 12px); line-height: 1.34; }}
  .thanks {{ text-align: center; margin-top: 1.4%; font-family: var(--serif); font-size: clamp(13px, 1.4vw, 19px); color: var(--terra-dark); font-weight: 700; }}
  .mt-sm {{ margin-top: 1.2%; }}
  .mt-md {{ margin-top: 1.6%; }}
  .mt-lg {{ margin-top: 2.0%; }}

  /* Navigation chrome */
  .progress {{ position: absolute; bottom: 0; left: 0; height: 4px; background: var(--terra); z-index: 10; transition: width .25s ease; }}
  .hud {{
    position: fixed; bottom: 14px; right: 16px; display: flex; gap: 6px; z-index: 50; opacity: 0.25; transition: opacity .2s;
  }}
  .hud:hover {{ opacity: 1; }}
  .hud button {{
    background: var(--ink); color: var(--card); border: 1px solid #3c3730; padding: 6px 10px;
    font-family: var(--mono); font-size: 11px; cursor: pointer;
  }}
  .notes-panel {{
    position: fixed; left: 0; right: 0; bottom: 0; background: #1d1b18f2; color: #f5efe6;
    padding: 16px 28px 20px; z-index: 40; display: none; border-top: 3px solid var(--terra);
    max-height: 32vh; overflow-y: auto;
  }}
  .notes-panel.open {{ display: block; }}
  .notes-meta {{ font-family: var(--mono); font-size: 11px; color: #f2a992; margin-bottom: 6px; }}
  .notes-body {{ font-size: 14px; line-height: 1.5; max-width: 1100px; }}
  @media print {{
    html, body {{ overflow: visible; background: white; height: auto; }}
    .stage {{ display: block; width: auto; height: auto; }}
    .deck {{ width: 100%; height: auto; box-shadow: none; }}
    .slide {{ position: relative; display: flex !important; width: 13.333in; height: 7.5in; page-break-after: always; animation: none !important; }}
    [data-step] {{ opacity: 1 !important; transform: none !important; }}
    .hud, .notes-panel, .progress {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div class="stage">
  <div class="deck" id="deck">
    {''.join(slides_html)}
    <div class="progress" id="progress"></div>
  </div>
</div>
<div class="notes-panel" id="notes">
  <div class="notes-meta" id="notesMeta"></div>
  <div class="notes-body" id="notesBody"></div>
</div>
<div class="hud">
  <button id="prevBtn" title="Önceki (←)">◀</button>
  <button id="counter">01 / 12</button>
  <button id="nextBtn" title="Sonraki (→)">▶</button>
  <button id="notesBtn" title="Konuşma Notları (N)">Notlar (N)</button>
  <button id="fsBtn" title="Tam Ekran (F)">Tam Ekran (F)</button>
</div>
<script>
const slides = Array.from(document.querySelectorAll('.slide'));
let idx = 0;
let curStep = 0;
function maxStep(slide) {{
  return Math.max(0, ...Array.from(slide.querySelectorAll('[data-step]')).map(el => Number(el.dataset.step) || 0));
}}
function applySteps(slide, step) {{
  slide.querySelectorAll('[data-step]').forEach(el => {{
    el.classList.toggle('shown', (Number(el.dataset.step) || 0) <= step);
  }});
}}
function show(n, revealAll = false) {{
  idx = Math.max(0, Math.min(slides.length - 1, n));
  const cur = slides[idx];
  curStep = revealAll ? maxStep(cur) : 0;
  slides.forEach((s, i) => {{
    s.classList.toggle('active', i === idx);
    if (i !== idx) applySteps(s, 0);
  }});
  applySteps(cur, curStep);
  document.getElementById('counter').textContent = String(idx + 1).padStart(2, '0') + ' / ' + slides.length;
  document.getElementById('progress').style.width = ((idx + 1) / slides.length * 100) + '%';
  document.getElementById('notesMeta').textContent = `${{cur.dataset.speaker}} · Hedef süre: ~${{cur.dataset.time}} · Slayt ${{idx + 1}}/12`;
  document.getElementById('notesBody').textContent = cur.dataset.note || '';
}}
function nextAction() {{
  const cur = slides[idx];
  const ms = maxStep(cur);
  if (curStep < ms) {{ curStep += 1; applySteps(cur, curStep); }}
  else if (idx < slides.length - 1) show(idx + 1, false);
}}
function prevAction() {{
  const cur = slides[idx];
  if (curStep > 0) {{ curStep -= 1; applySteps(cur, curStep); }}
  else if (idx > 0) show(idx - 1, true);
}}
document.getElementById('prevBtn').onclick = prevAction;
document.getElementById('nextBtn').onclick = nextAction;
document.getElementById('notesBtn').onclick = () => document.getElementById('notes').classList.toggle('open');
document.getElementById('fsBtn').onclick = () => {{
  if (!document.fullscreenElement) document.documentElement.requestFullscreen();
  else document.exitFullscreen();
}};
document.addEventListener('keydown', (e) => {{
  if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); nextAction(); }}
  else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); prevAction(); }}
  else if (e.key === 'Home') show(0, false);
  else if (e.key === 'End') show(slides.length - 1, true);
  else if (e.key.toLowerCase() === 'n') document.getElementById('notes').classList.toggle('open');
  else if (e.key.toLowerCase() === 'f') document.getElementById('fsBtn').click();
}});
show(0, false);
</script>
</body>
</html>
"""
    HTML_PATH.write_text(page, encoding="utf-8")
    return HTML_PATH


def slide_hdr_html(num: int, section: str, title: str, speaker: str, duration: str) -> str:
    return (
        f'<div class="hdr-meta"><span class="sec-tag">{num:02d} / 12 · {html_lib.escape(section)}</span>'
        f'<span class="pill">{html_lib.escape(speaker)} · ~{duration}</span></div>'
        f'<h2>{html_lib.escape(title)}</h2>'
        f'<div class="s-foot"><span>ThyroidAI · FET312 Derin Öğrenme Final Projesi · ThyroidXL (MICCAI 2025)</span>'
        f'<span>İstanbul Topkapı Üniversitesi</span></div>'
    )


def build_script_md():
    titles = [
        "Kapak",
        "Problem Tanımı ve Araştırma Sorusu",
        "Veri Seti ve Sızıntısız Ortak Protokol",
        "Temel Modeller (Baseline)",
        "Model A: Özel Mimari ve Manuel Ayar Araması",
        "Model A Öğrenme Eğrileri (3 Tohum)",
        "Model B (ResNet-18) ve Ön Eğitim Örtüşmeme Kontrolü",
        "Model B Öğrenme Eğrileri (Seed 42: B1 → B2 → B3)",
        "Birleşik Karşılaştırma Tablosu (Resmî Test)",
        "Model A vs Model B3 · Anonim Hata Analizi",
        "Araştırma Sorusunun Yanıtı ve Sınırlılıklar",
        "Yeniden Üretilebilirlik, Teslim ve Kaynakça (IEEE)",
    ]
    lines = [
        "# ThyroidAI · 10 Dakikalık Sunum Konuşma Metni",
        "",
        "Toplam hedef süre: **~9 dakika 20 saniye** (yönerge üst sınırı: **10:00**). Konuşma paylaşımı gerçek iş bölümüne göre düzenlenmiştir:",
        "",
        "| Ekip Üyesi | Öğrenci No | Slaytlar | Hedef Süre | Anlatılan Bölüm |",
        "| --- | --- | --- | ---: | --- |",
        "| **Hamza Yazıcı** | 23040101120 | 1–2, 10–12 | ~3:10 | Kapak, Problem, Hata Analizi, Yanıt/Sınırlılıklar, Kaynakça |",
        "| **Hogır Tasman** | 24040101013 | 3–6 | ~3:10 | Veri/Protokol, Baseline, Model A Mimarisi ve Eğrileri |",
        "| **Yuşa Tekdemir** | 23040101033 | 7–9 | ~3:00 | Model B (B1/B2/B3), ImageNet Örtüşmeme, Resmî Test |",
        "",
        "*(Kayıt sırasında doğal konuşma temposuyla toplam 9–10 dk aralığına oturur; 10:00’ı aşmamak için Slayt 6 ve 8’i kısa tutun.)*",
        "",
        "---",
        "",
    ]
    elapsed = 0
    for i, ((spk, dur, body), ttl) in enumerate(zip(SPEAKER_SCRIPTS, titles), start=1):
        m, s = map(int, dur.split(":"))
        start_m, start_s = divmod(elapsed, 60)
        elapsed += m * 60 + s
        end_m, end_s = divmod(elapsed, 60)
        lines.extend([
            f"## Slayt {i:02d} — {ttl}",
            f"**Konuşmacı:** {spk} · **Süre:** ~{dur} (`{start_m:02d}:{start_s:02d} – {end_m:02d}:{end_s:02d}`)",
            "",
            f"> {body}",
            "",
        ])
    lines.extend([
        "---",
        "",
        "## Kayıt, Sıkıştırma ve Teslim Kontrol Listesi",
        "",
        "1. **Sunum ekranı:** [ThyroidAI_FET312_Sunum.html](ThyroidAI_FET312_Sunum.html) dosyasını tarayıcıda açıp `F` ile tam ekran yapın (veya [ThyroidAI_FET312_Sunum.pptx](ThyroidAI_FET312_Sunum.pptx) kullanın). `N` tuşu konuşma notlarını açıp kapatır.",
        "2. **Kayıt:** 1080p, 30 fps ekran kaydı (OBS Studio veya Zoom/Teams). İsteğe bağlı olarak konuşanın küçük kamera görüntüsü köşede olabilir. Her üye kendi bölümünü seslendirir.",
        "3. **Gizlilik:** Kayıtta ham ultrason görüntüsü, hasta kimliği veya `.cache`/`data/raw` klasörünü göstermeyin.",
        "4. **Dosya adı:** `YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_Presentation.mp4`",
        "5. **GitHub 100 MB altına sıkıştırma (`ffmpeg`):**",
        "",
        "```powershell",
        'ffmpeg -i kayit_ham.mp4 -c:v libx264 -preset medium -crf 28 -vf "scale=1280:-2" -c:a aac -b:a 96k YusaTekdemir_23040101033_HogirTasman_24040101013_HamzaYazici_23040101120_ThyroidAI_FET312_Presentation.mp4',
        "```",
        "",
        "6. **YouTube + ALMS:** Videoyu YouTube’a **herkese açık** veya **liste dışı** yükleyin; bağlantısını final PDF raporun kapak sayfasına yazın. `<100 MB` `.mp4` dosyasını GitHub’a ve her 3 üyenin ayrı ayrı yükleyeceği ALMS ZIP’ine ekleyin.",
        "",
    ])
    SCRIPT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return SCRIPT_PATH


def main():
    data = load_all_data()
    charts = build_charts(data)
    pptx_out = build_pptx(data, charts)
    html_out = build_html(data, charts)
    script_out = build_script_md()
    print("Charts:", [str(p) for p in charts.values()])
    print("PPTX:", pptx_out, f"({pptx_out.stat().st_size:,} bytes)")
    print("HTML:", html_out, f"({html_out.stat().st_size:,} bytes)")
    print("Script:", script_out, f"({script_out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
