"""Aggregate official test summary, patient-level metrics, error analysis, and SVG figures.

Privacy guarantee (DATA_GOVERNANCE.md): outputs contain strictly aggregate,
anonymous statistics — zero patient IDs, zero filenames, zero clinical images.
"""

import csv
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from thyroidai.data import read_samples
from thyroidai.evaluate import B_RUNS, MANIFEST, REVISION, SEEDS


A_RUNS = {42: "a2-42", 123: "final-123", 2026: "final-2026"}
METRIC_KEYS = (
    "macro_f1",
    "accuracy",
    "balanced_accuracy",
    "precision_malignant",
    "recall_malignant",
    "specificity",
    "roc_auc",
)
SCENARIO_ORDER = ("baseline_majority", "baseline_logistic", "a", "b1", "b2", "b3")
SCENARIO_LABELS = {
    "baseline_majority": "Çoğunluk sınıfı",
    "baseline_logistic": "Lojistik regresyon (C=0,1)",
    "a": "Model A (4 blok CNN)",
    "b1": "Model B1 (fc)",
    "b2": "Model B2 (layer4+fc)",
    "b3": "Model B3 (tüm ağ)",
}
SCENARIO_SHORT = {
    "baseline_majority": "Çoğunluk",
    "baseline_logistic": "Loj. Reg.",
    "a": "Model A",
    "b1": "B1",
    "b2": "B2",
    "b3": "B3",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def fmt_tr(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def agg(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": mean(values),
        "sample_std": stdev(values) if len(values) > 1 else None,
    }


def compute_binary_metrics(targets: list[int], preds: list[int], probs: list[float]) -> dict:
    cm = confusion_matrix(targets, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "macro_f1": float(f1_score(targets, preds, labels=[0, 1], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(targets, preds)),
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "precision_malignant": float(precision),
        "recall_malignant": float(recall),
        "specificity": float(specificity),
        "roc_auc": float(roc_auc_score(targets, probs)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def read_pred_map(path: Path) -> dict[str, tuple[int, float]]:
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            out[row["file"]] = (int(row["prediction"]), float(row["probability_malignant"]))
    return out


def load_model_run_stats(runs_root: Path, folder: str) -> dict:
    root = runs_root / folder
    meta = read_json(root / "run.json")
    hist = read_json(root / "history.json")
    comp = read_json(root / "completed.json")
    best_ep = int(comp["best_epoch"])
    epochs_ran = int(comp["epochs_ran"])
    best_row = hist[best_ep - 1]
    total_sec = sum(float(r["seconds"]) for r in hist)
    peak_alloc = max(float(r["peak_cuda_allocated_mib"]) for r in hist)
    peak_res = max(float(r["peak_cuda_reserved_mib"]) for r in hist)
    return {
        "run": folder,
        "trainable_parameters": int(meta["trainable_parameters"]),
        "total_parameters": int(meta["total_parameters"]),
        "best_epoch": best_ep,
        "epochs_ran": epochs_ran,
        "total_seconds": round(total_sec, 2),
        "peak_cuda_allocated_mib": round(peak_alloc, 1),
        "peak_cuda_reserved_mib": round(peak_res, 1),
        "val_macro_f1": float(best_row["validation"]["macro_f1"]),
        "history": hist,
        "gpu": meta.get("gpu"),
    }


def patient_level_metrics(samples, pred_map: dict[str, tuple[int, float]]) -> dict:
    by_patient = defaultdict(list)
    patient_label = {}
    for s in samples:
        if patient_label.setdefault(s.patient, s.label) != s.label:
            raise ValueError("Tutarsız hasta etiketi.")
        by_patient[s.patient].append(pred_map[s.file][1])
    patients = sorted(by_patient)
    targets = [patient_label[p] for p in patients]
    probs = [mean(by_patient[p]) for p in patients]
    preds = [1 if p >= 0.5 else 0 for p in probs]
    return compute_binary_metrics(targets, preds, probs)


def paired_error_stats(samples, map_a: dict[str, tuple[int, float]], map_b: dict[str, tuple[int, float]]) -> dict:
    counts = Counter()
    for s in samples:
        y = s.label
        pa, _ = map_a[s.file]
        pb, _ = map_b[s.file]
        a_err = pa != y
        b_err = pb != y
        if not a_err and not b_err:
            counts["both_correct"] += 1
        elif a_err and b_err:
            counts["both_wrong"] += 1
            if y == 0:
                counts["shared_fp"] += 1
            else:
                counts["shared_fn"] += 1
        elif a_err and not b_err:
            counts["only_a_wrong"] += 1
            if y == 0:
                counts["a_only_fp"] += 1
            else:
                counts["a_only_fn"] += 1
        else:
            counts["only_b3_wrong"] += 1
            if y == 0:
                counts["b3_only_fp"] += 1
            else:
                counts["b3_only_fn"] += 1
    n = len(samples)
    assert counts["both_correct"] + counts["both_wrong"] + counts["only_a_wrong"] + counts["only_b3_wrong"] == n
    assert counts["shared_fp"] + counts["shared_fn"] == counts["both_wrong"]
    assert counts["a_only_fp"] + counts["a_only_fn"] == counts["only_a_wrong"]
    assert counts["b3_only_fp"] + counts["b3_only_fn"] == counts["only_b3_wrong"]
    return {k: int(counts[k]) for k in (
        "both_correct",
        "both_wrong",
        "only_a_wrong",
        "only_b3_wrong",
        "shared_fp",
        "shared_fn",
        "a_only_fp",
        "a_only_fn",
        "b3_only_fp",
        "b3_only_fn",
    )}


def confidence_profile(samples, pred_map: dict[str, tuple[int, float]]) -> dict:
    buckets = {"tn": [], "fp": [], "fn": [], "tp": []}
    for s in samples:
        pred, prob = pred_map[s.file]
        if s.label == 0 and pred == 0:
            buckets["tn"].append(prob)
        elif s.label == 0 and pred == 1:
            buckets["fp"].append(prob)
        elif s.label == 1 and pred == 0:
            buckets["fn"].append(prob)
        else:
            buckets["tp"].append(prob)
    n_benign = len(buckets["tn"]) + len(buckets["fp"])
    n_malign = len(buckets["fn"]) + len(buckets["tp"])
    hc_fp = sum(1 for p in buckets["fp"] if p >= 0.80)
    hc_fn = sum(1 for p in buckets["fn"] if p <= 0.20)
    return {
        "counts": {k: len(v) for k, v in buckets.items()},
        "mean_prob": {k: (mean(v) if v else None) for k, v in buckets.items()},
        "high_conf_fp_ge_080": hc_fp,
        "high_conf_fp_pct_of_fp": (100.0 * hc_fp / len(buckets["fp"])) if buckets["fp"] else 0.0,
        "high_conf_fp_pct_of_benign": (100.0 * hc_fp / n_benign) if n_benign else 0.0,
        "high_conf_fn_le_020": hc_fn,
        "high_conf_fn_pct_of_fn": (100.0 * hc_fn / len(buckets["fn"])) if buckets["fn"] else 0.0,
        "high_conf_fn_pct_of_malign": (100.0 * hc_fn / n_malign) if n_malign else 0.0,
    }


def multi_image_inconsistency(samples, pred_map: dict[str, tuple[int, float]]) -> dict:
    by_patient = defaultdict(set)
    counts = Counter()
    for s in samples:
        by_patient[s.patient].add(pred_map[s.file][0])
        counts[s.patient] += 1
    multi_patients = [p for p, c in counts.items() if c >= 2]
    inconsistent = sum(1 for p in multi_patients if len(by_patient[p]) > 1)
    return {
        "total_patients": len(counts),
        "multi_image_patients": len(multi_patients),
        "inconsistent_patients": inconsistent,
        "inconsistent_pct": (100.0 * inconsistent / len(multi_patients)) if multi_patients else 0.0,
    }


def svg_wrap(title: str, width: int, height: int, body: list[str]) -> str:
    esc = html.escape(title)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">'
        f'<title id="title">{esc}</title>'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#f2f6fa"/>'
        f'<g font-family="DejaVu Sans, Arial, sans-serif" fill="#152940" font-size="14">'
        + "".join(body)
        + "</g></svg>\n"
    )


def render_model_b_curves_svg(seed: int, runs_stats: dict[str, dict], out_path: Path) -> None:
    title = f"ThyroidAI  |  Seed {seed} eğitim eğrileri"
    body = [
        f'<text x="75" y="63" font-size="30" font-weight="700">{html.escape(title)}</text>',
        '<text x="75" y="98" fill="#50667a" font-size="16">ResNet-18 · B1, B2 ve B3 (doğrulamada seçilen epoch kesikli çizgiyle)</text>',
        '<line x1="960" y1="106" x2="982" y2="106" stroke="#17638e" stroke-width="4"/>',
        '<text x="989" y="111">Eğitim</text>',
        '<line x1="1080" y1="106" x2="1102" y2="106" stroke="#a34421" stroke-width="4"/>',
        '<text x="1109" y="111">Doğrulama</text>',
    ]
    xs_panels = (77, 484, 891)
    pw, ph = 337, 169
    for col, scenario in enumerate(("b1", "b2", "b3")):
        st = runs_stats[scenario]
        hist = st["history"]
        best_ep = st["best_epoch"]
        px = xs_panels[col]
        all_losses = [r[s]["loss"] for r in hist for s in ("train", "validation")]
        l_min = math.floor(min(0.25, min(all_losses)) * 20) / 20
        l_max = math.ceil(max(0.75, max(all_losses)) * 20) / 20
        if l_max - l_min < 0.1:
            l_max = l_min + 0.1
        all_f1 = [r[s]["macro_f1"] for r in hist for s in ("train", "validation")]
        f_min = math.floor(min(0.50, min(all_f1)) * 20) / 20
        f_max = math.ceil(max(0.90, max(all_f1)) * 20) / 20

        for row_idx, (metric, label, ymin, ymax, y_top) in enumerate((
            ("loss", "Kayıp", l_min, l_max, 167),
            ("macro_f1", "Macro-F1", f_min, f_max, 400),
        )):
            body.append(f'<rect x="{px}" y="{y_top}" width="{pw}" height="{ph}" fill="white"/>')
            body.append(f'<text x="{px}" y="{y_top - 15}" font-size="17" font-weight="700">{scenario.upper()}  |  {label}</text>')
            steps = 4
            for i in range(steps + 1):
                val = ymin + (ymax - ymin) * i / steps
                yy = y_top + ph - (ph * i / steps)
                body.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="#dce6ef"/>')
                body.append(f'<text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="12">{fmt_tr(val, 2)}</text>')

            def ex(ep: int) -> float:
                return px + 12 + (pw - 24) * (ep - 1) / 11

            def ey(v: float) -> float:
                return y_top + ph - ph * (v - ymin) / (ymax - ymin)

            for ep in range(1, 13):
                body.append(f'<text x="{ex(ep):.1f}" y="{y_top + ph + 20}" text-anchor="middle" font-size="11">{ep}</text>')
            bx = ex(best_ep)
            body.append(f'<line x1="{bx:.1f}" y1="{y_top}" x2="{bx:.1f}" y2="{y_top + ph}" stroke="#8494a3" stroke-dasharray="5 4"/>')

            for split, color in (("train", "#17638e"), ("validation", "#a34421")):
                pts = [(ex(r["epoch"]), ey(r[split][metric])) for r in hist]
                poly = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
                body.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.7"/>')
                for x, y in pts:
                    body.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.2" fill="{color}"/>')
            if metric == "macro_f1":
                bval = hist[best_ep - 1]["validation"]["macro_f1"]
                by = ey(bval) - 11
                if by < y_top + 14:
                    by = ey(bval) + 18
                anchor = "middle"
                tx = bx
                if best_ep <= 2:
                    anchor = "start"
                    tx = bx + 4
                elif best_ep >= 11:
                    anchor = "end"
                    tx = bx - 4
                body.append(
                    f'<text x="{tx:.1f}" y="{by:.1f}" text-anchor="{anchor}" fill="#a34421" '
                    f'font-size="12" font-weight="700" paint-order="stroke" stroke="white" stroke-width="4">'
                    f'{fmt_tr(bval, 4)}</text>'
                )

    body.append(
        '<text x="75" y="642" fill="#50667a" font-size="13">'
        'Yatay eksen epoch sayısını (B1 max 3, B2/B3 B1 sonrası max 12), kesikli çizgi seçilen doğrulama epoch’unu gösterir.'
        '</text>'
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_wrap(title, 1280, 680, body), encoding="utf-8")


def render_final_comparison_svg(table_rows: list[dict], out_path: Path) -> None:
    title = "ThyroidAI  |  Resmî test karşılaştırması (2.094 görüntü)"
    body = [
        f'<text x="70" y="58" font-size="29" font-weight="700">{html.escape(title)}</text>',
        '<text x="70" y="90" fill="#50667a" font-size="15">3 tohum (42, 123, 2026) ortalaması ± örnek standart sapması; baseline tek deterministik ölçüm</text>',
    ]
    panels = (
        ("macro_f1", "Test Macro-F1", False, 70, "#17638e"),
        ("accuracy", "Test Doğruluk (%)", True, 480, "#386a40"),
        ("recall_malignant", "Test Malign Duyarlılığı (%)", True, 890, "#a34421"),
    )
    pw, ph, py = 330, 350, 165
    for metric, label, is_pct, px, color in panels:
        body.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="white"/>')
        body.append(f'<text x="{px}" y="{py - 16}" font-size="16" font-weight="700">{html.escape(label)}</text>')
        for i in range(6):
            frac = i / 5
            yy = py + ph - ph * frac
            body.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="#dce6ef"/>')
            tick_txt = f"%{int(frac * 100)}" if is_pct else fmt_tr(frac, 1)
            body.append(f'<text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="12">{tick_txt}</text>')
        best_val = max(r["test_metrics"][metric]["mean"] for r in table_rows)
        slot = pw / len(table_rows)
        bw = slot * 0.62
        for idx, row in enumerate(table_rows):
            m = row["test_metrics"][metric]["mean"]
            s = row["test_metrics"][metric]["sample_std"] or 0.0
            cx = px + slot * (idx + 0.5)
            bx = cx - bw / 2
            bh = ph * m
            by = py + ph - bh
            bar_color = color if abs(m - best_val) > 1e-12 else "#152940"
            body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{bar_color}" opacity="0.92"/>')
            if s > 0:
                y_hi = py + ph - ph * min(1.0, m + s)
                y_lo = py + ph - ph * max(0.0, m - s)
                body.append(f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" stroke="#152940" stroke-width="1.8"/>')
                body.append(f'<line x1="{cx - 5:.1f}" y1="{y_hi:.1f}" x2="{cx + 5:.1f}" y2="{y_hi:.1f}" stroke="#152940" stroke-width="1.8"/>')
                body.append(f'<line x1="{cx - 5:.1f}" y1="{y_lo:.1f}" x2="{cx + 5:.1f}" y2="{y_lo:.1f}" stroke="#152940" stroke-width="1.8"/>')
                label_y = y_hi - 8
            else:
                label_y = by - 8
            if label_y < py + 12:
                label_y = by + 16
            val_txt = fmt_tr(m * 100, 1) if is_pct else fmt_tr(m, 3)
            body.append(
                f'<text x="{cx:.1f}" y="{label_y:.1f}" text-anchor="middle" font-size="11" font-weight="700" '
                f'fill="#152940" paint-order="stroke" stroke="white" stroke-width="3">{val_txt}</text>'
            )
            short = SCENARIO_SHORT[row["scenario"]]
            body.append(f'<text x="{cx:.1f}" y="{py + ph + 20}" text-anchor="middle" font-size="11">{html.escape(short)}</text>')
    body.append(
        '<text x="70" y="610" fill="#50667a" font-size="13">'
        'Koyu lacivert çubuk ilgili ölçütteki en iyi ortalama sonucu gösterir. Çoğunluk ve lojistik regresyon tek/deterministik değerdir (SS = 0).'
        '</text>'
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_wrap(title, 1280, 660, body), encoding="utf-8")


def render_confusion_matrices_svg(cm_a_mean: list[list[float]], cm_b3_mean: list[list[float]], out_path: Path) -> None:
    title = "ThyroidAI  |  Resmî test karışıklık matrisleri (3 seed ortalaması)"
    body = [
        f'<text x="70" y="58" font-size="28" font-weight="700">{html.escape(title)}</text>',
        '<text x="70" y="90" fill="#50667a" font-size="15">En iyi sıfırdan model (Model A) ile doğrulamada seçilen aktarım modeli (B3) · 2.094 test görüntüsü</text>',
    ]
    panels = (
        ("Model A  (4 blok özel CNN)", cm_a_mean, 120),
        ("Model B3  (ResNet-18, tam ince ayar)", cm_b3_mean, 680),
    )
    cell_w, cell_h, top_y = 220, 165, 185
    for label, mat, x0 in panels:
        body.append(f'<text x="{x0 + cell_w}" y="{top_y - 48}" text-anchor="middle" font-size="18" font-weight="700">{html.escape(label)}</text>')
        body.append(f'<text x="{x0 + cell_w / 2}" y="{top_y - 14}" text-anchor="middle" font-size="13" fill="#50667a">Tahmin: Benign (0)</text>')
        body.append(f'<text x="{x0 + cell_w * 1.5}" y="{top_y - 14}" text-anchor="middle" font-size="13" fill="#50667a">Tahmin: Malign (1)</text>')
        body.append(
            f'<text x="{x0 - 18}" y="{top_y + cell_h / 2}" text-anchor="end" font-size="13" fill="#50667a">Gerçek</text>'
            f'<text x="{x0 - 18}" y="{top_y + cell_h / 2 + 17}" text-anchor="end" font-size="13" fill="#50667a">Benign</text>'
        )
        body.append(
            f'<text x="{x0 - 18}" y="{top_y + cell_h * 1.5}" text-anchor="end" font-size="13" fill="#50667a">Gerçek</text>'
            f'<text x="{x0 - 18}" y="{top_y + cell_h * 1.5 + 17}" text-anchor="end" font-size="13" fill="#50667a">Malign</text>'
        )
        for r in range(2):
            row_sum = mat[r][0] + mat[r][1]
            for c in range(2):
                val = mat[r][c]
                pct = 100.0 * val / row_sum if row_sum else 0.0
                cx = x0 + c * cell_w
                cy = top_y + r * cell_h
                is_diag = r == c
                alpha = 0.22 + 0.68 * (pct / 100.0)
                fill = f"rgba(23,99,142,{alpha:.2f})" if is_diag else f"rgba(163,68,33,{alpha:.2f})"
                text_color = "white" if pct >= 58 else "#152940"
                tag = ("TN", "FP", "FN", "TP")[r * 2 + c]
                body.append(f'<rect x="{cx}" y="{cy}" width="{cell_w}" height="{cell_h}" fill="{fill}" stroke="#f2f6fa" stroke-width="4"/>')
                body.append(f'<text x="{cx + cell_w / 2}" y="{cy + 62}" text-anchor="middle" font-size="30" font-weight="700" fill="{text_color}">{fmt_tr(val, 1)}</text>')
                body.append(f'<text x="{cx + cell_w / 2}" y="{cy + 95}" text-anchor="middle" font-size="15" font-weight="700" fill="{text_color}">%{fmt_tr(pct, 1)}</text>')
                body.append(f'<text x="{cx + cell_w / 2}" y="{cy + 124}" text-anchor="middle" font-size="13" fill="{text_color}" opacity="0.9">{tag} (satır oranı)</text>')
    body.append(
        '<text x="70" y="585" fill="#50667a" font-size="13">'
        'Hücreler 3 seed’in ortalama görüntü sayısını ve gerçek sınıf içindeki yüzde oranını gösterir. '
        'Resmî test: 1.120 benign, 974 malign (toplam 2.094 görüntü).'
        '</text>'
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_wrap(title, 1240, 630, body), encoding="utf-8")


def render_error_overlap_svg(paired_summary: dict, hc_summary: dict, total_images: int, out_path: Path) -> None:
    title = "ThyroidAI  |  Model A ve B3 hata örtüşmesi ve yüksek güvenli hatalar"
    body = [
        f'<text x="70" y="58" font-size="27" font-weight="700">{html.escape(title)}</text>',
        '<text x="70" y="90" fill="#50667a" font-size="15">2.094 resmî test görüntüsü üzerinde 3 seed ortalaması (anonim toplu analiz)</text>',
    ]
    # Left panel: paired outcome distribution
    items = [
        ("İkisi de doğru", paired_summary["both_correct"]["mean"], "#386a40"),
        ("Yalnız Model A yanlış", paired_summary["only_a_wrong"]["mean"], "#d9822b"),
        ("İkisi de yanlış", paired_summary["both_wrong"]["mean"], "#a34421"),
        ("Yalnız B3 yanlış", paired_summary["only_b3_wrong"]["mean"], "#17638e"),
    ]
    bar_h = 44
    gap = 24
    lx, ly, lw, lh = 70, 165, 550, 320
    body.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="white"/>')
    body.append(f'<text x="{lx}" y="{ly - 16}" font-size="16" font-weight="700">Eşleştirilmiş tahmin örtüşmesi (ort. görüntü)</text>')
    max_w = 215
    for idx, (lbl, val, col) in enumerate(items):
        by = ly + 36 + idx * (bar_h + gap)
        bw = max_w * (val / total_images)
        pct = 100.0 * val / total_images
        body.append(f'<text x="{lx + 176}" y="{by + 27}" text-anchor="end" font-size="13" font-weight="600">{html.escape(lbl)}</text>')
        body.append(f'<rect x="{lx + 188}" y="{by}" width="{max_w}" height="{bar_h}" fill="#eef3f7"/>')
        body.append(f'<rect x="{lx + 188}" y="{by}" width="{bw:.1f}" height="{bar_h}" fill="{col}"/>')
        body.append(f'<text x="{lx + 188 + max_w + 10}" y="{by + 27}" font-size="12" font-weight="700">{fmt_tr(val, 1)} (%{fmt_tr(pct, 1)})</text>')

    # Right panel: shared vs unique errors breakdown (FP / FN)
    rx, ry, rw, rh = 665, 165, 545, 320
    body.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="white"/>')
    body.append(f'<text x="{rx}" y="{ry - 16}" font-size="16" font-weight="700">Yüksek güvenli hatalar ve ortak hata kırılımı</text>')
    max_err = max(
        paired_summary["shared_fp"]["mean"],
        paired_summary["shared_fn"]["mean"],
        hc_summary["a"]["fp_ge_080"]["mean"],
        hc_summary["a"]["fn_le_020"]["mean"],
        hc_summary["b3"]["fp_ge_080"]["mean"],
        hc_summary["b3"]["fn_le_020"]["mean"],
        1.0,
    )
    rows_r = [
        ("Ortak FP (ikisi de yanlış)", paired_summary["shared_fp"]["mean"], "#a34421"),
        ("Ortak FN (ikisi de yanlış)", paired_summary["shared_fn"]["mean"], "#7a2c15"),
        ("Model A yüksek güv. FP (p≥0,8)", hc_summary["a"]["fp_ge_080"]["mean"], "#d9822b"),
        ("Model A yüksek güv. FN (p≤0,2)", hc_summary["a"]["fn_le_020"]["mean"], "#b0651a"),
        ("Model B3 yüksek güv. FP (p≥0,8)", hc_summary["b3"]["fp_ge_080"]["mean"], "#17638e"),
        ("Model B3 yüksek güv. FN (p≤0,2)", hc_summary["b3"]["fn_le_020"]["mean"], "#0f4563"),
    ]
    bar_hr = 28
    gapr = 18
    max_wr = 215
    for idx, (lbl, val, col) in enumerate(rows_r):
        by = ry + 32 + idx * (bar_hr + gapr)
        bw = max_wr * (val / max_err)
        body.append(f'<text x="{rx + 238}" y="{by + 19}" text-anchor="end" font-size="12" font-weight="600">{html.escape(lbl)}</text>')
        body.append(f'<rect x="{rx + 250}" y="{by}" width="{max_wr}" height="{bar_hr}" fill="#eef3f7"/>')
        body.append(f'<rect x="{rx + 250}" y="{by}" width="{bw:.1f}" height="{bar_hr}" fill="{col}"/>')
        body.append(f'<text x="{rx + 250 + max_wr + 10}" y="{by + 19}" font-size="12" font-weight="700">{fmt_tr(val, 1)}</text>')

    body.append(
        '<text x="70" y="535" fill="#50667a" font-size="13">'
        'Veri kullanım izni kapsamında hasta görüntüsü yerine anonim toplu hata örtüşmesi ve olasılık güven dağılımı raporlanmıştır.'
        '</text>'
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_wrap(title, 1280, 580, body), encoding="utf-8")


def main() -> None:
    config = yaml.safe_load(Path("configs/experiment.yaml").read_text(encoding="utf-8"))
    data_root = Path("data/raw/ThyroidXL")
    runs_root = Path("runs")
    official_dir = runs_root / "official-test"
    final_inputs = runs_root / "final-inputs"

    official = read_json(official_dir / "metrics.json")
    baseline_val = read_json(runs_root / "baseline-validation" / "metrics.json")
    assert official["thyroidxl_revision"] == REVISION
    assert official["development_manifest_sha256"] == MANIFEST
    assert official["test_images"] == 2094
    assert official["test_patients"] == 739

    test_samples = read_samples(data_root, config["dataset"]["label_map"], split="test")
    assert len(test_samples) == 2094

    # Load model run stats (epochs, params, durations, validation Macro-F1)
    a_stats = {seed: load_model_run_stats(runs_root, folder) for seed, folder in A_RUNS.items()}
    b_stats = {
        seed: {sc: load_model_run_stats(runs_root, folder) for sc, (folder, _, _) in sc_map.items()}
        for seed, sc_map in B_RUNS.items()
    }

    # Build unified comparison rows
    table_rows = []
    for scenario in SCENARIO_ORDER:
        test_runs = [r for r in official["runs"] if r["scenario"] == scenario]
        test_metrics_agg = {
            k: agg([r["metrics"][k] for r in test_runs])
            for k in METRIC_KEYS
        }
        if scenario == "baseline_majority":
            entry = {
                "scenario": scenario,
                "label": SCENARIO_LABELS[scenario],
                "trainable_parameters": 0,
                "total_parameters": 0,
                "frozen_layers": "Uygulanmaz",
                "hardware": "CPU (kural tabanlı)",
                "val_macro_f1": agg([float(baseline_val["majority"]["validation"]["macro_f1"])]),
                "epochs_summary": "Eğitim etiketi sayımı",
                "seconds_summary": agg([float(baseline_val["majority"]["fit_seconds"])]),
                "test_metrics": test_metrics_agg,
            }
        elif scenario == "baseline_logistic":
            lruns = baseline_val["logistic_validation"]
            entry = {
                "scenario": scenario,
                "label": SCENARIO_LABELS[scenario],
                "trainable_parameters": int(lruns[0]["parameters"]),
                "total_parameters": int(lruns[0]["parameters"]),
                "frozen_layers": "Uygulanmaz",
                "hardware": "Windows CPU (scikit-learn)",
                "val_macro_f1": agg([float(r["validation"]["macro_f1"]) for r in lruns]),
                "epochs_summary": f"{lruns[0]['iterations']} L-BFGS iter.",
                "seconds_summary": agg([float(r["fit_seconds"]) for r in lruns]),
                "feature_extraction_seconds": round(float(baseline_val["feature_seconds"]), 2),
                "test_metrics": test_metrics_agg,
            }
        elif scenario == "a":
            stats_list = [a_stats[s] for s in SEEDS]
            # Compute active time excluding seed 123 epoch 6 sleep-mode wall-clock spike
            active_secs = []
            for s in SEEDS:
                hist = a_stats[s]["history"]
                if s == 123:
                    other = [float(r["seconds"]) for r in hist if r["epoch"] != 6]
                    active_secs.append(sum(other) + mean(other))
                else:
                    active_secs.append(sum(float(r["seconds"]) for r in hist))
            entry = {
                "scenario": scenario,
                "label": SCENARIO_LABELS[scenario],
                "trainable_parameters": stats_list[0]["trainable_parameters"],
                "total_parameters": stats_list[0]["total_parameters"],
                "frozen_layers": "Yok",
                "hardware": stats_list[0]["gpu"],
                "val_macro_f1": agg([x["val_macro_f1"] for x in stats_list]),
                "epochs_per_seed": {str(s): f"{a_stats[s]['best_epoch']}/{a_stats[s]['epochs_ran']}" for s in SEEDS},
                "epochs_summary": ", ".join(f"{a_stats[s]['best_epoch']}/{a_stats[s]['epochs_ran']}" for s in SEEDS),
                "seconds_raw_per_seed": {str(s): a_stats[s]["total_seconds"] for s in SEEDS},
                "seconds_summary": agg([x["total_seconds"] for x in stats_list]),
                "seconds_active_est_summary": agg(active_secs),
                "note": "Seed 123 epoch 6 uyku modu nedeniyle ham süre 13.711,97 sn; aktif tahmini süre ayrıca verildi.",
                "test_metrics": test_metrics_agg,
            }
        else:
            stats_list = [b_stats[s][scenario] for s in SEEDS]
            if scenario == "b1":
                frozen = "ResNet-18 omurgası (fc hariç)"
                e2e_secs = [b_stats[s]["b1"]["total_seconds"] for s in SEEDS]
                ep_str = ", ".join(f"{b_stats[s]['b1']['best_epoch']}/{b_stats[s]['b1']['epochs_ran']}" for s in SEEDS)
            elif scenario == "b2":
                frozen = "layer4 ve fc dışındaki tüm bloklar"
                e2e_secs = [b_stats[s]["b1"]["total_seconds"] + b_stats[s]["b2"]["total_seconds"] for s in SEEDS]
                ep_str = ", ".join(f"3+{b_stats[s]['b2']['best_epoch']}/{b_stats[s]['b2']['epochs_ran']}" for s in SEEDS)
            else:
                frozen = "Yok"
                e2e_secs = [b_stats[s]["b1"]["total_seconds"] + b_stats[s]["b3"]["total_seconds"] for s in SEEDS]
                ep_str = ", ".join(f"3+{b_stats[s]['b3']['best_epoch']}/{b_stats[s]['b3']['epochs_ran']}" for s in SEEDS)
            entry = {
                "scenario": scenario,
                "label": SCENARIO_LABELS[scenario],
                "trainable_parameters": stats_list[0]["trainable_parameters"],
                "total_parameters": stats_list[0]["total_parameters"],
                "frozen_layers": frozen,
                "hardware": stats_list[0]["gpu"],
                "val_macro_f1": agg([x["val_macro_f1"] for x in stats_list]),
                "epochs_per_seed": {str(s): f"{b_stats[s][scenario]['best_epoch']}/{b_stats[s][scenario]['epochs_ran']}" for s in SEEDS},
                "epochs_summary": ep_str,
                "seconds_summary": agg([round(x, 2) for x in e2e_secs]),
                "seconds_e2e_includes_b1": scenario != "b1",
                "test_metrics": test_metrics_agg,
            }
        table_rows.append(entry)

    # Load per-image local prediction maps (kept strictly in memory!)
    pred_maps = {
        "baseline_majority": {s.file: (0, 0.0) for s in test_samples},
        "baseline_logistic": read_pred_map(final_inputs / "logistic.csv"),
    }
    for s in SEEDS:
        pred_maps[f"a-{s}"] = read_pred_map(final_inputs / f"a-{s}.csv")
        for sc in ("b1", "b2", "b3"):
            folder = B_RUNS[s][sc][0]
            pred_maps[f"{sc}-{s}"] = read_pred_map(official_dir / f"{folder}-local.csv")

    # Patient-level aggregation (mean_probability >= 0.5, 739 official test patients)
    patient_summary = {}
    for scenario in SCENARIO_ORDER:
        if scenario in ("baseline_majority", "baseline_logistic"):
            runs_pm = [patient_level_metrics(test_samples, pred_maps[scenario])]
        else:
            runs_pm = [patient_level_metrics(test_samples, pred_maps[f"{scenario}-{s}"]) for s in SEEDS]
        patient_summary[scenario] = {
            "n_runs": len(runs_pm),
            "metrics": {k: agg([r[k] for r in runs_pm]) for k in METRIC_KEYS},
            "mean_confusion_matrix": [
                [mean(r["confusion_matrix"][i][j] for r in runs_pm) for j in range(2)]
                for i in range(2)
            ],
        }

    # Comparative error analysis: Model A vs Model B3 across seeds
    cm_a_per_seed = {}
    cm_b3_per_seed = {}
    paired_per_seed = {}
    hc_a_per_seed = {}
    hc_b3_per_seed = {}
    inc_a_per_seed = {}
    inc_b3_per_seed = {}
    for s in SEEDS:
        ma = pred_maps[f"a-{s}"]
        mb = pred_maps[f"b3-{s}"]
        cm_a_per_seed[str(s)] = next(r["metrics"]["confusion_matrix"] for r in official["runs"] if r["scenario"] == "a" and r["seed"] == s)
        cm_b3_per_seed[str(s)] = next(r["metrics"]["confusion_matrix"] for r in official["runs"] if r["scenario"] == "b3" and r["seed"] == s)
        paired_per_seed[str(s)] = paired_error_stats(test_samples, ma, mb)
        hc_a_per_seed[str(s)] = confidence_profile(test_samples, ma)
        hc_b3_per_seed[str(s)] = confidence_profile(test_samples, mb)
        inc_a_per_seed[str(s)] = multi_image_inconsistency(test_samples, ma)
        inc_b3_per_seed[str(s)] = multi_image_inconsistency(test_samples, mb)

    cm_a_mean = [[mean(cm_a_per_seed[str(s)][i][j] for s in SEEDS) for j in range(2)] for i in range(2)]
    cm_b3_mean = [[mean(cm_b3_per_seed[str(s)][i][j] for s in SEEDS) for j in range(2)] for i in range(2)]
    paired_keys = tuple(paired_per_seed["42"].keys())
    paired_summary = {k: agg([float(paired_per_seed[str(s)][k]) for s in SEEDS]) for k in paired_keys}

    def summarize_hc(per_seed: dict[str, dict]) -> dict:
        return {
            "fp_ge_080": agg([float(per_seed[str(s)]["high_conf_fp_ge_080"]) for s in SEEDS]),
            "fp_ge_080_pct_of_fp": agg([float(per_seed[str(s)]["high_conf_fp_pct_of_fp"]) for s in SEEDS]),
            "fp_ge_080_pct_of_benign": agg([float(per_seed[str(s)]["high_conf_fp_pct_of_benign"]) for s in SEEDS]),
            "fn_le_020": agg([float(per_seed[str(s)]["high_conf_fn_le_020"]) for s in SEEDS]),
            "fn_le_020_pct_of_fn": agg([float(per_seed[str(s)]["high_conf_fn_pct_of_fn"]) for s in SEEDS]),
            "fn_le_020_pct_of_malign": agg([float(per_seed[str(s)]["high_conf_fn_pct_of_malign"]) for s in SEEDS]),
            "mean_prob": {
                k: agg([float(per_seed[str(s)]["mean_prob"][k]) for s in SEEDS])
                for k in ("tn", "fp", "fn", "tp")
            },
        }

    hc_summary = {"a": summarize_hc(hc_a_per_seed), "b3": summarize_hc(hc_b3_per_seed)}
    inc_summary = {
        "total_patients": inc_a_per_seed["42"]["total_patients"],
        "multi_image_patients": inc_a_per_seed["42"]["multi_image_patients"],
        "a": {
            "inconsistent_patients": agg([float(inc_a_per_seed[str(s)]["inconsistent_patients"]) for s in SEEDS]),
            "inconsistent_pct": agg([float(inc_a_per_seed[str(s)]["inconsistent_pct"]) for s in SEEDS]),
        },
        "b3": {
            "inconsistent_patients": agg([float(inc_b3_per_seed[str(s)]["inconsistent_patients"]) for s in SEEDS]),
            "inconsistent_pct": agg([float(inc_b3_per_seed[str(s)]["inconsistent_pct"]) for s in SEEDS]),
        },
    }

    # Test patient count distribution (anonymous aggregate)
    patient_img_counts = Counter(s.patient for s in test_samples)
    test_dist = {
        "images": len(test_samples),
        "patients": len(patient_img_counts),
        "benign_images": sum(1 for s in test_samples if s.label == 0),
        "malign_images": sum(1 for s in test_samples if s.label == 1),
        "benign_patients": len({s.patient for s in test_samples if s.label == 0}),
        "malign_patients": len({s.patient for s in test_samples if s.label == 1}),
        "multi_image_patients": sum(1 for c in patient_img_counts.values() if c >= 2),
        "images_per_patient_min": min(patient_img_counts.values()),
        "images_per_patient_max": max(patient_img_counts.values()),
        "images_per_patient_mean": round(mean(patient_img_counts.values()), 2),
    }

    output = {
        "thyroidxl_revision": REVISION,
        "development_manifest_sha256": MANIFEST,
        "test_annotations_sha256": official["test_annotations_sha256"],
        "test_distribution": test_dist,
        "comparison_table": table_rows,
        "patient_level_aggregation": patient_summary,
        "error_analysis_a_vs_b3": {
            "confusion_matrices": {
                "a_per_seed": cm_a_per_seed,
                "b3_per_seed": cm_b3_per_seed,
                "a_mean": cm_a_mean,
                "b3_mean": cm_b3_mean,
            },
            "paired_per_seed": paired_per_seed,
            "paired_summary": paired_summary,
            "confidence_profile_per_seed": {"a": hc_a_per_seed, "b3": hc_b3_per_seed},
            "confidence_profile_summary": hc_summary,
            "multi_image_inconsistency_per_seed": {"a": inc_a_per_seed, "b3": inc_b3_per_seed},
            "multi_image_inconsistency_summary": inc_summary,
        },
    }
    save_json(official_dir / "error_analysis.json", output)

    # Generate SVGs
    render_model_b_curves_svg(42, b_stats[42], Path("docs/figures/ThyroidAI_Seed42_Egitim_Egrileri.svg"))
    render_model_b_curves_svg(123, b_stats[123], Path("docs/figures/ThyroidAI_Seed123_Egitim_Egrileri.svg"))
    render_model_b_curves_svg(2026, b_stats[2026], Path("docs/figures/ThyroidAI_Seed2026_Egitim_Egrileri.svg"))
    render_final_comparison_svg(table_rows, Path("docs/figures/ThyroidAI_Final_Test_Karsilastirmasi.svg"))
    render_confusion_matrices_svg(cm_a_mean, cm_b3_mean, Path("docs/figures/ThyroidAI_Final_Karisiklik_Matrisleri.svg"))
    render_error_overlap_svg(paired_summary, hc_summary, len(test_samples), Path("docs/figures/ThyroidAI_Final_Hata_Ortusmesi.svg"))

    print("Saved:", official_dir / "error_analysis.json")
    print("Generated 6 SVG figures.")


if __name__ == "__main__":
    main()
