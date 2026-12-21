import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np

from thyroidai.data import read_samples
from thyroidai.train_baseline import MANIFEST, REVISION, read_features


def export_predictions(data_root, training_run, output):
    if output.exists():
        raise FileExistsError(f"{output} zaten var.")
    if (data_root / ".thyroidxl_revision").read_text(encoding="ascii").strip() != REVISION:
        raise ValueError("ThyroidXL revizyonu kilitli deney ile eşleşmiyor.")

    results = json.loads((training_run / "metrics.json").read_text(encoding="utf-8"))
    if results["thyroidxl_revision"] != REVISION or results["manifest_sha256"] != MANIFEST:
        raise ValueError("Baseline eğitim kaydı ortak geliştirme ayrımıyla eşleşmiyor.")
    selected = [row for row in results["logistic_validation"]
                if row["seed"] == 42 and row["C"] == results["selected_C"]]
    if len(selected) != 1 or selected[0]["estimator"] != "logistic-42.joblib":
        raise ValueError("Doğrulamada seçilen seed 42 modeli bulunamadı.")
    pipeline = joblib.load(training_run / "logistic-42.joblib")
    estimator = pipeline.named_steps["logisticregression"]
    if estimator.C != results["selected_C"] or estimator.classes_.tolist() != [0, 1]:
        raise ValueError("Kaydedilmiş lojistik regresyon, seçilen ayar veya etiketlerle eşleşmiyor.")

    samples = read_samples(data_root, {"benign": 0, "malignant": 1}, split="test")
    if len(samples) != 2094 or len({sample.patient for sample in samples}) != 739:
        raise ValueError("Resmî test görüntü ve hasta sayıları eşleşmiyor.")
    features = read_features(data_root / "test/images", samples, results["image_size"], results["feature_size"])
    predictions = pipeline.predict(features)
    probabilities = pipeline.predict_proba(features)[:, 1]
    if not np.isfinite(probabilities).all():
        raise ValueError("Lojistik regresyon sonlu olmayan olasılık üretti.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("file", "prediction", "probability_malignant"))
        writer.writerows((sample.file, int(label), float(score))
                         for sample, label, score in zip(samples, predictions, probabilities, strict=True))
    print(f"{len(samples)} tahmin kaydedildi: {output}")


def main():
    parser = argparse.ArgumentParser(description="Kilitli baseline modelinden resmî test tahmin CSV’si")
    parser.add_argument("--final-test", action="store_true", required=True,
                        help="Yalnız ekip final ayarlarını kilitlediğinde kullan.")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/ThyroidXL"))
    parser.add_argument("--training-run", type=Path, default=Path("runs/baseline-validation"))
    parser.add_argument("--output", type=Path, default=Path("runs/final-inputs/logistic.csv"))
    args = parser.parse_args()
    export_predictions(args.data_root, args.training_run, args.output)


if __name__ == "__main__":
    main()
