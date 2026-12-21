import argparse
import json
import time
import warnings
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import yaml
from PIL import Image, ImageOps
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from thyroidai.data import prepare_split

REVISION = "b15fe293bd74f1a8a4f05bf88bcdf06a1934125f"
MANIFEST = "21847fd926745861ea0e2b7c2124f95824137087ba8b59283bfc6059753a4456"


def read_features(image_root, samples, input_size, feature_size):
    features = np.empty((len(samples), feature_size ** 2), dtype=np.float32)
    for i, sample in enumerate(samples):
        with Image.open(image_root / sample.file) as source:
            image = ImageOps.pad(source.convert("RGB"), (input_size, input_size))
            reduced = image.convert("L").resize((feature_size, feature_size), Image.Resampling.BILINEAR)
            features[i] = np.asarray(reduced, dtype=np.float32).reshape(-1) / 255.0
    return features


def score(labels, predictions, probabilities):
    return {
        "macro_f1": f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0),
        "accuracy": accuracy_score(labels, predictions),
        "recall_malignant": recall_score(labels, predictions, zero_division=0),
        "precision_malignant": precision_score(labels, predictions, zero_division=0),
        "specificity": recall_score(labels, predictions, pos_label=0, zero_division=0),
        "roc_auc": roc_auc_score(labels, probabilities),
    }


def fit_logistic(train_features, train_labels, validation_features, validation_labels, c, seed, settings):
    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, solver="lbfgs", class_weight=settings["class_weight"],
                           max_iter=settings["max_iter"], random_state=seed),
    )
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(train_features, train_labels)
    fit_seconds = time.perf_counter() - start
    logistic = pipeline.named_steps["logisticregression"]
    positive_index = logistic.classes_.tolist().index(1)
    prediction = pipeline.predict(validation_features)
    probability = pipeline.predict_proba(validation_features)[:, positive_index]
    result = {
        "C": c, "seed": seed, "fit_seconds": fit_seconds,
        "iterations": int(logistic.n_iter_.max()),
        "fit_warnings": [str(warning.message) for warning in messages],
        "parameters": int(logistic.coef_.size + logistic.intercept_.size),
        "validation": score(validation_labels, prediction, probability),
    }
    return pipeline, result


def train(args):
    if args.output.exists():
        raise FileExistsError(f"{args.output} zaten var. Yeni bir çıktı yolu seç.")
    if (args.data_root / ".thyroidxl_revision").read_text(encoding="ascii").strip() != REVISION:
        raise ValueError("Yerel ThyroidXL sürümü Model B ile eşleşmiyor.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = config["baseline"]["logistic_regression"]
    with TemporaryDirectory() as temporary:
        splits, split_summary, digest = prepare_split(
            args.data_root, config["dataset"], Path(temporary) / "split.json"
        )
    if digest != MANIFEST:
        raise ValueError(f"Manifest Model B ile eşleşmiyor: {digest}")

    start = time.perf_counter()
    train_rows, validation_rows = splits["train"], splits["validation"]
    train_labels = [row.label for row in train_rows]
    validation_labels = [row.label for row in validation_rows]
    counts = Counter(train_labels)
    majority = min(counts, key=lambda label: (-counts[label], label))
    majority_result = {
        "class": majority, "train_malignant_prevalence": counts[1] / len(train_labels),
        "parameters": 0, "fit_seconds": time.perf_counter() - start,
        "validation": score(validation_labels, [majority] * len(validation_labels),
                            [float(majority)] * len(validation_labels)),
    }

    start = time.perf_counter()
    image_root = args.data_root / "train/images"
    image_size = config["dataset"]["input_size"]
    feature_size = settings["grayscale_downsample"]
    train_features = read_features(image_root, train_rows, image_size, feature_size)
    validation_features = read_features(image_root, validation_rows, image_size, feature_size)
    feature_seconds = time.perf_counter() - start

    candidates = []
    fit_inputs = (train_features, train_labels, validation_features, validation_labels)
    for c in settings["C_grid"]:
        _, result = fit_logistic(*fit_inputs, c, config["training"]["tuning_seed"], settings)
        candidates.append(result)
        print(json.dumps({"stage": "tuning", **result}), flush=True)
    selected = max(candidates, key=lambda row: (row["validation"]["macro_f1"], -row["C"]))

    args.output.mkdir(parents=True, exist_ok=False)
    final = []
    for seed in config["training"]["seeds"]:
        pipeline, result = fit_logistic(*fit_inputs, selected["C"], seed, settings)
        name = f"logistic-{seed}.joblib"
        joblib.dump(pipeline, args.output / name)
        final.append({**result, "estimator": name})
        print(json.dumps({"stage": "final_validation", **result}), flush=True)

    results = {
        "thyroidxl_revision": REVISION, "manifest_sha256": digest, "split_summary": split_summary,
        "image_size": image_size, "feature_size": feature_size, "feature_seconds": feature_seconds,
        "majority": majority_result, "logistic_search": candidates,
        "selected_C": selected["C"], "logistic_validation": final,
    }
    temporary = args.output / "metrics.tmp"
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output / "metrics.json")
    print(f"Sonuçlar: {args.output / 'metrics.json'}")


def main():
    parser = argparse.ArgumentParser(description="ThyroidAI baseline eğitim ve doğrulama")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/ThyroidXL"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
