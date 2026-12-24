import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from thyroidai.data import prepare_split, read_samples, validate_images

REVISION = "b15fe293bd74f1a8a4f05bf88bcdf06a1934125f"
MANIFEST = "21847fd926745861ea0e2b7c2124f95824137087ba8b59283bfc6059753a4456"
SEEDS = (42, 123, 2026)
B_RUNS = {
    42: {"b1": ("b1-42", 3, 3), "b2": ("b2-42-retry", 6, 10), "b3": ("b3-42", 11, 12)},
    123: {"b1": ("b1-123", 3, 3), "b2": ("b2-123", 1, 5), "b3": ("b3-123", 11, 12)},
    2026: {"b1": ("b1-2026", 3, 3), "b2": ("b2-2026-retry", 4, 8), "b3": ("b3-2026", 10, 12)},
}
FIELDS = ("file", "prediction", "probability_malignant")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_b(runs, config):
    import torch
    from thyroidai.model_b import build_model

    verified = []
    for seed, scenarios in B_RUNS.items():
        b1_digest = None
        for scenario, (folder, epoch, epochs_ran) in scenarios.items():
            root = runs / folder
            completion = read_json(root / "completed.json")
            history = read_json(root / "history.json")
            if completion != {"best_epoch": epoch, "epochs_ran": epochs_ran}:
                raise ValueError(f"{folder}: completed.json kilitli epoch değerleriyle eşleşmiyor.")
            if [row["epoch"] for row in history] != list(range(1, epochs_ran + 1)):
                raise ValueError(f"{folder}: eksik veya sıra dışı epoch geçmişi.")
            best = max(history, key=lambda row: (row["validation"]["macro_f1"], -row["validation"]["loss"]))
            if best["epoch"] != epoch:
                raise ValueError(f"{folder}: seçilen epoch doğrulama geçmişiyle eşleşmiyor.")

            path = root / "best.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            expected = {
                "scenario": scenario, "seed": seed, "epoch": epoch, "pilot": False,
                "batch_size": config["training"]["batch_size"],
                "image_size": config["dataset"]["input_size"],
                "amp": config["training"]["amp"],
                "initial_weights": config["model_b"]["weights"],
                "stage": config["model_b"]["scenarios"][scenario],
                "manifest_sha256": MANIFEST, "b1_checkpoint_sha256": b1_digest,
            }
            if any(checkpoint.get(key) != value for key, value in expected.items()):
                raise ValueError(f"{folder}: checkpoint metadata veya B1 SHA-256 uyuşmuyor.")
            state = checkpoint.get("state_dict")
            if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
                raise ValueError(f"{folder}: checkpoint ağırlıkları okunamadı.")
            build_model(config["model_b"], expected["stage"], state)
            digest = sha256(path)
            if scenario == "b1":
                b1_digest = digest
            verified.append({
                "run": folder, "scenario": scenario, "seed": seed, "epoch": epoch,
                "epochs_ran": epochs_ran, "checkpoint_sha256": digest,
                "validation_macro_f1": best["validation"]["macro_f1"],
            })
    return verified


def read_predictions(path, ordered_files):
    predictions = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if tuple(rows.fieldnames or ()) != FIELDS:
            raise ValueError(f"{path.name}: beklenen başlık {','.join(FIELDS)}.")
        for row in rows:
            file = row["file"]
            if file in predictions or row["prediction"] not in ("0", "1"):
                raise ValueError(f"{path.name}: tekrarlı görüntü veya geçersiz sınıf.")
            probability = float(row["probability_malignant"])
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(f"{path.name}: geçersiz malign olasılığı.")
            predictions[file] = (int(row["prediction"]), probability)
    if predictions.keys() != set(ordered_files):
        raise ValueError(f"{path.name}: tahmin listesi resmî test listesiyle eşleşmiyor.")
    return tuple(zip(*(predictions[file] for file in ordered_files)))


def metrics(labels, predicted, probabilities):
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    tn, fp, fn, tp = map(int, matrix.ravel())
    if not (tn + fp and tp + fn):
        raise ValueError("Ortak ölçümler için iki gerçek sınıf da gerekli.")
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "macro_f1": f1_score(labels, predicted, labels=[0, 1], average="macro", zero_division=0),
        "accuracy": accuracy_score(labels, predicted),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision_malignant": tp / (tp + fp) if tp + fp else 0.0,
        "recall_malignant": recall,
        "specificity": specificity,
        "roc_auc": roc_auc_score(labels, probabilities),
        "confusion_matrix": matrix.tolist(),
    }


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["scenario"], []).append(row["metrics"])
    return {
        scenario: {
            "n_runs": len(group),
            "metrics": {
                key: {
                    "mean": mean(run[key] for run in group),
                    "sample_std": stdev(run[key] for run in group) if len(group) > 1 else None,
                }
                for key in group[0] if key != "confusion_matrix"
            },
        }
        for scenario, group in groups.items()
    }


def official_samples(root, config):
    revision = (root / ".thyroidxl_revision").read_text(encoding="ascii").strip()
    if revision != REVISION:
        raise ValueError("ThyroidXL sürümü kilitli deney sürümüyle eşleşmiyor.")

    with TemporaryDirectory() as temporary:
        development, _, digest = prepare_split(root, config, Path(temporary) / "development.json")
    if digest != MANIFEST:
        raise ValueError("Yerel geliştirme manifesti checkpoint'lerle eşleşmiyor.")

    test = read_samples(root, config["label_map"], split="test")
    patients = {}
    for sample in test:
        if patients.setdefault(sample.patient, sample.label) != sample.label:
            raise ValueError("Resmî testte tutarsız hasta etiketi.")
    if len(patients) != 739 or Counter(row.label for row in test) != {0: 1120, 1: 974}:
        raise ValueError("Resmî test hasta ve görüntü sayıları protokolle eşleşmiyor.")

    development_samples = development["train"] + development["validation"]
    if patients.keys() & {row.patient for row in development_samples}:
        raise ValueError("Geliştirme ve test kümelerinde ortak hasta bulundu.")
    if {row.file for row in test} & {row.file for row in development_samples}:
        raise ValueError("Geliştirme ve test kümelerinde ortak görüntü adı bulundu.")
    validate_images(root, {"development": development_samples, "test": test})
    return development["train"], test


def infer_b(checkpoint_path, record, loader, config, device):
    import torch
    from thyroidai.model_b import build_model

    if sha256(checkpoint_path) != record["checkpoint_sha256"]:
        raise ValueError(f"{record['run']}: doğrulama sonrası checkpoint değişti.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model, _ = build_model(config, config["scenarios"][record["scenario"]], checkpoint["state_dict"])
    model.to(device).eval()
    predictions, probabilities = [], []
    with torch.no_grad():
        for inputs, _ in loader:
            with torch.autocast(device_type=device.type, enabled=checkpoint["amp"] and device.type == "cuda"):
                logits = model(inputs.to(device))
            if not torch.isfinite(logits).all():
                raise ValueError(f"{record['run']}: sonlu olmayan test çıktısı.")
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            probabilities.extend(logits.float().softmax(dim=1)[:, 1].cpu().tolist())
    return predictions, probabilities


def save_predictions(path, samples, predicted, probabilities):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((*FIELDS, "target"))
        writer.writerows((sample.file, label, score, sample.label)
                         for sample, label, score in zip(samples, predicted, probabilities, strict=True))


def evaluate(args, config, verified):
    import torch
    from torch.utils.data import DataLoader
    from thyroidai.transforms import UltrasoundImages

    if args.output.exists():
        raise FileExistsError(f"{args.output} zaten var. Final çıktıları ayrı dizinde tutulur.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadı. CPU veya CUDA ortamı seç.")
    external = [("baseline_logistic", None, "logistic.csv")]
    external.extend(("a", seed, f"a-{seed}.csv") for seed in SEEDS)
    if any(not (args.predictions_root / name).is_file() for _, _, name in external):
        raise FileNotFoundError("Model A ve lojistik regresyonun final tahmin CSV’leri eksik.")
    train, samples = official_samples(args.data_root, config["dataset"])
    image_ids = [sample.file for sample in samples]
    targets = [sample.label for sample in samples]
    external = [
        (scenario, seed, name, *read_predictions(args.predictions_root / name, image_ids))
        for scenario, seed, name in external
    ]

    majority = min(Counter(sample.label for sample in train).items(), key=lambda item: (-item[1], item[0]))[0]
    rows = [
        {"scenario": "baseline_majority", "seed": None,
         "metrics": metrics(targets, [majority] * len(samples), [float(majority)] * len(samples))}
    ]
    rows.extend({
        "scenario": scenario, "seed": seed, "predictions_file": name,
        "metrics": metrics(targets, predicted, probabilities),
    } for scenario, seed, name, predicted, probabilities in external)

    dataset = UltrasoundImages(args.data_root / "test/images", samples, config["dataset"], False)
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False, num_workers=0)
    args.output.mkdir(parents=True, exist_ok=False)
    for record in verified:
        checkpoint = args.runs_root / record["run"] / "best.pt"
        predicted, probabilities = infer_b(checkpoint, record, loader, config["model_b"], device)
        rows.append({**record, "metrics": metrics(targets, predicted, probabilities)})
        save_predictions(args.output / f"{record['run']}-local.csv", samples, predicted, probabilities)

    summary = {
        "thyroidxl_revision": REVISION,
        "development_manifest_sha256": MANIFEST,
        "test_annotations_sha256": sha256(args.data_root / "test/test_annotations.json"),
        "test_images": len(samples), "test_patients": len({sample.patient for sample in samples}),
        "label_order": [0, 1], "runs": rows, "summary": summarize(rows),
    }
    output = args.output / "metrics.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(output)


def main():
    parser = argparse.ArgumentParser(description="ThyroidAI ortak resmî test değerlendirmesi")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-b", action="store_true")
    mode.add_argument("--final-test", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/ThyroidXL"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--predictions-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/official-test"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.final_test and args.predictions_root is None:
        parser.error("--final-test için --predictions-root gerekli.")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    verified = verify_b(args.runs_root, config)
    if args.verify_b:
        print(json.dumps(verified, indent=2))
    else:
        evaluate(args, config, verified)


if __name__ == "__main__":
    main()
