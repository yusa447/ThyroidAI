import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    file: str
    patient: int
    label: int


def read_samples(root, labels, split="train"):
    if split not in ("train", "test"):
        raise ValueError("COCO bölümü train veya test olmalı.")
    annotations = root / split / f"{split}_annotations.json"
    if not annotations.is_file():
        raise FileNotFoundError(f"ThyroidXL/{split}/{split}_annotations.json bulunamadı.")
    coco = json.loads(annotations.read_text(encoding="utf-8"))
    categories = {
        category["id"]: labels[str(category["name"]).strip().lower()]
        for category in coco["categories"]
        if str(category["name"]).strip().lower() in labels
    }
    if len(categories) != 2 or set(categories.values()) != {0, 1}:
        raise ValueError("COCO kategori tablosunda benign ve malignant doğrulanamadı.")

    by_image = {}
    for annotation in coco["annotations"]:
        image_id = annotation["image_id"]
        if image_id in by_image or annotation["category_id"] not in categories:
            raise ValueError("Her görüntüde tek ve bilinen bir etiket bekleniyor.")
        by_image[image_id] = annotation

    samples = []
    for image in coco["images"]:
        annotation = by_image[image["id"]]
        # Accept explicit patient identifiers; a filename or image ID is not a patient ID.
        patient_fields = [
            entry[key]
            for entry in (image, annotation, image.get("attributes") or {}, annotation.get("attributes") or {})
            for key in ("patient_id", "patientId", "patientID", "patient")
            if key in entry and entry[key] is not None
        ]
        if not patient_fields or len({int(value) for value in patient_fields}) != 1:
            raise ValueError("COCO kaydında açık ve tutarlı bir hasta kimliği bulunamadı.")
        relative = Path(image["file_name"])
        if relative.is_absolute() or relative.drive or ".." in relative.parts:
            raise ValueError("Geçersiz görüntü yolu.")
        if relative.parts[:1] == ("images",):
            relative = relative.relative_to("images")
        samples.append(Sample(relative.as_posix(), int(patient_fields[0]), categories[annotation["category_id"]]))

    if (
        len(samples) != len(by_image)
        or {image["id"] for image in coco["images"]} != set(by_image)
        or len({sample.file for sample in samples}) != len(samples)
    ):
        raise ValueError("Tekrarlı kayıt veya etiketsiz görüntü bulundu.")
    return sorted(samples, key=lambda sample: sample.file)


def grouped_split(samples, seed, validation_fraction):
    patient_labels = {}
    for sample in samples:
        if patient_labels.setdefault(sample.patient, sample.label) != sample.label:
            raise ValueError("Aynı hastanın birden fazla sınıf etiketi var.")
    rng = random.Random(seed)
    validation_patients = set()
    for label in (0, 1):
        patients = sorted(patient for patient, value in patient_labels.items() if value == label)
        rng.shuffle(patients)
        count = round(len(patients) * validation_fraction)
        if not 0 < count < len(patients):
            raise ValueError("Her sınıf için eğitim ve doğrulamada hasta olmalı.")
        validation_patients.update(patients[:count])
    return {
        "train": [sample for sample in samples if sample.patient not in validation_patients],
        "validation": [sample for sample in samples if sample.patient in validation_patients],
    }


def validate_images(root, splits):
    from PIL import Image

    checksums = {}
    for split, samples in splits.items():
        partition = "test" if split == "test" else "train"
        image_root = (root / partition / "images").resolve()
        for sample in samples:
            path = (image_root / sample.file).resolve()
            if not path.is_relative_to(image_root) or not path.is_file():
                raise ValueError(f"{split} bölümünde eksik veya geçersiz bir görüntü yolu var.")
            try:
                with Image.open(path) as image:
                    image.load()
            except OSError:
                raise ValueError(f"{split} bölümünde okunamayan bir görüntü var.") from None
            checksum = hashlib.sha256(path.read_bytes()).hexdigest()
            if checksums.setdefault(checksum, split) != split:
                raise ValueError("Veri bölümleri arasında aynı görüntü bulundu.")


def prepare_split(root, config, destination, enforce_protocol_counts=True, validate_files=True):
    samples = read_samples(root, config["label_map"])
    splits = grouped_split(samples, config["split_seed"], config["validation_patient_fraction"])
    summary = {
        name: {
            "images": len(group),
            "patients": len({sample.patient for sample in group}),
            "class_counts": dict(Counter(sample.label for sample in group)),
        }
        for name, group in splits.items()
    }
    observed_sizes = [(values["images"], values["patients"]) for values in summary.values()]
    if enforce_protocol_counts and observed_sizes != [(7633, 2684), (1908, 670)]:
        raise ValueError(f"Veri bölünmesi protokolle eşleşmedi: {summary}")
    if validate_files:
        validate_images(root, splits)
    else:
        image_root = (root / "train" / "images").resolve()
        for group in splits.values():
            for sample in group:
                path = (image_root / sample.file).resolve()
                if not path.is_relative_to(image_root) or not path.is_file():
                    raise ValueError(f"Eksik veya geçersiz görüntü yolu: {sample.file}")

    manifest = {
        "samples": {name: [asdict(sample) for sample in group] for name, group in splits.items()},
        "annotation_sha256": hashlib.sha256((root / "train/train_annotations.json").read_bytes()).hexdigest(),
    }
    content = json.dumps(manifest, sort_keys=True).encode("utf-8")
    destination.write_bytes(content)
    return splits, summary, hashlib.sha256(content).hexdigest()
