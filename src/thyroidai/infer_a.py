"""Model A final checkpoint doğrulaması ve kilit sonrası ortak test CSV üretimi."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from thyroidai.data import read_samples
from thyroidai.model_a import build_model
from thyroidai.transforms import UltrasoundImages

EXPECTED_REVISION = "b15fe293bd74f1a8a4f05bf88bcdf06a1934125f"
EXPECTED_MANIFEST = "21847fd926745861ea0e2b7c2124f95824137087ba8b59283bfc6059753a4456"
SEEDS = (42, 123, 2026)
FIELDS = ("file", "prediction", "probability_malignant")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_runs(run_dirs: dict[int, Path], config: dict, expected_manifest: str | None = EXPECTED_MANIFEST) -> list[dict]:
    verified = []
    reference_arch = None
    for seed in SEEDS:
        root = run_dirs[seed]
        run_meta = json.loads((root / "run.json").read_text(encoding="utf-8"))
        history = json.loads((root / "history.json").read_text(encoding="utf-8"))
        completion = json.loads((root / "completed.json").read_text(encoding="utf-8"))
        ckpt_path = root / "best.pt"
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)

        if checkpoint.get("pilot") or checkpoint.get("synthetic_test"):
            raise ValueError(f"{root}: pilot veya sentetik koşu final doğrulamada kullanılamaz.")
        if checkpoint.get("seed") != seed:
            raise ValueError(f"{root}: seed uyuşmuyor ({checkpoint.get('seed')} != {seed}).")
        if expected_manifest and checkpoint.get("manifest_sha256") != expected_manifest:
            raise ValueError(f"{root}: manifest_sha256 ortak manifest ile uyuşmuyor.")
        if [row["epoch"] for row in history] != list(range(1, completion["epochs_ran"] + 1)):
            raise ValueError(f"{root}: eksik veya sıra dışı epoch geçmişi.")

        best = max(history, key=lambda row: (row["validation"]["macro_f1"], -row["validation"]["loss"]))
        if best["epoch"] != completion["best_epoch"] or checkpoint.get("epoch") != best["epoch"]:
            raise ValueError(f"{root}: seçilen epoch doğrulama geçmişiyle eşleşmiyor.")

        arch_key = (tuple(checkpoint["channels"]), float(checkpoint["lr"]), float(checkpoint["dropout"]))
        if reference_arch is None:
            reference_arch = arch_key
        elif arch_key != reference_arch:
            raise ValueError(f"{root}: üç seed arasında mimari veya LR tutarsız.")

        state = checkpoint.get("state_dict")
        if not isinstance(state, dict) or not state or not all(torch.is_tensor(v) for v in state.values()):
            raise ValueError(f"{root}: checkpoint ağırlıkları okunamadı.")

        model = build_model(
            channels=checkpoint["channels"],
            dropout=checkpoint["dropout"],
            in_channels=config["dataset"]["channels"],
            num_classes=2,
            kernel_size=checkpoint.get("kernel_size", config["model_a"]["conv_kernel_size"]),
            state_dict=state,
        )
        verified.append({
            "run": str(root),
            "seed": seed,
            "channels": list(checkpoint["channels"]),
            "lr": float(checkpoint["lr"]),
            "best_epoch": int(best["epoch"]),
            "epochs_ran": int(completion["epochs_ran"]),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "validation_macro_f1": float(best["validation"]["macro_f1"]),
            "manifest_sha256": checkpoint["manifest_sha256"],
            "checkpoint_sha256": sha256(ckpt_path),
            "total_seconds": float(completion.get("total_seconds", sum(r["seconds"] for r in history))),
            "run_meta_git_sha": run_meta.get("git_sha"),
        })
    return verified


def predict_official_test(run_dirs: dict[int, Path], data_root: Path, config: dict, output_dir: Path, device_name: str) -> None:
    rev_file = data_root / ".thyroidxl_revision"
    if not rev_file.is_file() or rev_file.read_text(encoding="ascii").strip() != EXPECTED_REVISION:
        raise ValueError("ThyroidXL revizyonu kilitli deney ile eşleşmiyor.")

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadı.")

    samples = read_samples(data_root, config["dataset"]["label_map"], split="test")
    if len(samples) != 2094 or len({s.patient for s in samples}) != 739:
        raise ValueError(f"Resmî test sayımları protokolle uyuşmuyor: {len(samples)} görüntü.")

    dataset = UltrasoundImages(data_root / "test/images", samples, config["dataset"], training=False)
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=False, num_workers=0)
    output_dir.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        ckpt_path = run_dirs[seed] / "best.pt"
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = build_model(
            channels=checkpoint["channels"],
            dropout=checkpoint["dropout"],
            in_channels=config["dataset"]["channels"],
            num_classes=2,
            kernel_size=checkpoint.get("kernel_size", config["model_a"]["conv_kernel_size"]),
            state_dict=checkpoint["state_dict"],
        )
        model.to(device)
        model.eval()

        predictions: list[int] = []
        probabilities: list[float] = []
        with torch.no_grad():
            for inputs, _ in loader:
                with torch.autocast(device_type=device.type, enabled=bool(checkpoint["amp"]) and device.type == "cuda"):
                    logits = model(inputs.to(device))
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Seed {seed}: sonlu olmayan test çıktısı.")
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
                probabilities.extend(logits.float().softmax(dim=1)[:, 1].cpu().tolist())

        csv_path = output_dir / f"a-{seed}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(
                (sample.file, pred, f"{prob:.8f}")
                for sample, pred, prob in zip(samples, predictions, probabilities, strict=True)
            )
        print(f"Yazıldı: {csv_path} ({len(samples)} satır)")


def main():
    parser = argparse.ArgumentParser(description="ThyroidAI Model A doğrulama ve final test CSV üretimi")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true", help="Üç final checkpoint'i test verisi olmadan doğrular")
    mode.add_argument(
        "--predict-test",
        action="store_true",
        help="Yalnızca ekip ayarları kilitledikten sonra resmî test CSV'lerini (a-42/123/2026.csv) üretir",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/ThyroidXL"))
    parser.add_argument("--run-42", type=Path, required=True)
    parser.add_argument("--run-123", type=Path, required=True)
    parser.add_argument("--run-2026", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/final-inputs"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--skip-manifest-check", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_dirs = {42: args.run_42, 123: args.run_123, 2026: args.run_2026}
    verified = verify_runs(
        run_dirs,
        config,
        expected_manifest=None if args.skip_manifest_check else EXPECTED_MANIFEST,
    )
    print(json.dumps(verified, indent=2, ensure_ascii=False))
    if args.predict_test:
        predict_official_test(run_dirs, args.data_root, config, args.output_dir, args.device)


if __name__ == "__main__":
    main()
