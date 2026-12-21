"""Model A eğitim CLI giriş noktası."""

import argparse
import json
from pathlib import Path

import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="ThyroidAI Model A · train/validation")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/ThyroidXL"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trial", choices=("a1", "a2", "a3", "final"), default="a1")
    parser.add_argument("--depth", type=int, choices=(3, 4), help="Blok sayısı (3: 32-64-128, 4: 32-64-128-256)")
    parser.add_argument("--lr", type=float, help="Öğrenme hızı (ör. 0.001 veya 0.0003)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--pilot", action="store_true", help="Yalnızca 2 epoch pilot ölçümü çalıştırır")
    parser.add_argument(
        "--skip-image-validation",
        action="store_true",
        help="Aynı oturumda tüm 9.541 görüntü daha önce doğrulandıysa tekrar tam PNG/SHA256 taramasını atlar (dosya varlığı ve manifest SHA-256 yine doğrulanır)",
    )
    parser.add_argument(
        "--allow-synthetic-counts",
        action="store_true",
        help="Yalnızca sentetik veri duman testi içindir; gerçek deneyde kullanmayın",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Eğitim yapmadan 3 ve 4 bloklu Model A mimari ve parametre özetini yazdırır",
    )
    args = parser.parse_args()
    if not args.summary_only:
        if args.output is None:
            parser.error("Eğitim için --output gerekli.")
        if args.batch_size is not None and args.batch_size < 2:
            parser.error("--batch-size en az 2 olmalı.")
    return args


def print_architecture_summaries(config_path: Path) -> None:
    from thyroidai.model_a import build_model, summarize_architecture

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = config["model_a"]
    input_size = int(config["dataset"]["input_size"])
    summaries = {}
    for depth, channels in sorted((int(k), list(v)) for k, v in model_cfg["depth_options"].items()):
        model = build_model(
            channels=channels,
            dropout=model_cfg["dropout"],
            in_channels=config["dataset"]["channels"],
            num_classes=2,
            kernel_size=model_cfg["conv_kernel_size"],
        )
        summaries[f"depth_{depth}"] = summarize_architecture(model, input_size=input_size)
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


def main():
    args = parse_args()
    if args.summary_only:
        print_architecture_summaries(args.config)
        return

    if not (args.data_root / "train/train_annotations.json").is_file():
        raise SystemExit("ThyroidXL eğitim verisi bulunamadı: --data-root yolunu kontrol edin.")
    if args.output.exists():
        raise SystemExit("Çıktı dizini zaten var. Yeni bir --output yolu seçin.")

    from thyroidai.training_a import train

    completion = train(args)
    print(json.dumps({"completed": completion}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
