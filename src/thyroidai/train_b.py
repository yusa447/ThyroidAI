import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="ThyroidAI Model B · train/validation")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/ThyroidXL"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", choices=("b1", "b2", "b3"), default="b1")
    parser.add_argument("--b1-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if (args.scenario == "b1") == bool(args.b1_checkpoint):
        parser.error("B2/B3 require --b1-checkpoint. B1 starts from ImageNet.")
    if args.batch_size is not None and args.batch_size < 2:
        parser.error("--batch-size must be at least 2.")
    return args


def main():
    args = parse_args()
    if not (args.data_root / "train/train_annotations.json").is_file():
        raise SystemExit("ThyroidXL eğitim verisi bulunamadı: --data-root yolunu kontrol edin.")
    if args.output.exists():
        raise SystemExit("Çıktı dizini zaten var. Yeni bir --output yolu seçin.")

    from thyroidai.training import train

    train(args)


if __name__ == "__main__":
    main()
