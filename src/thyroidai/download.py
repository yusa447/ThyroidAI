import argparse
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Yetkili ThyroidXL eğitim bölümünü indir.")
    parser.add_argument("--revision", required=True, help="Hugging Face veri setinin 40 karakterli commit SHA'sı")
    parser.add_argument("--output", type=Path, default=Path("data/raw/ThyroidXL"))
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision tam commit SHA olmalı.")
    if args.output.exists():
        parser.error("--output için yeni bir dizin seçin; veri sürümlerini karıştırmayın.")

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="VNPT-AI/ThyroidXL",
        repo_type="dataset",
        revision=args.revision,
        local_dir=args.output,
        allow_patterns=["train/images/**", "train/train_annotations.json"],
    )
    (args.output / ".thyroidxl_revision").write_text(args.revision + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
