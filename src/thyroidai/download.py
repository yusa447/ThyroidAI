import argparse
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Yetkili ThyroidXL veri bölümünü indir.")
    parser.add_argument("--revision", required=True, help="Hugging Face veri setinin 40 karakterli commit SHA'sı")
    parser.add_argument("--output", type=Path, default=Path("data/raw/ThyroidXL"))
    parser.add_argument(
        "--split",
        choices=("train", "test", "all"),
        default="train",
        help="İndirilecek bölüm: train (varsayılan), test (mevcut aynı revizyonlu dizine), veya all.",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision tam commit SHA olmalı.")

    if args.split in ("train", "all"):
        if args.output.exists():
            parser.error("--output için yeni bir dizin seçin; veri sürümlerini karıştırmayın.")
        allow_patterns = ["train/images/**", "train/train_annotations.json"]
        if args.split == "all":
            allow_patterns.extend(["test/images/**", "test/test_annotations.json"])
    else:
        if not args.output.exists():
            parser.error("--split test için mevcut ve revizyonu sabitlenmiş --output dizini gerekli.")
        rev_file = args.output / ".thyroidxl_revision"
        if not rev_file.is_file():
            parser.error(f"{rev_file} bulunamadı; test bölümü revizyon doğrulaması olmadan indirilemez.")
        recorded = rev_file.read_text(encoding="ascii").strip()
        if recorded != args.revision:
            parser.error(f"Revizyon uyuşmuyor: yerel={recorded}, istenen={args.revision}.")
        if (args.output / "test").exists():
            parser.error(f"{args.output / 'test'} zaten var; test verisi üzerine yazılmaz.")
        allow_patterns = ["test/images/**", "test/test_annotations.json"]

    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="VNPT-AI/ThyroidXL",
        repo_type="dataset",
        revision=args.revision,
        local_dir=args.output,
        allow_patterns=allow_patterns,
    )
    if args.split in ("train", "all"):
        (args.output / ".thyroidxl_revision").write_text(args.revision + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
