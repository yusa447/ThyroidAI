"""ThyroidAI Web Demosu — Eğitilmiş Model Ağırlıklarını İndirici (Seed 42).

Eğitilmiş model ağırlıkları (ham görüntü, mask, anotasyon veya hasta kimliği içermez),
ThyroidXL yazarının 10 Aralık 2026 tarihli yazılı izni kapsamında yalnızca ticari olmayan
akademik kullanım amacıyla GitHub Release (v1.0-weights) üzerinde yayımlanır.

Kaynak: V. H. Duong vd., "ThyroidXL: Advancing Thyroid Nodule Diagnosis with an
Expert-Labeled, Pathology-Validated Dataset," in Proc. MICCAI, 2025,
doi: 10.1007/978-3-032-05182-0_60.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
REPO = "yusa447/ThyroidAI"
TAG = "v1.0-weights"
ASSET_NAME = "thyroidai-weights-seed42.zip"
DOWNLOAD_URL = f"https://github.com/{REPO}/releases/download/{TAG}/{ASSET_NAME}"

EXPECTED_SHA256: dict[str, str] = {
    "runs/b3-42/best.pt": "de17f4522e2aa8666b9d51903c218ff3f102e66b6d966ce2b72c5cfe76aa253d",
    "runs/b2-42-retry/best.pt": "f5404ad8a849123b7552fc9c23b193e305d5acb50ed11d9177a65231fa0c7bb5",
    "runs/b1-42/best.pt": "bed81839b210e7635582c0e6490a745f1bc5ca73cc7479f0e666fc7edf3000eb",
    "runs/a2-42/best.pt": "4efb36ef42909d5441b0ed1308d5d2d177a163ccbe93aa9b0613206d40ceeba8",
    "runs/baseline-validation/logistic-42.joblib": "3b0f27eef655ef2aeb1908b47918b0cd910bafa84780392a9ed653a782efd9fc",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dir(base: Path) -> tuple[list[str], list[str]]:
    missing: list[str] = []
    mismatched: list[str] = []
    for rel, expected in EXPECTED_SHA256.items():
        fp = base / rel
        if not fp.is_file():
            missing.append(rel)
        else:
            actual = sha256_file(fp)
            if actual != expected:
                mismatched.append(f"{rel} (beklenen: {expected[:12]}..., bulunan: {actual[:12]}...)")
    return missing, mismatched


def download_via_http(dst: Path) -> None:
    """Download public release archive without attaching any Authorization token."""
    req = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "ThyroidAI-WebDemo-Installer"})
    print(f"[INDIR] {DOWNLOAD_URL}")
    with urllib.request.urlopen(req, timeout=180) as resp, dst.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        read_bytes = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            read_bytes += len(chunk)
            if total > 0:
                pct = (read_bytes / total) * 100.0
                print(
                    f"\r  İndiriliyor: %{pct:5.1f} ({read_bytes / (1024*1024):.1f} / {total / (1024*1024):.1f} MB)",
                    end="",
                    flush=True,
                )
        print()


def download_via_gh(dst_dir: Path) -> Path:
    if shutil.which("gh") is None:
        raise RuntimeError("GitHub CLI (gh) bulunamadı.")
    print(f"[INDIR] gh release download {TAG} --repo {REPO} -p {ASSET_NAME}")
    res = subprocess.run(
        ["gh", "release", "download", TAG, "--repo", REPO, "-p", ASSET_NAME, "--dir", str(dst_dir), "--clobber"],
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"gh release download başarısız oldu (kod: {res.returncode}).")
    return dst_dir / ASSET_NAME


def safe_extract_and_verify(zip_path: Path, staging_dir: Path) -> None:
    """Extract to isolated staging dir, verify all SHA-256 checksums, then atomically replace."""
    staging_root = staging_dir.resolve()
    staging_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        seen: set[str] = set()
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Güvensiz arşiv yolu reddedildi: {info.filename}")
            norm_posix = info.filename.replace("\\", "/")
            if norm_posix not in EXPECTED_SHA256:
                raise ValueError(f"Beklenmeyen arşiv dosyası: {info.filename}")
            if norm_posix in seen:
                raise ValueError(f"Yinelenen arşiv girdisi: {norm_posix}")
            seen.add(norm_posix)
            target = (staging_root / norm_posix).resolve()
            if not target.is_relative_to(staging_root):
                raise ValueError(f"Hedef yol geçici dizin dışında: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    missing, mismatched = verify_dir(staging_root)
    if missing or mismatched:
        details = []
        if missing:
            details.append("eksik=" + ", ".join(missing))
        if mismatched:
            details.append("uyuşmayan=" + ", ".join(mismatched))
        raise ValueError("Geçici dizin SHA-256 doğrulaması başarısız (" + "; ".join(details) + ").")

    runs_root = (ROOT / "runs").resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    for rel in EXPECTED_SHA256:
        src_fp = (staging_root / rel).resolve()
        dst_fp = (ROOT / rel).resolve()
        if not dst_fp.is_relative_to(runs_root):
            raise ValueError(f"Hedef yol runs/ dışında: {dst_fp}")
        dst_fp.parent.mkdir(parents=True, exist_ok=True)
        # Atomic replace when on same volume; fallback copy+replace otherwise
        try:
            os.replace(src_fp, dst_fp)
        except OSError:
            tmp_dst = dst_fp.with_suffix(dst_fp.suffix + ".tmp")
            shutil.copy2(src_fp, tmp_dst)
            os.replace(tmp_dst, dst_fp)
        print(f"  [DOGRULANDI & YERLESTIRILDI] {rel}")


def main() -> int:
    print("============================================================")
    print("ThyroidAI — Seed 42 Model Ağırlıkları Kontrol / İndirme")
    print("============================================================")
    missing, mismatched = verify_dir(ROOT)
    if not missing and not mismatched:
        print("[OK] Seed 42 model ağırlıkları zaten mevcut ve SHA-256 doğrulandı.")
        return 0

    if missing:
        print(f"[BILGI] Eksik dosyalar ({len(missing)}): " + ", ".join(missing))
    if mismatched:
        print(f"[UYARI] SHA-256 uyuşmayan dosyalar ({len(mismatched)}): " + ", ".join(mismatched))

    with tempfile.TemporaryDirectory(prefix="thyroidai_w_") as tmp:
        tmp_dir = Path(tmp)
        zip_path = tmp_dir / ASSET_NAME
        staging_dir = tmp_dir / "staging"

        try:
            download_via_http(zip_path)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                print("[BILGI] Doğrudan indirme 404 döndü (depo henüz private olabilir). gh CLI deneniyor...")
                try:
                    zip_path = download_via_gh(tmp_dir)
                except Exception as gh_exc:
                    print(f"[HATA] Ağırlıklar indirilemedi: {gh_exc}", file=sys.stderr)
                    return 1
            else:
                print(f"[HATA] HTTP indirme hatası: {exc}", file=sys.stderr)
                return 1
        except Exception as exc:
            print(f"[BILGI] Doğrudan indirme başarısız ({exc}). gh CLI deneniyor...")
            try:
                zip_path = download_via_gh(tmp_dir)
            except Exception as gh_exc:
                print(f"[HATA] Ağırlıklar indirilemedi: {gh_exc}", file=sys.stderr)
                return 1

        print("[DOGRULAMA] Arşiv geçici dizinde açılıyor ve SHA-256 kontrol ediliyor...")
        try:
            safe_extract_and_verify(zip_path, staging_dir)
        except Exception as exc:
            print(f"[HATA] Arşiv çıkarılamadı veya doğrulanamadı: {exc}", file=sys.stderr)
            return 1

    missing, mismatched = verify_dir(ROOT)
    if missing or mismatched:
        print("[HATA] Yerleştirme sonrası doğrulama başarısız!", file=sys.stderr)
        if missing:
            print("  Eksik:", missing, file=sys.stderr)
        if mismatched:
            print("  Uyuşmayan:", mismatched, file=sys.stderr)
        return 1

    print("[OK] 5 adet Seed 42 model ağırlığı indirildi ve SHA-256 doğrulandı.")
    print("")
    print("Atıf ve Kullanım Notu:")
    print("  Bu ağırlıklar ThyroidXL (MICCAI 2025) üzerinde eğitilmiştir.")
    print("  Yalnızca ticari olmayan akademik kullanım içindir; ham veri içermez.")
    print("  Kaynak: V. H. Duong vd., MICCAI 2025, doi: 10.1007/978-3-032-05182-0_60")
    print("  Resmî veri: https://huggingface.co/datasets/VNPT-AI/ThyroidXL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
