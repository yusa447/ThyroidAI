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


def verify_all() -> tuple[list[str], list[str]]:
    missing: list[str] = []
    mismatched: list[str] = []
    for rel, expected in EXPECTED_SHA256.items():
        fp = ROOT / rel
        if not fp.is_file():
            missing.append(rel)
        else:
            actual = sha256_file(fp)
            if actual != expected:
                mismatched.append(f"{rel} (beklenen: {expected[:12]}..., bulunan: {actual[:12]}...)")
    return missing, mismatched


def download_via_http(dst: Path) -> None:
    headers = {"User-Agent": "ThyroidAI-WebDemo-Installer"}
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(DOWNLOAD_URL, headers=headers)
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
                print(f"\r  İndiriliyor: %{pct:5.1f} ({read_bytes / (1024*1024):.1f} / {total / (1024*1024):.1f} MB)", end="", flush=True)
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


def safe_extract(zip_path: Path) -> None:
    runs_root = (ROOT / "runs").resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Güvensiz arşiv yolu reddedildi: {info.filename}")
            norm_posix = info.filename.replace("\\", "/")
            if norm_posix not in EXPECTED_SHA256:
                raise ValueError(f"Beklenmeyen arşiv dosyası: {info.filename}")
            target = (ROOT / norm_posix).resolve()
            if not target.is_relative_to(runs_root):
                raise ValueError(f"Hedef yol runs/ dışında: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            print(f"  [CIKARTILDI] {norm_posix}")


def main() -> int:
    print("============================================================")
    print("ThyroidAI — Seed 42 Model Ağırlıkları Kontrol / İndirme")
    print("============================================================")
    missing, mismatched = verify_all()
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
        try:
            download_via_http(zip_path)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                print("[BILGI] Doğrudan indirme 404 döndü (depo henüz private olabilir). gh CLI deneniyor...")
                zip_path = download_via_gh(tmp_dir)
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

        print("[DOGRULAMA] Arşiv güvenli şekilde çıkarılıyor...")
        safe_extract(zip_path)

    missing, mismatched = verify_all()
    if missing or mismatched:
        print("[HATA] Çıkarma sonrası doğrulama başarısız!", file=sys.stderr)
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
