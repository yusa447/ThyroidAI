"""ThyroidAI — Yerel Canlı Sınıflandırma Web Demosu (Veritabanı gerektirmez).

HücreLab AI'dan esinlenen yerel laboratuvar arayüzü için yalnızca Python standart
kütüphanesi (ThreadingHTTPServer) + mevcut .venv PyTorch / scikit-learn paketlerini kullanır.
Proje klasörüne kalıcı dosya yazmaz; yerel verileri ve ağırlıkları
yalnızca salt okunur olarak yükler. Hasta kimlikleri ve ham dosya adları tarayıcıya gönderilmez.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import mimetypes
import os
import random
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from thyroidai.data import grouped_split, read_samples
from thyroidai.model_a import build_model as build_model_a
from thyroidai.model_b import build_model as build_model_b

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
HOST = os.environ.get("THYROIDAI_HOST", "127.0.0.1")
PORT = int(os.environ.get("THYROIDAI_PORT", "8765"))
MAX_BODY_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000

SEEDS = (42, 123, 2026)

SEED42_EXPECTED_SHA256: dict[tuple[str, int], str] = {
    ("b3", 42): "de17f4522e2aa8666b9d51903c218ff3f102e66b6d966ce2b72c5cfe76aa253d",
    ("b2", 42): "f5404ad8a849123b7552fc9c23b193e305d5acb50ed11d9177a65231fa0c7bb5",
    ("b1", 42): "bed81839b210e7635582c0e6490a745f1bc5ca73cc7479f0e666fc7edf3000eb",
    ("a", 42): "4efb36ef42909d5441b0ed1308d5d2d177a163ccbe93aa9b0613206d40ceeba8",
    ("logistic", 42): "3b0f27eef655ef2aeb1908b47918b0cd910bafa84780392a9ed653a782efd9fc",
}

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "b3": {
        "id": "b3",
        "name": "Model B3 · ResNet-18 (Tüm Ağ)",
        "short_name": "Model B3",
        "family": "Transfer Learning",
        "description": "ImageNet ön eğitimli ResNet-18 — tüm katmanlar ince ayarlandı",
        "gradcam": True,
        "folders": {42: "b3-42", 123: "b3-123", 2026: "b3-2026"},
        "badge": "En İyi · 0,8136",
    },
    "b2": {
        "id": "b2",
        "name": "Model B2 · ResNet-18 (layer4 + fc)",
        "short_name": "Model B2",
        "family": "Transfer Learning",
        "description": "ImageNet ön eğitimli ResNet-18 — kısmi ince ayar",
        "gradcam": True,
        "folders": {42: "b2-42-retry", 123: "b2-123", 2026: "b2-2026-retry"},
        "badge": "0,7701",
    },
    "b1": {
        "id": "b1",
        "name": "Model B1 · ResNet-18 (Yalnız fc)",
        "short_name": "Model B1",
        "family": "Transfer Learning",
        "description": "Omurga dondurulmuş, yalnız sınıflandırma başlığı eğitildi",
        "gradcam": True,
        "folders": {42: "b1-42", 123: "b1-123", 2026: "b1-2026"},
        "badge": "0,6572",
    },
    "a": {
        "id": "a",
        "name": "Model A · Özel CNN (4 Blok)",
        "short_name": "Model A",
        "family": "Sıfırdan CNN",
        "description": "PyTorch ile rastgele ağırlıklarla eğitilen 4 bloklu özel CNN",
        "gradcam": True,
        "folders": {42: "a2-42", 123: "final-123", 2026: "final-2026"},
        "badge": "0,6374",
    },
    "logistic": {
        "id": "logistic",
        "name": "Lojistik Regresyon (C=0,1)",
        "short_name": "Lojistik Reg.",
        "family": "Baseline",
        "description": "32×32 gri tonlu piksel + StandardScaler + dengeli L-BFGS",
        "gradcam": False,
        "badge": "0,6689",
    },
    "majority": {
        "id": "majority",
        "name": "Çoğunluk Sınıfı (Kural)",
        "short_name": "Çoğunluk",
        "family": "Baseline",
        "description": "Her görüntü için eğitim çoğunluğu olan Benign (0) tahmin eder",
        "gradcam": False,
        "badge": "0,3485",
    },
}

MODEL_ORDER = ["b3", "b2", "b1", "a", "logistic", "majority"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def turbo_colormap(x: np.ndarray) -> np.ndarray:
    """Smooth scientific Turbo-like colormap for [0, 1] heatmaps -> uint8 RGB."""
    x = np.clip(x, 0.0, 1.0)
    # Piecewise blue -> cyan -> green -> yellow -> red palette
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    r = np.interp(x, stops, [0.18, 0.10, 0.30, 0.98, 0.85])
    g = np.interp(x, stops, [0.22, 0.62, 0.86, 0.78, 0.16])
    b = np.interp(x, stops, [0.68, 0.95, 0.52, 0.15, 0.12])
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


class ThyroidEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.config = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
        env_data_root = os.environ.get("THYROIDAI_DATA_ROOT")
        self.data_root = Path(env_data_root) if env_data_root else (ROOT / "data" / "raw" / "ThyroidXL")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        self.input_size = int(self.config["dataset"]["input_size"])
        self.feature_size = int(self.config["baseline"]["logistic_regression"]["grayscale_downsample"])
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(self.config["dataset"]["mean"], self.config["dataset"]["std"]),
        ])

        # Load official benchmark metrics (strictly aggregate)
        bench_path = ROOT / "runs" / "official-test" / "error_analysis.json"
        if not bench_path.is_file():
            bench_path = BASE_DIR / "benchmarks.json"
        self.benchmarks = json.loads(bench_path.read_text(encoding="utf-8"))
        self.official_f1 = {
            row["scenario"]: float(row["test_metrics"]["macro_f1"]["mean"])
            for row in self.benchmarks["comparison_table"]
        }

        # Build anonymous sample index only if local ThyroidXL dataset exists
        self.samples_by_id: dict[str, dict[str, Any]] = {}
        self.split_lists: dict[str, list[dict[str, Any]]] = {"test": [], "val": []}
        test_ann = self.data_root / "test" / "test_annotations.json"
        train_ann = self.data_root / "train" / "train_annotations.json"
        self.has_dataset = test_ann.is_file() and train_ann.is_file()

        if self.has_dataset:
            label_map = self.config["dataset"]["label_map"]
            test_samples = read_samples(self.data_root, label_map, split="test")
            dev_samples = read_samples(self.data_root, label_map, split="train")
            val_samples = grouped_split(
                dev_samples,
                int(self.config["dataset"]["split_seed"]),
                float(self.config["dataset"]["validation_patient_fraction"]),
            )["validation"]

            for idx, s in enumerate(test_samples, start=1):
                sid = f"TEST-{idx:04d}"
                entry = {
                    "id": sid,
                    "split": "test",
                    "label": int(s.label),
                    "label_tr": "İyi Huylu (Benign)" if s.label == 0 else "Kötü Huylu (Malign)",
                    "path": (self.data_root / "test" / "images" / s.file).resolve(),
                }
                self.samples_by_id[sid] = entry
                self.split_lists["test"].append(entry)

            for idx, s in enumerate(val_samples, start=1):
                sid = f"VAL-{idx:04d}"
                entry = {
                    "id": sid,
                    "split": "val",
                    "label": int(s.label),
                    "label_tr": "İyi Huylu (Benign)" if s.label == 0 else "Kötü Huylu (Malign)",
                    "path": (self.data_root / "train" / "images" / s.file).resolve(),
                }
                self.samples_by_id[sid] = entry
                self.split_lists["val"].append(entry)

        # In-memory model cache
        self.model_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self.sha_cache: dict[tuple[str, int], str] = {}
        self.thumb_cache: dict[str, bytes] = {}

        # Pre-warm B3 seed 42 only when its weight file is installed
        print(f"[ThyroidAI Web] Cihaz: {self.device} ({self.gpu_name})")
        if self.has_dataset:
            print(f"[ThyroidAI Web] Örnekler yüklendi: test={len(self.split_lists['test'])}, val={len(self.split_lists['val'])}")
        else:
            print("[ThyroidAI Web] Yerel ThyroidXL ham verisi bulunamadı; dosya yükleme + benchmark modu aktif.")
        w_b3 = self._weight_path("b3", 42)
        if w_b3 is not None and w_b3.is_file():
            try:
                self._get_model("b3", 42)
                print("[ThyroidAI Web] Model B3 (seed 42) ön ısıtma tamamlandı.")
            except Exception as exc:
                print(f"[ThyroidAI Web] UYARI: B3 ön ısıtma atlandı: {exc}")
        else:
            print("[ThyroidAI Web] Bilgi: Model B3 (seed 42) ağırlığı yerel olarak henüz yüklü değil.")

    def _weight_path(self, model_id: str, seed: int) -> Path | None:
        if model_id == "majority":
            return None
        if model_id == "logistic":
            return ROOT / "runs" / "baseline-validation" / f"logistic-{seed}.joblib"
        if model_id in ("a", "b1", "b2", "b3"):
            folder = MODEL_SPECS[model_id]["folders"][seed]
            return ROOT / "runs" / folder / "best.pt"
        return None

    def available_weights_summary(self) -> dict[str, Any]:
        models_by_seed: dict[str, list[str]] = {}
        available_seeds: list[int] = []
        weights_ready = False
        for seed in SEEDS:
            present: list[str] = []
            for mid in MODEL_ORDER:
                wp = self._weight_path(mid, seed)
                if wp is None:
                    present.append(mid)
                elif wp.is_file():
                    present.append(mid)
                    weights_ready = True
            models_by_seed[str(seed)] = present
            if any(m != "majority" for m in present):
                available_seeds.append(seed)
        return {
            "weights_ready": weights_ready,
            "available_seeds": available_seeds,
            "models_by_seed": models_by_seed,
        }

    def counts(self) -> dict[str, int]:
        t = self.split_lists["test"]
        v = self.split_lists["val"]
        return {
            "test": len(t),
            "test_benign": sum(1 for x in t if x["label"] == 0),
            "test_malignant": sum(1 for x in t if x["label"] == 1),
            "val": len(v),
            "val_benign": sum(1 for x in v if x["label"] == 0),
            "val_malignant": sum(1 for x in v if x["label"] == 1),
        }

    def public_models(self) -> list[dict[str, Any]]:
        out = []
        key_map = {
            "b3": "b3", "b2": "b2", "b1": "b1", "a": "a",
            "logistic": "baseline_logistic", "majority": "baseline_majority",
        }
        for mid in MODEL_ORDER:
            spec = MODEL_SPECS[mid]
            row = next(r for r in self.benchmarks["comparison_table"] if r["scenario"] == key_map[mid])
            out.append({
                "id": mid,
                "name": spec["name"],
                "short_name": spec["short_name"],
                "family": spec["family"],
                "description": spec["description"],
                "gradcam": spec["gradcam"],
                "badge": spec["badge"],
                "trainable_parameters": int(row["trainable_parameters"]),
                "test_macro_f1": float(row["test_metrics"]["macro_f1"]["mean"]),
                "test_accuracy": float(row["test_metrics"]["accuracy"]["mean"]),
                "test_roc_auc": float(row["test_metrics"]["roc_auc"]["mean"]),
            })
        return out

    def _get_model(self, model_id: str, seed: int) -> dict[str, Any]:
        key = (model_id, seed)
        if key in self.model_cache:
            return self.model_cache[key]

        if model_id == "majority":
            bundle = {
                "kind": "majority",
                "model": None,
                "sha256": "— (kural tabanlı)",
                "trainable_params": 0,
                "epoch": "—",
            }
        else:
            wp = self._weight_path(model_id, seed)
            if wp is None or not wp.is_file():
                raise FileNotFoundError(
                    f"Model ağırlığı bulunamadı ({model_id}, seed {seed}). "
                    "Önce web_demo/1_kurulum.bat çalıştırın veya yüklü bir tohum (ör. Seed 42) seçin."
                )
            digest = sha256_file(wp)
            expected = SEED42_EXPECTED_SHA256.get((model_id, seed))
            if expected is not None and digest != expected:
                raise ValueError(
                    f"Ağırlık dosyası SHA-256 doğrulamasından geçemedi ({model_id}, seed {seed}); "
                    "yükleme güvenlik nedeniyle engellendi."
                )

            if model_id == "logistic":
                pipeline = joblib.load(wp)
                logistic = pipeline.named_steps["logisticregression"]
                bundle = {
                    "kind": "logistic",
                    "model": pipeline,
                    "sha256": digest,
                    "trainable_params": int(logistic.coef_.size + logistic.intercept_.size),
                    "epoch": f"{int(logistic.n_iter_.max())} iter.",
                }
            elif model_id == "a":
                ckpt = torch.load(wp, map_location="cpu", weights_only=True)
                model = build_model_a(
                    channels=ckpt["channels"],
                    dropout=ckpt["dropout"],
                    in_channels=self.config["dataset"]["channels"],
                    num_classes=2,
                    kernel_size=ckpt.get("kernel_size", self.config["model_a"]["conv_kernel_size"]),
                    state_dict=ckpt["state_dict"],
                ).to(self.device)
                model.eval()
                bundle = {
                    "kind": "torch",
                    "model": model,
                    "target_layer": model.features[-1],
                    "sha256": digest,
                    "trainable_params": int(sum(p.numel() for p in model.parameters())),
                    "epoch": f"E{ckpt['epoch']}",
                }
            elif model_id in ("b1", "b2", "b3"):
                ckpt = torch.load(wp, map_location="cpu", weights_only=True)
                stage = self.config["model_b"]["scenarios"][model_id]
                model, _ = build_model_b(self.config["model_b"], stage, ckpt["state_dict"])
                model.to(self.device).eval()
                bundle = {
                    "kind": "torch",
                    "model": model,
                    "target_layer": model.layer4,
                    "sha256": digest,
                    "trainable_params": int(ckpt.get("trainable_parameters", sum(p.numel() for p in model.parameters() if p.requires_grad))),
                    "epoch": f"E{ckpt['epoch']}",
                }
            else:
                raise ValueError(f"Bilinmeyen model: {model_id}")

        self.model_cache[key] = bundle
        return bundle

    def get_image_bytes(self, sample_id: str, size: str = "full") -> tuple[bytes, str]:
        entry = self.samples_by_id[sample_id]
        if size == "thumb":
            if sample_id in self.thumb_cache:
                return self.thumb_cache[sample_id], "image/jpeg"
            with Image.open(entry["path"]) as im:
                padded = ImageOps.pad(im.convert("RGB"), (160, 160), color=(9, 20, 40))
                buf = io.BytesIO()
                padded.save(buf, format="JPEG", quality=84)
                data = buf.getvalue()
            if len(self.thumb_cache) < 2000:
                self.thumb_cache[sample_id] = data
            return data, "image/jpeg"
        return entry["path"].read_bytes(), "image/png"

    def _run_one(self, model_id: str, seed: int, padded_rgb: Image.Image, with_gradcam: bool) -> dict[str, Any]:
        bundle = self._get_model(model_id, seed)
        t0 = time.perf_counter()

        gradcam_rgba_b64 = None
        gradcam_blend_b64 = None
        supports_gradcam = bundle["kind"] == "torch"

        if bundle["kind"] == "majority":
            pred = 0
            prob_mal = 0.0
            prob_ben = 1.0
        elif bundle["kind"] == "logistic":
            reduced = padded_rgb.convert("L").resize((self.feature_size, self.feature_size), Image.Resampling.BILINEAR)
            feat = np.asarray(reduced, dtype=np.float32).reshape(1, -1) / 255.0
            pipe = bundle["model"]
            probs = pipe.predict_proba(feat)[0]
            classes = pipe.named_steps["logisticregression"].classes_.tolist()
            prob_ben = float(probs[classes.index(0)])
            prob_mal = float(probs[classes.index(1)])
            pred = int(pipe.predict(feat)[0])
        else:
            model = bundle["model"]
            tensor = self.transform(padded_rgb).unsqueeze(0).to(self.device)
            if with_gradcam:
                # Enable input grad so frozen backbones (e.g. B1) still retain an autograd graph on layer4.
                tensor.requires_grad_(True)
                captured: dict[str, torch.Tensor] = {}

                def fwd_hook(_module, _inp, out):
                    captured["acts"] = out

                handle = bundle["target_layer"].register_forward_hook(fwd_hook)
                grads = None
                acts = None
                logits = None
                try:
                    model.zero_grad(set_to_none=True)
                    with torch.enable_grad():
                        logits = model(tensor)
                        probs = logits.float().softmax(dim=1)[0]
                        pred = int(probs.argmax().item())
                        prob_ben = float(probs[0].item())
                        prob_mal = float(probs[1].item())
                        acts = captured.get("acts")
                        if acts is not None and acts.requires_grad:
                            score = logits[0, pred]
                            grads = torch.autograd.grad(score, acts, retain_graph=False, create_graph=False)[0]
                except Exception as exc:
                    print(f"[ThyroidAI Web] UYARI: Grad-CAM üretilemedi ({model_id}, seed {seed}): {exc}", file=sys.stderr)
                    grads = None
                finally:
                    handle.remove()

                if logits is None:
                    with torch.no_grad():
                        logits = model(tensor.detach())
                        probs = logits.float().softmax(dim=1)[0]
                        pred = int(probs.argmax().item())
                        prob_ben = float(probs[0].item())
                        prob_mal = float(probs[1].item())

                if grads is not None and acts is not None:
                    weights = grads.mean(dim=(2, 3), keepdim=True)
                    cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
                    cam = F.interpolate(cam, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
                    cam_np = cam[0, 0].detach().float().cpu().numpy()
                    cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
                    if cam_max > cam_min + 1e-8:
                        cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
                    else:
                        cam_norm = np.zeros_like(cam_np)

                    heat_rgb = turbo_colormap(cam_norm)
                    alpha = np.clip((cam_norm ** 0.85) * 235.0, 0, 235).astype(np.uint8)
                    heat_rgba = np.dstack([heat_rgb, alpha])
                    gradcam_rgba_b64 = encode_png_b64(Image.fromarray(heat_rgba, mode="RGBA"))

                    base_np = np.asarray(padded_rgb, dtype=np.float32)
                    w_blend = (cam_norm[..., None] ** 0.85) * 0.58
                    blended = np.clip(base_np * (1.0 - w_blend) + heat_rgb.astype(np.float32) * w_blend, 0, 255).astype(np.uint8)
                    gradcam_blend_b64 = encode_png_b64(Image.fromarray(blended, mode="RGB"))
                else:
                    supports_gradcam = False
            else:
                with torch.no_grad():
                    logits = model(tensor)
                    probs = logits.float().softmax(dim=1)[0]
                    pred = int(probs.argmax().item())
                    prob_ben = float(probs[0].item())
                    prob_mal = float(probs[1].item())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        confidence = prob_mal if pred == 1 else prob_ben
        return {
            "model_id": model_id,
            "model_name": MODEL_SPECS[model_id]["name"],
            "short_name": MODEL_SPECS[model_id]["short_name"],
            "family": MODEL_SPECS[model_id]["family"],
            "seed": seed,
            "prediction": pred,
            "prediction_label": "Kötü Huylu (Malign)" if pred == 1 else "İyi Huylu (Benign)",
            "prob_benign": round(prob_ben, 6),
            "prob_malignant": round(prob_mal, 6),
            "confidence": round(confidence, 6),
            "inference_ms": round(elapsed_ms, 1),
            "device": str(self.device).upper() if bundle["kind"] == "torch" else "CPU",
            "checkpoint_sha256": bundle["sha256"],
            "trainable_params": bundle["trainable_params"],
            "epoch_tag": bundle["epoch"],
            "supports_gradcam": supports_gradcam,
            "gradcam_rgba_b64": gradcam_rgba_b64,
            "gradcam_blend_b64": gradcam_blend_b64,
        }

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        model_id = str(payload.get("model_id", "b3"))
        if model_id not in MODEL_SPECS:
            raise ValueError(f"Geçersiz model: {model_id}")
        seed = int(payload.get("seed", 42))
        if seed not in SEEDS:
            raise ValueError(f"Geçersiz tohum: {seed}")
        mode = str(payload.get("mode", "single"))

        sample_id = payload.get("sample_id")
        image_b64 = payload.get("image_b64")

        true_label = None
        true_label_tr = None
        source_tag = "Özel Yükleme"
        orig_size = None

        if sample_id:
            if sample_id not in self.samples_by_id:
                raise KeyError(f"Örnek bulunamadı: {sample_id}")
            entry = self.samples_by_id[sample_id]
            with Image.open(entry["path"]) as im:
                orig_size = list(im.size)
                padded_rgb = ImageOps.pad(im.convert("RGB"), (self.input_size, self.input_size))
            true_label = entry["label"]
            true_label_tr = entry["label_tr"]
            source_tag = f"{'Resmî Test' if entry['split'] == 'test' else 'Doğrulama'} · {sample_id}"
        elif image_b64:
            raw = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
            data = base64.b64decode(raw)
            if len(data) > 8 * 1024 * 1024:
                raise ValueError("Görüntü boyutu 8 MB sınırını aşıyor.")
            with Image.open(io.BytesIO(data)) as im:
                if im.width * im.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Görüntü çözünürlüğü izin verilen sınırı aşıyor.")
                orig_size = list(im.size)
                padded_rgb = ImageOps.pad(im.convert("RGB"), (self.input_size, self.input_size))
            sample_id = "UPLOAD"
        else:
            raise ValueError("sample_id veya image_b64 gereklidir.")

        letterbox_b64 = encode_png_b64(padded_rgb)

        with self.lock:
            primary = self._run_one(model_id, seed, padded_rgb, with_gradcam=True)
            primary["is_correct"] = None if true_label is None else (primary["prediction"] == true_label)

            comparisons = None
            if mode == "compare_all":
                comparisons = []
                for mid in MODEL_ORDER:
                    if mid == model_id:
                        row = {k: v for k, v in primary.items() if not k.endswith("_b64")}
                    else:
                        wp = self._weight_path(mid, seed)
                        if wp is not None and not wp.is_file():
                            continue
                        row = self._run_one(mid, seed, padded_rgb, with_gradcam=False)
                        row.pop("gradcam_rgba_b64", None)
                        row.pop("gradcam_blend_b64", None)
                        row["is_correct"] = None if true_label is None else (row["prediction"] == true_label)
                    row["official_test_f1"] = self.official_f1.get(
                        {"logistic": "baseline_logistic", "majority": "baseline_majority"}.get(mid, mid)
                    )
                    comparisons.append(row)

        return {
            "sample_id": sample_id,
            "source_tag": source_tag,
            "orig_size": orig_size,
            "input_size": [self.input_size, self.input_size],
            "true_label": true_label,
            "true_label_tr": true_label_tr,
            "letterbox_b64": letterbox_b64,
            "primary": primary,
            "comparisons": comparisons,
        }


ENGINE = ThyroidEngine()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        pass  # Keep console clean

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, cache: str = "no-store") -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                fp = STATIC_DIR / "index.html"
                self._send_bytes(fp.read_bytes(), "text/html; charset=utf-8")
                return

            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                fp = (STATIC_DIR / rel).resolve()
                if not fp.is_relative_to(STATIC_DIR.resolve()) or not fp.is_file():
                    self._send_json({"error": "Dosya bulunamadı"}, 404)
                    return
                ctype = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype in ("application/javascript",):
                    ctype += "; charset=utf-8"
                self._send_bytes(fp.read_bytes(), ctype)
                return

            if path == "/api/health":
                wsum = ENGINE.available_weights_summary()
                self._send_json({
                    "ok": True,
                    "device": str(ENGINE.device).upper(),
                    "gpu_name": ENGINE.gpu_name,
                    "has_dataset": ENGINE.has_dataset,
                    "weights_ready": wsum["weights_ready"],
                    "available_seeds": wsum["available_seeds"],
                    "models_by_seed": wsum["models_by_seed"],
                    "counts": ENGINE.counts(),
                    "models": ENGINE.public_models(),
                    "seeds": list(SEEDS),
                    "revision": ENGINE.benchmarks["thyroidxl_revision"],
                })
                return

            if path == "/api/benchmarks":
                self._send_json(ENGINE.benchmarks)
                return

            if path == "/api/samples/random":
                split = qs.get("split", ["test"])[0]
                label = qs.get("label", ["all"])[0]
                pool = ENGINE.split_lists.get(split, ENGINE.split_lists["test"])
                if label in ("0", "1"):
                    pool = [s for s in pool if s["label"] == int(label)]
                if not pool:
                    self._send_json({"error": "Filtreye uygun örnek yok"}, 404)
                    return
                s = random.choice(pool)
                self._send_json({
                    "id": s["id"],
                    "split": s["split"],
                    "label": s["label"],
                    "label_tr": s["label_tr"],
                    "thumb_url": f"/api/image/{s['id']}?size=thumb",
                    "full_url": f"/api/image/{s['id']}?size=full",
                })
                return

            if path == "/api/samples":
                split = qs.get("split", ["test"])[0]
                label = qs.get("label", ["all"])[0]
                page = max(1, int(qs.get("page", ["1"])[0]))
                page_size = min(48, max(6, int(qs.get("page_size", ["12"])[0])))
                pool = ENGINE.split_lists.get(split, ENGINE.split_lists["test"])
                if label in ("0", "1"):
                    pool = [s for s in pool if s["label"] == int(label)]
                total = len(pool)
                total_pages = max(1, (total + page_size - 1) // page_size)
                page = min(page, total_pages)
                chunk = pool[(page - 1) * page_size : page * page_size]
                self._send_json({
                    "split": split,
                    "label": label,
                    "page": page,
                    "page_size": page_size,
                    "total": total,
                    "total_pages": total_pages,
                    "items": [
                        {
                            "id": s["id"],
                            "split": s["split"],
                            "label": s["label"],
                            "label_tr": s["label_tr"],
                            "thumb_url": f"/api/image/{s['id']}?size=thumb",
                            "full_url": f"/api/image/{s['id']}?size=full",
                        }
                        for s in chunk
                    ],
                })
                return

            if path.startswith("/api/image/"):
                sample_id = path[len("/api/image/"):]
                if sample_id not in ENGINE.samples_by_id:
                    self._send_json({"error": "Örnek bulunamadı"}, 404)
                    return
                size = qs.get("size", ["full"])[0]
                try:
                    data, ctype = ENGINE.get_image_bytes(sample_id, size=size)
                except FileNotFoundError as exc:
                    print(f"[ThyroidAI Web] Eksik galeri görüntüsü: {exc}", file=sys.stderr)
                    self._send_json({"error": "Yerel görüntü dosyası bulunamadı."}, 404)
                    return
                self._send_bytes(data, ctype, cache="no-store")
                return

            self._send_json({"error": "Uç nokta bulunamadı"}, 404)
        except Exception as exc:
            print(f"[ThyroidAI Web] GET hatası: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            self._send_json({"error": "Sunucu iç hatası oluştu."}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self._send_json({"error": "Uç nokta bulunamadı"}, 404)
            return
        try:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None or not raw_len.isdigit():
                self._send_json({"error": "Geçersiz Content-Length başlığı."}, 400)
                return
            length = int(raw_len)
            if length <= 0:
                self._send_json({"error": "İstek gövdesi boş."}, 400)
                return
            if length > MAX_BODY_BYTES:
                self._send_json({"error": "İstek gövdesi izin verilen boyut sınırını (12 MB) aşıyor."}, 413)
                return
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            result = ENGINE.predict(payload)
            self._send_json(result)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, 404)
        except FileNotFoundError as exc:
            print(f"[ThyroidAI Web] Eksik dosya: {exc}", file=sys.stderr)
            self._send_json({"error": "İstenen model ağırlığı veya yerel görüntü dosyası bulunamadı. Önce web_demo/1_kurulum.bat çalıştırın."}, 503)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, 400)
        except Exception as exc:
            print(f"[ThyroidAI Web] POST hatası: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            self._send_json({"error": "Çıkarım sırasında beklenmeyen bir hata oluştu."}, 500)


def main() -> None:
    if ENGINE.has_dataset and HOST not in ("127.0.0.1", "localhost", "::1"):
        print(
            "[ThyroidAI Web] HATA: Yerel ThyroidXL galerisi etkinken sunucu yalnızca loopback (127.0.0.1) adresine bağlanabilir.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[ThyroidAI Web] Hazır: http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ThyroidAI Web] Kapatılıyor...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
