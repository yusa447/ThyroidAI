"""Model A eğitim, doğrulama, metrik hesaplama ve checkpoint kaydı."""

import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader

from thyroidai.data import prepare_split
from thyroidai.model_a import build_model, summarize_architecture
from thyroidai.transforms import UltrasoundImages


def save_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def current_git_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def read_dataset_revision(data_root: Path) -> str | None:
    revision_file = data_root / ".thyroidxl_revision"
    if revision_file.is_file():
        return revision_file.read_text(encoding="ascii").strip()
    return None


def compute_metrics(targets: list[int], predictions: list[int], probabilities: list[float], loss: float) -> dict:
    cm = confusion_matrix(targets, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    try:
        roc_auc = float(roc_auc_score(targets, probabilities))
    except ValueError:
        roc_auc = None

    return {
        "loss": float(loss),
        "macro_f1": float(f1_score(targets, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "precision_malignant": float(precision_score(targets, predictions, zero_division=0)),
        "recall_malignant": float(recall_score(targets, predictions, zero_division=0)),
        "specificity": float(specificity),
        "roc_auc": roc_auc,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def make_loaders(root: Path, splits: dict, config: dict, seed: int, batch_size: int, num_workers: int, pin_memory: bool):
    loaders = {}
    train_size = len(splits["train"])
    if batch_size > train_size:
        raise ValueError("Batch boyutu eğitim örneği sayısından büyük.")
    # BatchNorm tekil batch hatasını önlemek için.
    drop_last = train_size % batch_size == 1
    for name, samples in splits.items():
        is_train = name == "train"
        loaders[name] = DataLoader(
            UltrasoundImages(root / "train/images", samples, config["dataset"], is_train),
            shuffle=is_train,
            batch_size=batch_size,
            num_workers=num_workers,
            generator=torch.Generator().manual_seed(seed),
            pin_memory=pin_memory,
            drop_last=is_train and drop_last,
        )
    return loaders


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    amp: bool,
    optimizer=None,
    scaler=None,
) -> dict:
    total_loss = 0.0
    total_weight = 0.0
    targets: list[int] = []
    predictions: list[int] = []
    probabilities: list[float] = []

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(inputs)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Kayıp sonlu değil. Bu koşu geçerli bir checkpoint üretemez.")
        if optimizer is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        weight = criterion.weight[labels].sum().item()
        total_loss += loss.item() * weight
        total_weight += weight
        probs = logits.detach().float().softmax(dim=1)[:, 1]
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
        probabilities.extend(probs.cpu().tolist())

    return compute_metrics(targets, predictions, probabilities, total_loss / total_weight)


def resolve_model_a_settings(config: dict, trial: str, depth: int | None, lr: float | None) -> tuple[list[int], float]:
    model_cfg = config["model_a"]
    depth_map = {int(k): list(v) for k, v in model_cfg["depth_options"].items()}

    if trial == "a1":
        channels = depth_map[3]
        resolved_lr = float(lr if lr is not None else model_cfg["trials"]["a1"]["lr"])
    elif trial == "a2":
        channels = depth_map[4]
        resolved_lr = float(lr if lr is not None else model_cfg["trials"]["a2"]["lr"])
    elif trial == "a3":
        if depth not in depth_map:
            raise ValueError("A3 denemesi için --depth (3 veya 4) belirtilmelidir (A1/A2 kazananı).")
        channels = depth_map[depth]
        resolved_lr = float(lr if lr is not None else model_cfg["trials"]["a3"]["lr"])
    elif trial == "final":
        if depth not in depth_map:
            raise ValueError("Final koşusu için --depth (3 veya 4) belirtilmelidir.")
        if lr is None:
            raise ValueError("Final koşusu için --lr (ör. 0.001 veya 0.0003) belirtilmelidir.")
        channels = depth_map[depth]
        resolved_lr = float(lr)
    else:
        raise ValueError(f"Bilinmeyen trial: {trial}")
    return channels, resolved_lr


def train(args) -> dict:
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = config["training"]
    model_cfg = config["model_a"]

    channels, lr = resolve_model_a_settings(config, args.trial, args.depth, args.lr)
    batch = int(args.batch_size or settings["batch_size"])
    num_workers = int(args.num_workers if args.num_workers is not None else settings["num_workers"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadı. RTX 4060 veya Colab GPU ortamı gerekli.")
    device = torch.device("cuda")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    args.output.mkdir(parents=True, exist_ok=False)
    splits, summary, split_hash = prepare_split(
        args.data_root,
        config["dataset"],
        args.output / "local_split.json",
        enforce_protocol_counts=not args.allow_synthetic_counts,
        validate_files=not args.skip_image_validation,
    )
    loaders = make_loaders(
        args.data_root,
        splits,
        config,
        seed=args.seed,
        batch_size=batch,
        num_workers=num_workers,
        pin_memory=True,
    )

    model = build_model(
        channels=channels,
        dropout=model_cfg["dropout"],
        in_channels=config["dataset"]["channels"],
        num_classes=2,
        kernel_size=model_cfg["conv_kernel_size"],
    )
    arch_summary = summarize_architecture(model, input_size=config["dataset"]["input_size"])
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=model_cfg["weight_decay"])
    counts = summary["train"]["class_counts"]
    class_weights = [len(splits["train"]) / (2.0 * counts[label]) for label in (0, 1)]
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    amp = bool(settings["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    max_epochs = int(args.max_epochs if args.max_epochs is not None else (
        config.get("pilot", {}).get("epochs", 2) if args.pilot else settings["max_epochs"]
    ))

    metadata = {
        "model": "model_a",
        "trial": args.trial,
        "depth": len(channels),
        "channels": channels,
        "dropout": float(model_cfg["dropout"]),
        "kernel_size": int(model_cfg["conv_kernel_size"]),
        "lr": lr,
        "weight_decay": float(model_cfg["weight_decay"]),
        "optimizer": settings["optimizer"],
        "scheduler": settings["scheduler"],
        "seed": int(args.seed),
        "pilot": bool(args.pilot),
        "synthetic_test": bool(args.allow_synthetic_counts),
        "batch_size": batch,
        "max_epochs": max_epochs,
        "early_stopping_patience": int(settings["early_stopping_patience"]),
        "early_stopping_min_delta": float(settings["early_stopping_min_delta"]),
        "amp": amp,
        "image_size": int(config["dataset"]["input_size"]),
        "class_weights_train_only": {"0": class_weights[0], "1": class_weights[1]},
        "manifest_sha256": split_hash,
        "thyroidxl_revision": read_dataset_revision(args.data_root),
        "git_sha": current_git_sha(),
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device),
        "frozen_blocks": [],
        "trainable_parameters": arch_summary["trainable_parameters"],
        "total_parameters": arch_summary["total_parameters"],
        "architecture_summary": arch_summary,
        "split_summary": summary,
    }
    save_json(args.output / "run.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)

    best_rank = (-float("inf"), -float("inf"))
    significant_best = -float("inf")
    stale_epochs = 0
    history = []
    best_epoch = 0

    for epoch in range(1, max_epochs + 1):
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        model.train()
        train_metrics = run_epoch(model, loaders["train"], criterion, device, amp, optimizer, scaler)
        model.eval()
        with torch.no_grad():
            val_metrics = run_epoch(model, loaders["validation"], criterion, device, amp)

        row = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "seconds": round(time.perf_counter() - start, 2),
            "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1),
            "peak_cuda_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 1024**2, 1),
        }
        history.append(row)
        save_json(args.output / "history.json", history)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        # Seçim kuralı: en yüksek val Macro-F1, eşitlikte en düşük val loss, sonra en erken epoch (strict >).
        rank = (val_metrics["macro_f1"], -val_metrics["loss"])
        if rank > best_rank:
            best_rank = rank
            best_epoch = epoch
            checkpoint = {
                **metadata,
                "epoch": epoch,
                "validation_metrics": val_metrics,
                "state_dict": model.state_dict(),
            }
            temporary = args.output / "best.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(args.output / "best.pt")

        score = val_metrics["macro_f1"]
        if score - significant_best >= settings["early_stopping_min_delta"]:
            significant_best = score
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= settings["early_stopping_patience"]:
            break

    completion = {
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "total_seconds": round(sum(r["seconds"] for r in history), 2),
        "peak_cuda_allocated_mib": max(r["peak_cuda_allocated_mib"] for r in history),
        "peak_cuda_reserved_mib": max(r["peak_cuda_reserved_mib"] for r in history),
        "best_val_macro_f1": history[best_epoch - 1]["validation"]["macro_f1"],
        "best_val_loss": history[best_epoch - 1]["validation"]["loss"],
    }
    save_json(args.output / "completed.json", completion)
    return completion
