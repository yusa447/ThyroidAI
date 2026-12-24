import hashlib
import json
import random
import time

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader

from thyroidai.data import prepare_split
from thyroidai.model_b import build_model, training_mode
from thyroidai.transforms import UltrasoundImages


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def make_loaders(root, splits, config, args):
    training = config["training"]
    loaders = {}
    train_size = len(splits["train"])
    batch = args.batch_size or training["batch_size"]
    if batch > train_size:
        raise ValueError("Batch boyutu eğitim örneği sayısından büyük.")
    # Avoid a singleton training batch when BatchNorm is updated.
    drop_last = train_size % batch == 1
    for name, samples in splits.items():
        is_train = name == "train"
        loaders[name] = DataLoader(
            UltrasoundImages(root / "train/images", samples, config["dataset"], is_train),
            shuffle=is_train,
            batch_size=batch,
            num_workers=training["num_workers"],
            generator=torch.Generator().manual_seed(args.seed),
            pin_memory=True,
            drop_last=is_train and drop_last,
        )
    return loaders, batch


def run_epoch(model, loader, criterion, device, amp, optimizer=None, scaler=None):
    total_loss = 0.0
    total_weight = 0.0
    targets = []
    predictions = []
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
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
        targets.extend(labels.tolist())
        predictions.extend(logits.detach().argmax(dim=1).tolist())

    return {
        "loss": total_loss / total_weight,
        "macro_f1": f1_score(targets, predictions, labels=[0, 1], average="macro", zero_division=0),
        "accuracy": accuracy_score(targets, predictions),
        "precision_malignant": precision_score(targets, predictions, zero_division=0),
        "recall_malignant": recall_score(targets, predictions, zero_division=0),
    }


def load_b1(path, seed, manifest_sha256, batch):
    if path is None:
        return None, None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"scenario": "b1", "pilot": False, "seed": seed, "manifest_sha256": manifest_sha256, "batch_size": batch}
    if any(checkpoint.get(key) != value for key, value in required.items()) or not (path.parent / "completed.json").is_file():
        raise ValueError("B2/B3, aynı seed, batch ve veri ayrımındaki tamamlanmış B1 koşusunu gerektirir.")
    return checkpoint["state_dict"], hashlib.sha256(path.read_bytes()).hexdigest()


def train(args):
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = config["training"]
    model_config = config["model_b"]
    stage = model_config["scenarios"][args.scenario]
    if args.pilot and args.scenario != config["pilot"]["stage"]:
        raise ValueError("İlk pilot B1 ile yapılır.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadı. Colab GPU veya yerel CUDA ortamı gerekli.")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    args.output.mkdir(parents=True, exist_ok=False)
    splits, summary, split_hash = prepare_split(args.data_root, config["dataset"], args.output / "local_split.json")
    loaders, batch = make_loaders(args.data_root, splits, config, args)
    from_b1, b1_hash = load_b1(args.b1_checkpoint, args.seed, split_hash, batch)
    model, groups = build_model(model_config, stage, from_b1)
    model.to(device)
    optimizer = torch.optim.AdamW(groups, weight_decay=model_config["weight_decay"])
    counts = summary["train"]["class_counts"]
    weight = torch.tensor([len(splits["train"]) / (2 * counts[label]) for label in (0, 1)], device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    amp = settings["amp"]
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    metadata = {
        "scenario": args.scenario,
        "seed": args.seed,
        "pilot": args.pilot,
        "batch_size": batch,
        "amp": amp,
        "image_size": config["dataset"]["input_size"],
        "stage": stage,
        "initial_weights": model_config["weights"],
        "manifest_sha256": split_hash,
        "b1_checkpoint_sha256": b1_hash,
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "split_summary": summary,
    }
    save_json(args.output / "run.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)

    epochs = config["pilot"]["epochs"] if args.pilot else stage["max_epochs"]
    best_rank = (-float("inf"), -float("inf"))
    significant_best = -float("inf")
    stale_epochs = 0
    history = []
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        training_mode(model, stage)
        training = run_epoch(model, loaders["train"], criterion, device, amp, optimizer, scaler)
        model.eval()
        with torch.no_grad():
            validation = run_epoch(model, loaders["validation"], criterion, device, amp)
        row = {
            "epoch": epoch,
            "train": training,
            "validation": validation,
            "seconds": round(time.perf_counter() - start, 2),
            "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1),
            "peak_cuda_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 1024**2, 1),
        }
        history.append(row)
        save_json(args.output / "history.json", history)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        rank = (validation["macro_f1"], -validation["loss"])
        if rank > best_rank:
            best_rank = rank
            best_epoch = epoch
            checkpoint = {**metadata, "epoch": epoch, "state_dict": model.state_dict()}
            temporary = args.output / "best.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(args.output / "best.pt")

        score = validation["macro_f1"]
        if score - significant_best >= settings["early_stopping_min_delta"]:
            significant_best = score
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= settings["early_stopping_patience"]:
            break

    save_json(args.output / "completed.json", {"best_epoch": best_epoch, "epochs_ran": len(history)})
