"""Fine-tune the ViT.

Full run:      python -m src.train
Quick trial:   python -m src.train --limit 512 --epochs 1 --output-dir models/trial
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import PlantVillageDataset
from src.model import BEST_MODEL_DIR, build_model, copy_weights_from, get_device
from src.preprocessing import eval_transform, train_transform


def run_epoch(model, loader, device, optimizer=None, scheduler=None, log_every=50):
    """One pass over the data. Trains if an optimizer is given, else just measures."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen, start = 0.0, 0, 0, time.time()
    with torch.set_grad_enabled(training):
        for step, (images, labels) in enumerate(tqdm(loader, disable=None), 1):
            images, labels = images.to(device), labels.to(device)
            logits = model(pixel_values=images).logits           # forward: guess
            loss = torch.nn.functional.cross_entropy(logits, labels)  # how wrong?
            if training:
                optimizer.zero_grad()
                loss.backward()                                  # who is to blame?
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()                                 # adjust weights
                scheduler.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += len(labels)
            if training and step % log_every == 0:
                print(f"  step {step}/{len(loader)} loss={total_loss / seen:.4f} "
                      f"acc={correct / seen:.4f} {seen / (time.time() - start):.1f} img/s", flush=True)
    return total_loss / seen, correct / seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5, help="learning rate of the pretrained backbone")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="learning rate of the new head")
    parser.add_argument("--freeze-blocks", type=int, default=0, help="0-12 early ViT blocks to keep fixed")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="use only this many images per split (trial runs)")
    parser.add_argument("--init-from", type=Path, help="continue from an earlier saved model")
    parser.add_argument("--cap", type=int, help="max PlantVillage training images per class")
    parser.add_argument("--repeat-indian", type=int, default=1, help="repeat species-only images")
    parser.add_argument("--output-dir", type=Path, default=BEST_MODEL_DIR)
    args = parser.parse_args()

    random.seed(42), np.random.seed(42), torch.manual_seed(42)
    device = get_device()
    train_set = PlantVillageDataset("train", train_transform(), limit=args.limit,
                                    cap=args.cap, repeat_indian=args.repeat_indian)
    val_set = PlantVillageDataset("val", eval_transform(), limit=args.limit)
    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers,
                       persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, **loader_args)

    model = build_model(train_set.classes, args.freeze_blocks).to(device)
    if args.init_from:
        copy_weights_from(model, args.init_from)
    head = list(model.classifier.parameters())
    backbone = [p for p in model.vit.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr},
                                   {"params": head, "lr": args.head_lr}], weight_decay=0.05)
    steps = len(train_loader) * args.epochs
    warmup = max(1, steps // 10)
    # learning rate ramps up briefly, then decays smoothly to zero (cosine)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: s / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))

    print(f"device={device} train={len(train_set)} val={len(val_set)} "
          f"trainable params={sum(p.numel() for p in backbone + head):,}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history, best_loss = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer, scheduler)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        record = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                      val_loss=val_loss, val_accuracy=val_acc, minutes=(time.time() - start) / 60)
        history.append(record)
        print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in record.items()), flush=True)
        if val_loss < best_loss:  # keep only the best model on validation data
            best_loss = val_loss
            model.save_pretrained(args.output_dir)
            print(f"  saved best model to {args.output_dir}", flush=True)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        (args.output_dir / "history.json").write_text(json.dumps({"config": config, "epochs": history}, indent=2))


if __name__ == "__main__":  # required on macOS when using DataLoader workers
    main()
