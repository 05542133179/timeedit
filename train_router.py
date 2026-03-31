#!/usr/bin/env python3
"""
DeBERTa Multiple-Choice 路由器训练脚本 (Manual Training Loop)

用法:
    CUDA_VISIBLE_DEVICES=1 python train_router.py
    CUDA_VISIBLE_DEVICES=1 python train_router.py --epochs 5 --lr 2e-5
"""
import os
import json
import time
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from transformers import AutoTokenizer, AutoModelForMultipleChoice


# ============================================================
# Dataset
# ============================================================
class RouterMCDataset(Dataset):
    """Multiple-Choice 数据集 for DeBERTa"""

    def __init__(self, data_path, tokenizer, max_length=128, max_candidates=14):
        with open(data_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_candidates = max_candidates

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        question = sample["question"]
        candidates = list(sample["candidates"])
        label = sample["label"]

        # Pad/truncate candidates to max_candidates
        n = len(candidates)
        if n < self.max_candidates:
            candidates = candidates + ["[PAD]"] * (self.max_candidates - n)
        elif n > self.max_candidates:
            if label < self.max_candidates:
                candidates = candidates[:self.max_candidates]
            else:
                candidates[self.max_candidates - 1] = candidates[label]
                label = self.max_candidates - 1
                candidates = candidates[:self.max_candidates]

        # Tokenize: question [SEP] candidate for each choice
        encodings = self.tokenizer(
            [question] * len(candidates),
            candidates,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
            "token_type_ids": encodings.get("token_type_ids",
                                             torch.zeros_like(encodings["input_ids"])),
            "labels": torch.tensor(label, dtype=torch.long),
        }


# ============================================================
# Training Loop
# ============================================================
def train_one_epoch(model, dataloader, optimizer, scheduler, scaler, device,
                    epoch, grad_accum=1, log_interval=100):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    t0 = time.time()
    optimizer.zero_grad()

    for step, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["labels"].to(device)

        with autocast():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
            )
            # DataParallel returns a vector of losses (one per GPU)
            loss = outputs.loss.mean() / grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(dataloader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum
        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (step + 1) % log_interval == 0:
            elapsed = time.time() - t0
            avg_loss = total_loss / (step + 1)
            acc = correct / total * 100
            eta = elapsed / (step + 1) * (len(dataloader) - step - 1)
            print(f"  [Epoch {epoch}] Step {step+1}/{len(dataloader)} | "
                  f"Loss: {avg_loss:.4f} | Acc: {acc:.1f}% | "
                  f"ETA: {eta:.0f}s", flush=True)

    avg_loss = total_loss / len(dataloader)
    acc = correct / total * 100
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels = batch["labels"].to(device)

        with autocast():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
            )
            loss = outputs.loss.mean()

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    acc = correct / total * 100
    return avg_loss, acc


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Train DeBERTa router")
    parser.add_argument("--model_name", default="models/deberta-v3-base")
    parser.add_argument("--train_data", default="train/router_mc_train.json")
    parser.add_argument("--val_data", default="train/router_mc_val.json")
    parser.add_argument("--output_dir", default="router_model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4,
                        help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--max_candidates", type=int, default=14)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("DeBERTa Router Training")
    print("=" * 60)
    print(f"Model: {args.model_name}")
    n_gpus = torch.cuda.device_count()
    print(f"Device: {device} ({n_gpus} GPUs)")
    print(f"Epochs: {args.epochs}, LR: {args.lr}")
    print(f"Batch: {args.batch_size} x {args.grad_accum} accum = {args.batch_size * args.grad_accum} effective")
    if n_gpus > 1:
        print(f"  -> Total per-step batch size = {args.batch_size * n_gpus} (Distributed across {n_gpus} GPUs)")
    
    print(f"Max length: {args.max_length}, Max candidates: {args.max_candidates}")

    # Load tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForMultipleChoice.from_pretrained(args.model_name)
    model = model.to(device)

    # Multi-GPU support
    if n_gpus > 1:
        model = torch.nn.DataParallel(model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    # Load datasets
    print(f"\nLoading datasets...")
    train_dataset = RouterMCDataset(
        args.train_data, tokenizer,
        max_length=args.max_length,
        max_candidates=args.max_candidates,
    )
    val_dataset = RouterMCDataset(
        args.val_data, tokenizer,
        max_length=args.max_length,
        max_candidates=args.max_candidates,
    )
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # Optimizer with weight decay
    no_decay = ["bias", "LayerNorm.weight"]
    param_groups = [
        {"params": [p for n, p in model.named_parameters()
                     if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                     if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    # Linear warmup scheduler
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler()

    os.makedirs(args.output_dir, exist_ok=True)
    best_val_acc = 0.0
    best_dir = os.path.join(args.output_dir, "best")

    print(f"\nTotal steps: {total_steps}, Warmup: {warmup_steps}")
    print(f"Starting training...\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, epoch,
            grad_accum=args.grad_accum,
        )

        val_loss, val_acc = evaluate(model, val_loader, device)
        elapsed = time.time() - t0

        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs} ({elapsed:.0f}s)")
        print(f"  Train: loss={train_loss:.4f}, acc={train_acc:.1f}%")
        print(f"  Val:   loss={val_loss:.4f}, acc={val_acc:.1f}%")
        print(f"{'='*60}\n")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(best_dir, exist_ok=True)
            model_to_save = model.module if hasattr(model, "module") else model
            model_to_save.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            print(f"  ★ New best! Saved to {best_dir}")

    # Save final results
    results = {
        "best_val_accuracy": best_val_acc,
        "epochs": args.epochs,
        "config": vars(args),
    }
    with open(os.path.join(args.output_dir, "train_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nTraining complete! Best val accuracy: {best_val_acc:.1f}%")
    print(f"Best model: {best_dir}")


if __name__ == "__main__":
    main()
