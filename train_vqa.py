"""
ViLT VQA Fine-tuning Script
============================
Fine-tunes ViLT-B/32 on VQAv2 for visual question answering.

Model: dandelin/vilt-b32-mlm (pretrained, not task-finetuned)
Task: N-way classification over most common VQAv2 answers (N = len(answer_vocab), typically 100)
GPU: RTX 3060 6GB (batch_size=8, gradient_accumulation=2 -> effective 16)

Key training details from paper:
  - Optimizer: AdamW, lr=1e-4, weight_decay=1e-2
  - LR schedule: linear warmup (10% steps) -> linear decay
  - Epochs: 10 (VQAv2 in paper), we use 5-10 for subset
  - RandAugment: N=2, M=9 (applied during finetuning)

Usage:
  python train_vqa.py                      # full training
  python train_vqa.py --no_randaugment     # ablation: without RandAugment
  python train_vqa.py --epochs 3 --dry_run # quick test
"""

import os
import sys
import json
import argparse
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    ViltProcessor,
    ViltForQuestionAnswering,
    ViltConfig,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
import torch.nn.functional as F
from torch.amp import GradScaler, autocast

# --- Config ---
DATA_DIR = r"C:\Users\NLRY\Desktop\多模态入门\data\vqav2"
IMAGE_DIR = os.path.join(DATA_DIR, "images")
MODEL_ID = "dandelin/vilt-b32-mlm"  # Pretrained, NOT task-finetuned
OUTPUT_DIR = r"C:\Users\NLRY\Desktop\多模态入门\output\vqa_full"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--no_randaugment", action="store_true", help="Disable RandAugment (for ablation)")
    p.add_argument("--dry_run", action="store_true", help="Quick test with 200 samples")
    p.add_argument("--num_workers", type=int, default=2, help="DataLoader workers")
    p.add_argument("--data_dir", type=str, default=None, help="Override DATA_DIR")
    p.add_argument("--image_dir", type=str, default=None, help="Override IMAGE_DIR")
    p.add_argument("--output_dir", type=str, default=None, help="Override OUTPUT_DIR")
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    return p.parse_args()


# ====================================================================
# VQA Dataset
# ====================================================================

class VQADataset(Dataset):
    """
    PyTorch Dataset for VQAv2.

    Each sample:
      - image: PIL Image (COCO image)
      - question: string
      - label: int (answer class index, 0-99)

    ViLT's ViltProcessor handles:
      - Image: resize(384, keep aspect, max 640), normalize(ImageNet stats)
      - Text: tokenize with bert-base-uncased, max 40 tokens
    """

    def __init__(self, jsonl_path, processor, ans2id, image_dir, max_samples=None, use_randaugment=True):
        self.processor = processor
        self.ans2id = ans2id
        self.image_dir = image_dir
        self.use_randaugment = use_randaugment
        self.samples = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                if item["answer"] in ans2id:
                    self.samples.append(item)
                if max_samples and len(self.samples) >= max_samples:
                    break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]

        # Load image
        # COCO 2014 images can be in train2014 or val2014
        img_id = item["image_id"]
        img_path = None
        for split in ["train", "val"]:
            candidate = os.path.join(self.image_dir, f"COCO_{split}2014_{img_id:012d}.jpg")
            if os.path.exists(candidate):
                img_path = candidate
                break

        if img_path is None:
            # Fallback: use any available image
            raise FileNotFoundError(f"Image not found for ID {img_id}")

        image = Image.open(img_path).convert("RGB")

        # RandAugment (applied before ViltProcessor per paper)
        if self.use_randaugment:
            image = apply_randaugment(image, N=2, M=9)

        # Process image + text
        encoding = self.processor(
            image,
            item["question"],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=40,
        )

        # Remove batch dim added by processor
        for k, v in encoding.items():
            encoding[k] = v.squeeze(0)

        # ViltForQuestionAnswering uses BCE loss -> need one-hot labels
        label_id = self.ans2id[item["answer"]]
        one_hot = torch.zeros(len(self.ans2id), dtype=torch.float)
        one_hot[label_id] = 1.0
        encoding["labels"] = one_hot

        return encoding


# ====================================================================
# RandAugment (simplified)
# ====================================================================

def apply_randaugment(image, N=2, M=9):
    """
    Simplified RandAugment for PIL images.
    Paper uses N=2, M=9 during ViLT finetuning.

    Operations (from paper):
      - Identity, AutoContrast, Equalize, Rotate, Solarize,
        Color, Posterize, Contrast, Brightness, Sharpness,
        ShearX, ShearY, TranslateX, TranslateY
    """
    import random
    from PIL import ImageOps, ImageEnhance

    ops = [
        ("AutoContrast", lambda img, m: ImageOps.autocontrast(img)),
        ("Equalize", lambda img, m: ImageOps.equalize(img)),
        ("Rotate", lambda img, m: img.rotate(m * 3, fill=128)),
        ("Solarize", lambda img, m: ImageOps.solarize(img, threshold=255 - m * 20)),
        ("Posterize", lambda img, m: ImageOps.posterize(img, bits=max(1, 8 - m // 2))),
        ("Color", lambda img, m: ImageEnhance.Color(img).enhance(0.1 + m * 0.18)),
        ("Contrast", lambda img, m: ImageEnhance.Contrast(img).enhance(0.1 + m * 0.18)),
        ("Brightness", lambda img, m: ImageEnhance.Brightness(img).enhance(0.1 + m * 0.18)),
        ("Sharpness", lambda img, m: ImageEnhance.Sharpness(img).enhance(0.1 + m * 0.18)),
    ]

    img = image
    for _ in range(N):
        op_name, op_fn = random.choice(ops)
        # M controls intensity, randomly sample magnitude
        magnitude = random.randint(0, min(M, 9))
        try:
            img = op_fn(img, magnitude)
        except Exception:
            pass

    return img


# ====================================================================
# Training
# ====================================================================

def train_epoch(model, dataloader, optimizer, scheduler, scaler, device, args):
    """Train for one epoch. Returns average loss and accuracy."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    optimizer.zero_grad()

    progress = tqdm(dataloader, desc="Training")
    for step, batch in enumerate(progress):
        # Move to GPU
        batch = {k: v.to(device) for k, v in batch.items()}

        # Mixed precision forward pass
        with autocast('cuda'):
            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum

        # Backward with gradient scaling
        scaler.scale(loss).backward()

        # Gradient accumulation
        if (step + 1) % args.grad_accum == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

        # Metrics (labels are one-hot, convert back to int for accuracy)
        total_loss += loss.item() * args.grad_accum
        preds = outputs.logits.argmax(-1)
        labels_int = batch["labels"].argmax(-1)
        correct += (preds == labels_int).sum().item()
        total += labels_int.size(0)

        progress.set_postfix({
            "loss": f"{total_loss/(step+1):.3f}",
            "acc": f"{correct/total:.3f}",
            "lr": f"{scheduler.get_last_lr()[0]:.2e}"
        })

    return total_loss / len(dataloader), correct / total


@torch.no_grad()
def evaluate(model, dataloader, device):
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    for batch in tqdm(dataloader, desc="Evaluating"):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        total_loss += outputs.loss.item()
        preds = outputs.logits.argmax(-1)
        labels_int = batch["labels"].argmax(-1)
        correct += (preds == labels_int).sum().item()
        total += labels_int.size(0)

    return total_loss / len(dataloader), correct / total


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: {vars(args)}")

    # Allow CLI override of paths
    data_dir = args.data_dir or DATA_DIR
    image_dir = args.image_dir or os.path.join(data_dir, "images")
    output_dir = args.output_dir or OUTPUT_DIR

    # --- Load processor and model ---
    print(f"\nLoading ViLT processor and model from {MODEL_ID}...")
    processor = ViltProcessor.from_pretrained(MODEL_ID)

    # Create config for VQA task (N answer classes from vocab)
    vocab = load_answer_vocab(data_dir)
    num_labels = len(vocab["ans2id"])
    config = ViltConfig.from_pretrained(MODEL_ID)
    config.num_labels = num_labels
    config.id2label = {int(i): ans for i, ans in vocab["id2ans"].items()}
    config.label2id = {ans: int(i) for ans, i in vocab["ans2id"].items()}
    print(f"  Answer classes: {num_labels}")

    model = ViltForQuestionAnswering.from_pretrained(
        MODEL_ID,
        config=config,
        ignore_mismatched_sizes=True  # New classification head
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params/1e6:.1f}M total, {trainable/1e6:.1f}M trainable")

    # --- Load data ---
    ans2id = load_answer_vocab(data_dir)["ans2id"]

    max_train = 200 if args.dry_run else None
    max_val = 100 if args.dry_run else None

    train_dataset = VQADataset(
        os.path.join(data_dir, "train_subset.jsonl"),
        processor, ans2id, image_dir, max_samples=max_train,
        use_randaugment=not args.no_randaugment
    )
    val_dataset = VQADataset(
        os.path.join(data_dir, "val_subset.jsonl"),
        processor, ans2id, image_dir, max_samples=max_val,
        use_randaugment=False  # No augmentation for validation
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn
    )

    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val: {len(val_dataset)} samples, {len(val_loader)} batches")

    # --- Optimizer & Scheduler ---
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * args.warmup_ratio)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = GradScaler('cuda')

    print(f"  Total steps: {total_steps}, warmup: {warmup_steps}")

    # --- Training Loop ---
    os.makedirs(output_dir, exist_ok=True)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    best_val_acc = 0
    for epoch in range(args.epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*50}")

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, args
        )
        val_loss, val_acc = evaluate(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"\n  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Save with HuggingFace format
            model.save_pretrained(os.path.join(output_dir, "best_model"))
            processor.save_pretrained(os.path.join(output_dir, "best_model"))
            print(f"  [Saved] Best model (val_acc={best_val_acc:.4f})")

        # Save checkpoint every epoch
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
            "args": vars(args),
        }, os.path.join(output_dir, f"checkpoint_epoch{epoch+1}.pt"))

    # --- Save final results ---
    with open(os.path.join(output_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*50}")
    print(f"Training complete!")
    print(f"  Best val accuracy: {best_val_acc:.4f}")
    print(f"  Model saved to: {output_dir}")
    print(f"{'='*50}")


# ====================================================================
# Helpers
# ====================================================================

def load_answer_vocab(data_dir=DATA_DIR):
    with open(os.path.join(data_dir, "answer_vocab.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def collate_fn(batch):
    """Custom collate: pad pixel_values to max H/W in batch, pad text tokens."""
    # Find max dimensions for pixel_values
    max_h = max(item["pixel_values"].shape[1] for item in batch)
    max_w = max(item["pixel_values"].shape[2] for item in batch)

    padded_pv = []
    pixel_masks = []
    for item in batch:
        pv = item["pixel_values"]  # (3, H, W)
        h, w = pv.shape[1], pv.shape[2]
        # Pad to (3, max_h, max_w) with zeros
        padded = torch.zeros(3, max_h, max_w, dtype=pv.dtype)
        padded[:, :h, :w] = pv
        padded_pv.append(padded)
        # Pixel mask: 1 for real pixels, 0 for padding
        mask = torch.zeros(max_h, max_w, dtype=torch.long)
        mask[:h, :w] = 1
        pixel_masks.append(mask)

    pixel_values = torch.stack(padded_pv)
    pixel_mask = torch.stack(pixel_masks)
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [item["input_ids"] for item in batch], batch_first=True, padding_value=0
    )
    attention_mask = torch.nn.utils.rnn.pad_sequence(
        [item["attention_mask"] for item in batch], batch_first=True, padding_value=0
    )
    labels = torch.stack([item["labels"] for item in batch])
    token_type_ids = torch.nn.utils.rnn.pad_sequence(
        [item["token_type_ids"] for item in batch], batch_first=True, padding_value=0
    )

    return {
        "pixel_values": pixel_values,
        "pixel_mask": pixel_mask,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "labels": labels,
    }


if __name__ == "__main__":
    main()
