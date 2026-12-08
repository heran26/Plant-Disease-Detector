"""OPTIONAL: train / fine-tune your own model on a folder of leaf images.

The app works out of the box with a pretrained model, so you only need this
if you want to train on your own data.

Expected folder layout (e.g. the PlantVillage dataset from Kaggle):
    dataset/
        Tomato___Late_blight/      img1.jpg img2.jpg ...
        Tomato___healthy/          ...
        Potato___Early_blight/     ...

Usage:
    python train.py --data dataset --epochs 5
The trained model is saved to ./model and the app uses it automatically.
"""
import argparse
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class LeafDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples, self.processor = samples, processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
        pixels = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        return pixels, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Folder with one sub-folder per class")
    parser.add_argument("--base-model", default="google/mobilenet_v2_1.0_224")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--out", default="model")
    args = parser.parse_args()

    root = Path(args.data)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if len(classes) < 2:
        raise SystemExit(f"Need at least 2 class folders inside {root}")
    samples = [(p, i) for i, c in enumerate(classes) for p in (root / c).rglob("*")
               if p.suffix.lower() in IMAGE_EXTS]
    random.seed(42)
    random.shuffle(samples)
    n_val = max(1, int(len(samples) * args.val_split))
    val_samples, train_samples = samples[:n_val], samples[n_val:]
    print(f"{len(classes)} classes | {len(train_samples)} train | {len(val_samples)} val images")

    id2label = {i: c for i, c in enumerate(classes)}
    processor = AutoImageProcessor.from_pretrained(args.base_model)
    model = AutoModelForImageClassification.from_pretrained(
        args.base_model, num_labels=len(classes), id2label=id2label,
        label2id={c: i for i, c in id2label.items()}, ignore_mismatched_sizes=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    train_dl = DataLoader(LeafDataset(train_samples, processor), batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(LeafDataset(val_samples, processor), batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, (x, y) in enumerate(train_dl, 1):
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(pixel_values=x).logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_dl)} loss {total_loss / step:.4f}")

        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in val_dl:
                preds = model(pixel_values=x.to(device)).logits.argmax(-1).cpu()
                correct += (preds == y).sum().item()
        acc = correct / len(val_samples)
        print(f"Epoch {epoch}: train loss {total_loss / len(train_dl):.4f} | val accuracy {acc:.4f}")
        if acc >= best_acc:
            best_acc = acc
            model.save_pretrained(args.out)
            processor.save_pretrained(args.out)
            print(f"  saved best model to ./{args.out}")

    print(f"Done. Best validation accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
