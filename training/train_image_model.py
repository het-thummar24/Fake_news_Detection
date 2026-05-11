"""
Optional EfficientNet/ResNet image training scaffold for Fakeddit/FakeNewsNet media.

Expected folder layout:
datasets/images/train/REAL/*.jpg
datasets/images/train/FAKE/*.jpg
datasets/images/train/MISLEADING/*.jpg
datasets/images/val/REAL/*.jpg
...
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def main():
    parser = argparse.ArgumentParser(description="Train image manipulation/context classifier.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="models/saved")
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    train_ds = datasets.ImageFolder(Path(args.data_dir) / "train", transform=transform)
    val_ds = datasets.ImageFolder(Path(args.data_dir) / "val", transform=transform)
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=2)

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(train_ds.classes))
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                correct += (model(images).argmax(1) == labels).sum().item()
                total += labels.numel()
        acc = correct / max(total, 1)
        print(f"epoch={epoch + 1} val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"state_dict": model.state_dict(), "classes": train_ds.classes},
                output_dir / "image_efficientnet.pt",
            )


if __name__ == "__main__":
    main()
