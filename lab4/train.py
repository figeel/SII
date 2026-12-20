"""Train and evaluate a small U-Net on Oxford-IIIT Pet."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import functional as F


CLASSES = ("pet", "background", "boundary")


def conv_block(in_channels, out_channels):
    layers = []
    for channels in (in_channels, out_channels):
        layers.extend([
            nn.Conv2d(channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ])
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = conv_block(3, 16)
        self.enc2 = conv_block(16, 32)
        self.center = conv_block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = conv_block(32, 16)
        self.classifier = nn.Conv2d(16, len(CLASSES), 1)

    def forward(self, image):
        first = self.enc1(image)
        second = self.enc2(self.pool(first))
        center = self.center(self.pool(second))
        decoded = self.dec2(torch.cat((self.up2(center), second), dim=1))
        decoded = self.dec1(torch.cat((self.up1(decoded), first), dim=1))
        return self.classifier(decoded)


class Transform:
    def __init__(self, size, augment=False):
        self.size = (size, size)
        self.augment = augment

    def __call__(self, image, mask):
        image = image.resize(self.size, Image.Resampling.BILINEAR)
        mask = mask.resize(self.size, Image.Resampling.NEAREST)
        if self.augment and torch.rand(()).item() < 0.5:
            image, mask = F.hflip(image), F.hflip(mask)
        return F.to_tensor(image), F.pil_to_tensor(mask).squeeze(0).long() - 1


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    count = 0
    n_classes = len(CLASSES)
    confusion = torch.zeros(n_classes, n_classes, dtype=torch.long, device=device)
    with torch.set_grad_enabled(training):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = criterion(logits, masks)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            predicted = logits.detach().argmax(dim=1)
            encoded = masks * n_classes + predicted
            confusion += torch.bincount(
                encoded.flatten(), minlength=n_classes ** 2
            ).reshape(n_classes, n_classes)
            loss_sum += loss.item() * len(images)
            count += len(images)

    confusion = confusion.cpu().double()
    intersection = confusion.diag()
    totals = confusion.sum(0) + confusion.sum(1)
    present = totals > 0
    iou = intersection[present] / (totals - intersection)[present]
    dice = 2 * intersection[present] / totals[present]
    return {
        "loss": loss_sum / count,
        "accuracy": (intersection.sum() / confusion.sum()).item(),
        "miou": iou.mean().item(),
        "mean_dice": dice.mean().item(),
        "iou_by_class": dict(zip(
            (name for name, valid in zip(CLASSES, present) if valid), iou.tolist()
        )),
    }


@torch.inference_mode()
def save_examples(model, dataset, device, output):
    count = min(5, len(dataset))
    fig, axes = plt.subplots(count, 3, figsize=(8, 2.5 * count), squeeze=False)
    for row, index in enumerate(torch.linspace(0, len(dataset) - 1, count).long().tolist()):
        image, mask = dataset[index]
        prediction = model(image.unsqueeze(0).to(device)).argmax(1)[0].cpu()
        for axis, item, title in zip(
            axes[row], (image.permute(1, 2, 0), mask, prediction),
            ("Изображение", "Разметка", "Предсказание"),
        ):
            axis.imshow(item, cmap="viridis", vmin=0, vmax=2)
            axis.set_title(title)
            axis.axis("off")
    fig.text(0.5, 0.01, "Фиолетовый — животное, бирюзовый — фон, жёлтый — граница",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output, dpi=140)
    plt.close(fig)


def save_curves(history, output):
    epochs = range(1, len(history) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for axis, metric, label in zip(axes, ("loss", "miou"), ("Cross-entropy", "mIoU")):
        for split, name in (("train", "Обучение"), ("val", "Валидация")):
            axis.plot(epochs, [entry[split][metric] for entry in history],
                      marker="o", label=name)
        axis.set(xlabel="Эпоха", ylabel=label)
        axis.set_xticks(list(epochs))
        axis.legend()
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="1 epoch on reduced splits")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.size < 8 or args.size % 4:
        parser.error("Use positive epochs and batch size, and a size >= 8 divisible by 4.")

    torch.manual_seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    generator = torch.Generator().manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    train_data = OxfordIIITPet(args.data, "trainval", "segmentation",
                              transforms=Transform(args.size, augment=True), download=True)
    val_data = OxfordIIITPet(args.data, "trainval", "segmentation",
                            transforms=Transform(args.size))
    test_data = OxfordIIITPet(args.data, "test", "segmentation",
                             transforms=Transform(args.size))
    indices = torch.randperm(len(train_data), generator=generator).tolist()
    split = len(indices) * 4 // 5
    train_indices, val_indices = indices[:split], indices[split:]
    if args.quick:
        args.epochs = 1
        train_indices, val_indices = train_indices[:64], val_indices[:24]
        test_indices = torch.randperm(len(test_data), generator=generator)[:24].tolist()
        test_data = Subset(test_data, test_indices)
    train_set = Subset(train_data, train_indices)
    val_set = Subset(val_data, val_indices)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, args.batch_size)
    test_loader = DataLoader(test_data, args.batch_size)
    sizes = dict(train=len(train_set), val=len(val_set), test=len(test_data))
    print(f"Device: {device}. Samples: {sizes}", flush=True)

    model = UNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = -1.0
    history = []
    checkpoint = args.output / "model.pt"
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, train_loader, device, criterion, optimizer)
        val = run_epoch(model, val_loader, device, criterion)
        history.append(dict(epoch=epoch, train=train, val=val))
        print(f"Epoch {epoch}/{args.epochs} | train loss={train['loss']:.4f} | "
              f"val loss={val['loss']:.4f} | val mIoU={val['miou']:.4f}", flush=True)
        if val["miou"] > best:
            best = val["miou"]
            best_epoch = epoch
            torch.save({"weights": model.state_dict(), "size": args.size}, checkpoint)

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["weights"])
    test = run_epoch(model, test_loader, device, criterion)
    report = dict(quick=args.quick, seed=args.seed, size=args.size, device=str(device),
                  samples=sizes, best_epoch=best_epoch, history=history, test=test)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_curves(history, args.output / "curves.png")
    save_examples(model, test_data, device, args.output / "predictions.png")
    print(json.dumps(test, indent=2), flush=True)


if __name__ == "__main__":
    main()
