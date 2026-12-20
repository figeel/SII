"""Применение обученной U-Net к фотографиям из папки."""
import argparse
from pathlib import Path

from train import UNet, plt

import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.transforms import functional as F


ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
COLORS = ("#440154", "#21918c", "#fde725")
LABELS = ("Животное", "Фон", "Граница")


@torch.inference_mode()
def predict(model, photo, size, device):
    network_input = photo.resize((size, size), Image.Resampling.BILINEAR)
    image = F.to_tensor(network_input).unsqueeze(0).to(device)
    classes = model(image).argmax(dim=1)[0].byte().cpu().numpy()
    return Image.fromarray(classes).resize(photo.size, Image.Resampling.NEAREST)


def save_sheet(samples, path):
    figure, axes = plt.subplots(len(samples), 3, squeeze=False,
                               figsize=(9, 2.4 * len(samples) + 0.5))
    cmap = ListedColormap(COLORS)
    for row, (name, photo, mask) in zip(axes, samples):
        values = np.asarray(mask)
        row[0].imshow(photo)
        row[0].set_title(name, fontsize=9)
        row[1].imshow(values, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        row[2].imshow(photo)
        opacity = np.where(values == 1, 0.0, 0.5)
        row[2].imshow(values, cmap=cmap, vmin=0, vmax=2, alpha=opacity,
                      interpolation="nearest")
        for axis in row:
            axis.axis("off")
    for axis, title in zip(axes[0], ("Фото", "Маска модели", "Наложение")):
        axis.text(0.5, 1.17, title, transform=axis.transAxes, ha="center",
                  va="bottom", fontweight="bold")
    figure.legend(handles=[Patch(color=c, label=l) for c, l in zip(COLORS, LABELS)],
                  loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0.06, 1, 0.98))
    figure.savefig(path, dpi=145)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "images")
    parser.add_argument("--weights", type=Path, default=ROOT / "results" / "model.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "results_demo")
    args = parser.parse_args()
    if not args.images.is_dir():
        parser.error(f"Папка фотографий не найдена: {args.images}")
    files = sorted(p for p in args.images.iterdir()
                   if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        parser.error(f"В папке нет поддерживаемых изображений: {args.images}")
    if not args.weights.is_file():
        parser.error(f"Файл весов не найден: {args.weights}")

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.weights, map_location=device, weights_only=True)
    model = UNet().to(device)
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    size = checkpoint["size"]
    args.output.mkdir(parents=True, exist_ok=True)
    masks_dir = args.output / "masks"
    masks_dir.mkdir(exist_ok=True)
    samples = []
    count = 0
    sheet = 0
    for path in files:
        try:
            with Image.open(path) as opened:
                photo = ImageOps.exif_transpose(opened).convert("RGB")
        except (OSError, UnidentifiedImageError) as error:
            print(f"Пропущен {path.name}: {error}")
            continue

        mask = predict(model, photo, size, device)
        mask.save(masks_dir / f"{path.name}.png")
        count += 1
        photo.thumbnail((800, 800))
        mask = mask.resize(photo.size, Image.Resampling.NEAREST)
        samples.append((path.name, photo, mask))
        if len(samples) == 4:
            sheet += 1
            name = "demo.png" if sheet == 1 else f"demo_{sheet}.png"
            save_sheet(samples, args.output / name)
            samples.clear()

    if not count:
        parser.error("Ни одно изображение не удалось прочитать.")
    if samples:
        name = "demo.png" if sheet == 0 else f"demo_{sheet + 1}.png"
        save_sheet(samples, args.output / name)
    print(f"Обработано: {count}. Устройство: {device}. Вход: {size} × {size}.")
    print(f"Визуализация и PNG-маски с индексами 0, 1, 2: {args.output}")


if __name__ == "__main__":
    main()
