
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR.parent / "lab1" / "Dataset" / "PetImages"

IMAGE_SIZE = 96
BATCH_SIZE = 64
RANDOM_SEED = 42


# Проверка изображений
def is_valid_image(path):

    try:
        with Image.open(path) as img:
            img.verify()

        return True

    except Exception:
        return False


def get_data_loaders():

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Датасет не найден: {DATASET_DIR}"
        )

    # Аугментация обучающих изображений

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(degrees=5),

        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.1
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    # Обработка Validation и Test
    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    # Загружаем изображения
    train_data = datasets.ImageFolder(
        root=str(DATASET_DIR),
        transform=train_transform,
        is_valid_file=is_valid_image
    )

    val_data = datasets.ImageFolder(
        root=str(DATASET_DIR),
        transform=test_transform,
        is_valid_file=is_valid_image
    )

    test_data = datasets.ImageFolder(
        root=str(DATASET_DIR),
        transform=test_transform,
        is_valid_file=is_valid_image
    )

    # Проверяем одинаковое количество изображений
    if not (
        train_data.samples == val_data.samples == test_data.samples
    ):
        raise RuntimeError("Списки изображений не совпадают!")

    total_size = len(train_data)

    train_size = int(total_size * 0.7)
    val_size = int(total_size * 0.15)
    test_size = total_size - train_size - val_size

    # Одинаковое разделение данных
    generator = torch.Generator().manual_seed(RANDOM_SEED)

    indices = torch.randperm(
        total_size,
        generator=generator
    ).tolist()

    train_indices = indices[:train_size]

    val_indices = indices[
        train_size:train_size + val_size
    ]

    test_indices = indices[
        train_size + val_size:
    ]

    train_dataset = Subset(train_data, train_indices)
    val_dataset = Subset(val_data, val_indices)
    test_dataset = Subset(test_data, test_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("Данные успешно загружены!")
    print(f"Всего исправных изображений: {total_size}")
    print(f"Train: {len(train_dataset)}")
    print(f"Validation: {len(val_dataset)}")
    print(f"Test: {len(test_dataset)}")
    print(f"Классы: {train_data.classes}")

    return train_loader, val_loader, test_loader
