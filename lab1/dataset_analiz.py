
import os
import random
import csv
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm


# ==========================================
# 1. НАСТРОЙКИ
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "Dataset" / "PetImages"

CLASSES = ["Cat", "Dog"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

random.seed(42)


# ==========================================
# 2. ПОИСК И ПРОВЕРКА ИЗОБРАЖЕНИЙ
# ==========================================

valid_images = []
corrupted_images = []

print("=== ПРОВЕРКА ИЗОБРАЖЕНИЙ ===")

for class_name in CLASSES:

    class_dir = DATASET_DIR / class_name

    files = [
        file for file in class_dir.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    print(f"\nПроверяем класс: {class_name}")

    for file in tqdm(files):

        try:
            # Проверяем целостность изображения
            with Image.open(file) as img:
                img.verify()

            # Повторно открываем для получения размеров
            with Image.open(file) as img:
                width, height = img.size

            valid_images.append({
                "path": str(file),
                "label": class_name,
                "width": width,
                "height": height
            })

        except Exception:
            corrupted_images.append(str(file))


# ==========================================
# 3. ВЫВОД РЕЗУЛЬТАТОВ
# ==========================================

cat_count = sum(
    1 for img in valid_images if img["label"] == "Cat"
)

dog_count = sum(
    1 for img in valid_images if img["label"] == "Dog"
)

print("\n=== РЕЗУЛЬТАТЫ ПРОВЕРКИ ===")

print("Всего исправных изображений:", len(valid_images))
print("Кошек:", cat_count)
print("Собак:", dog_count)
print("Поврежденных изображений:", len(corrupted_images))


# ==========================================
# 4. СОХРАНЕНИЕ ИНФОРМАЦИИ
# ==========================================

# Сохраняем информацию об исправных изображениях
with open(
    BASE_DIR / "dataset_info.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["path", "label", "width", "height"]
    )

    writer.writeheader()
    writer.writerows(valid_images)


# Сохраняем список поврежденных файлов
with open(
    BASE_DIR / "corrupted_images.txt",
    "w",
    encoding="utf-8"
) as file:

    for image_path in corrupted_images:
        file.write(image_path + "\n")


# ==========================================
# 5. ВИЗУАЛИЗАЦИЯ ПРИМЕРОВ
# ==========================================

fig, axes = plt.subplots(2, 5, figsize=(15, 7))

for row, class_name in enumerate(CLASSES):

    class_images = [
        img for img in valid_images
        if img["label"] == class_name
    ]

    samples = random.sample(
        class_images,
        min(5, len(class_images))
    )

    for col, image_data in enumerate(samples):

        img = Image.open(image_data["path"]).convert("RGB")

        axes[row, col].imshow(img)
        axes[row, col].set_title(class_name)
        axes[row, col].axis("off")

plt.suptitle("Примеры изображений из датасета Cats vs Dogs")
plt.tight_layout()
plt.savefig(BASE_DIR / "sample_images.png")
plt.show()


# ==========================================
# 6. РАСПРЕДЕЛЕНИЕ КЛАССОВ
# ==========================================

class_counts = Counter(
    img["label"] for img in valid_images
)

plt.figure(figsize=(8, 5))

plt.bar(
    class_counts.keys(),
    class_counts.values()
)

plt.title("Распределение изображений по классам")
plt.xlabel("Класс")
plt.ylabel("Количество изображений")

plt.savefig(BASE_DIR / "class_distribution.png")
plt.show()


# ==========================================
# 7. АНАЛИЗ РАЗМЕРОВ ИЗОБРАЖЕНИЙ
# ==========================================

sizes = Counter(
    (img["width"], img["height"])
    for img in valid_images
)

print("\n=== ПОПУЛЯРНЫЕ РАЗМЕРЫ ИЗОБРАЖЕНИЙ ===")

for size, count in sizes.most_common(10):
    print(f"{size[0]}x{size[1]}: {count} изображений")


print("\n=== АНАЛИЗ ЗАВЕРШЕН ===")
