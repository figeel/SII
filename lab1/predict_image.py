
import torch
import torch.nn as nn

import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from torchvision import transforms


# ==========================================
# 1. НАСТРОЙКИ
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best_model.pth"

IMAGE_DIR = BASE_DIR / "my_images"

DEVICE = torch.device("cpu")

IMAGE_SIZE = 96

CLASSES = ["Кошка", "Собака"]


# ==========================================
# 2. АРХИТЕКТУРА НЕЙРОННОЙ СЕТИ
# ==========================================

class CatsDogsCNN(nn.Module):

    def __init__(self):
        super(CatsDogsCNN, self).__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x


# ==========================================
# 3. ЗАГРУЗКА МОДЕЛИ
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Не найдена модель: {MODEL_PATH}"
    )

model = CatsDogsCNN().to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()

print("Модель успешно загружена!")


# ==========================================
# 4. ПОДГОТОВКА ИЗОБРАЖЕНИЯ
# ==========================================

image_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ==========================================
# 5. ФУНКЦИЯ КЛАССИФИКАЦИИ
# ==========================================

def predict_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        print(f"Файл не найден: {image_path}")
        return None

    try:

        # Открываем фотографию
        with Image.open(image_path) as original:
            image = original.convert("RGB")

        # Преобразуем изображение в тензор
        image_tensor = image_transform(image)

        # Добавляем размер пакета
        image_tensor = image_tensor.unsqueeze(0)

        # Получаем предсказание
        with torch.no_grad():

            output = model(image_tensor.to(DEVICE))

            probabilities = torch.softmax(output, dim=1)

            confidence, prediction = torch.max(
                probabilities, dim=1
            )

        predicted_class = prediction.item()

        confidence = confidence.item() * 100

        print("\n" + "=" * 40)

        print("Файл:", image_path.name)

        print("Предсказанный класс:", CLASSES[predicted_class])

        print(f"Уверенность: {confidence:.2f}%")

        print("\nВероятности:")

        for i, class_name in enumerate(CLASSES):

            probability = probabilities[0][i].item() * 100

            print(f"{class_name}: {probability:.2f}%")

        print("=" * 40)

        return {
            "image": image,
            "class": CLASSES[predicted_class],
            "confidence": confidence,
            "probabilities": probabilities[0].tolist()
        }

    except Exception as error:

        print(f"Ошибка обработки {image_path.name}: {error}")

        return None


# ==========================================
# 6. ПОИСК ИЗОБРАЖЕНИЙ
# ==========================================

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Создай папку с фотографиями: {IMAGE_DIR}"
    )

image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

image_files = [
    path for path in IMAGE_DIR.iterdir()
    if path.is_file() and path.suffix.lower() in image_extensions
]

if not image_files:
    raise ValueError(
        "В папке my_images нет изображений!"
    )


# ==========================================
# 7. КЛАССИФИКАЦИЯ ВСЕХ ФОТОГРАФИЙ
# ==========================================

results = []

for image_path in image_files:

    result = predict_image(image_path)

    if result is not None:
        results.append(result)


# ==========================================
# 8. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ
# ==========================================

if results:

    columns = 3

    rows = (len(results) + columns - 1) // columns

    plt.figure(figsize=(15, 5 * rows))

    for i, result in enumerate(results):

        plt.subplot(rows, columns, i + 1)

        plt.imshow(result["image"])

        plt.title(
            f'{result["class"]}\n'
            f'Уверенность: {result["confidence"]:.1f}%'
        )

        plt.axis("off")

    plt.tight_layout()

    plt.savefig(BASE_DIR / "my_predictions.png")

    plt.show()

    print("\nОбработано фотографий:", len(results))

    print("Результаты сохранены в my_predictions.png")

else:

    print("Не удалось обработать ни одной фотографии.")
