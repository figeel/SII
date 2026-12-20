
import pandas as pd
import torch

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split


# Папка проекта
BASE_DIR = Path(__file__).resolve().parent

# Файл с результатами анализа изображений
CSV_PATH = BASE_DIR / "dataset_info.csv"

# Настройки
IMAGE_SIZE = 96
BATCH_SIZE = 64
RANDOM_STATE = 42

# Используем CPU
DEVICE = torch.device("cpu")


# ==========================================
# 1. ЗАГРУЗКА ИНФОРМАЦИИ О ДАТАСЕТЕ
# ==========================================

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Не найден файл {CSV_PATH}. "
        "Сначала запусти dataset_analysis.py"
    )

data = pd.read_csv(CSV_PATH)

# Проверяем наличие нужных столбцов
required_columns = {"path", "label"}

if not required_columns.issubset(data.columns):
    raise ValueError(
        "В dataset_info.csv должны быть столбцы path и label"
    )

# Приводим пути к абсолютному виду
def get_absolute_path(path):
    path = Path(path)

    if path.is_absolute():
        return str(path)

    return str((BASE_DIR / path).resolve())


data["path"] = data["path"].apply(get_absolute_path)

# Убираем строки с отсутствующими файлами
data = data[data["path"].apply(lambda path: Path(path).exists())]

# Преобразуем названия классов в числа
label_mapping = {
    "Cat": 0,
    "Dog": 1
}

data["label"] = data["label"].astype(str).str.strip()

unknown_labels = set(data["label"].unique()) - set(label_mapping)

if unknown_labels:
    raise ValueError(f"Неизвестные классы: {unknown_labels}")

data["label"] = data["label"].map(label_mapping)

print("Всего изображений:", len(data))


# ==========================================
# 2. РАЗДЕЛЕНИЕ НА TRAIN, VALIDATION И TEST
# ==========================================

# Сначала выделяем 15% на тестирование
train_val_data, test_data = train_test_split(
    data,
    test_size=0.15,
    random_state=RANDOM_STATE,
    stratify=data["label"]
)

# Из оставшихся данных выделяем 15% на проверку
train_data, val_data = train_test_split(
    train_val_data,
    test_size=0.15 / 0.85,
    random_state=RANDOM_STATE,
    stratify=train_val_data["label"]
)

# Сохраняем разделение в CSV
train_data.to_csv(BASE_DIR / "train.csv", index=False)
val_data.to_csv(BASE_DIR / "val.csv", index=False)
test_data.to_csv(BASE_DIR / "test.csv", index=False)

print("\nРаспределение данных:")
print(f"Train:      {len(train_data)} изображений")
print(f"Validation: {len(val_data)} изображений")
print(f"Test:       {len(test_data)} изображений")


# ==========================================
# 3. ПОДГОТОВКА ИЗОБРАЖЕНИЙ
# ==========================================

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),

    # Нормализация значений пикселей
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ==========================================
# 4. СОЗДАНИЕ КЛАССА ДАТАСЕТА
# ==========================================

class CatsDogsDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        # Получаем путь к изображению и его класс
        image_path = self.dataframe.iloc[index]["path"]
        label = int(self.dataframe.iloc[index]["label"])

        # Открываем изображение
        with Image.open(image_path) as image:
            image = image.convert("RGB")

        # Применяем преобразования
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


# ==========================================
# 5. СОЗДАНИЕ DATASET
# ==========================================

train_dataset = CatsDogsDataset(
    train_data,
    transform=image_transform
)

val_dataset = CatsDogsDataset(
    val_data,
    transform=image_transform
)

test_dataset = CatsDogsDataset(
    test_data,
    transform=image_transform
)


# ==========================================
# 6. СОЗДАНИЕ DATALOADER
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 7. ПРОВЕРКА РЕЗУЛЬТАТА
# ==========================================

images, labels = next(iter(train_loader))

print("\nПроверка DataLoader:")
print("Размер пакета изображений:", images.shape)
print("Размер пакета меток:", labels.shape)
print("Устройство:", DEVICE)

print("\nПример меток:")
print(labels[:10].tolist())

print("\nПодготовка данных завершена!")
