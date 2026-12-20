
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision.utils import make_grid

from prepare_dataset import train_loader, val_loader, test_loader


# ==========================================
# 1. НАСТРОЙКИ
# ==========================================

DEVICE = torch.device("cpu")

EPOCHS = 5
LEARNING_RATE = 0.001

CLASSES = ["Кошка", "Собака"]

print("Устройство:", DEVICE)


# ==========================================
# 2. СОЗДАНИЕ НЕЙРОННОЙ СЕТИ
# ==========================================

class CatsDogsCNN(nn.Module):

    def __init__(self):
        super(CatsDogsCNN, self).__init__()

        self.features = nn.Sequential(

            # Первый свёрточный блок
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Второй свёрточный блок
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Третий свёрточный блок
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


# Создаём модель
model = CatsDogsCNN().to(DEVICE)

print("\nАрхитектура нейронной сети:")
print(model)

print(
    "\nКоличество параметров:",
    sum(p.numel() for p in model.parameters())
)


# ==========================================
# 3. ФУНКЦИЯ ОШИБКИ И ОПТИМИЗАТОР
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 4. ОБУЧЕНИЕ ОДНОЙ ЭПОХИ
# ==========================================

def train_one_epoch(model, loader):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Обнуляем предыдущие градиенты
        optimizer.zero_grad()

        # Получаем предсказания
        outputs = model(images)

        # Вычисляем ошибку
        loss = criterion(outputs, labels)

        # Вычисляем градиенты
        loss.backward()

        # Обновляем параметры модели
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        # Определяем предсказанный класс
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# ==========================================
# 5. ПРОВЕРКА НА VALIDATION
# ==========================================

def validate(model, loader):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# ==========================================
# 6. ЦИКЛ ОБУЧЕНИЯ
# ==========================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": []
}

best_accuracy = 0.0

print("\nНачинаем обучение...\n")

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader
    )

    val_loss, val_accuracy = validate(
        model,
        val_loader
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(train_accuracy)
    history["val_accuracy"].append(val_accuracy)

    print(f"Эпоха {epoch + 1}/{EPOCHS}")

    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy * 100:.2f}%")

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")

    print("-" * 40)

    # Сохраняем лучшую модель
    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            "best_model.pth"
        )

        print("Сохранена новая лучшая модель!")

print("\nОбучение завершено!")
print(f"Лучшая точность на Validation: {best_accuracy * 100:.2f}%")


# ==========================================
# 7. ЗАГРУЗКА ЛУЧШЕЙ МОДЕЛИ
# ==========================================

model.load_state_dict(
    torch.load("best_model.pth", map_location=DEVICE)
)

model.eval()


# ==========================================
# 8. ФИНАЛЬНАЯ ПРОВЕРКА НА TEST
# ==========================================

test_loss, test_accuracy = validate(
    model,
    test_loader
)


from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

all_predictions = []
all_labels = []

model.eval()

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images.to(DEVICE))

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())


# Матрица ошибок
cm = confusion_matrix(all_labels, all_predictions)

print("\nМатрица ошибок:")
print(cm)


# Подробный отчёт
print("\nОтчёт классификации:")

print(classification_report(
    all_labels,
    all_predictions,
    target_names=CLASSES
))


# Визуализация матрицы ошибок
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASSES,
    yticklabels=CLASSES
)

plt.title("Матрица ошибок")
plt.xlabel("Предсказанный класс")
plt.ylabel("Правильный класс")

plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.show()


print("\nРЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


# ==========================================
# 9. ГРАФИКИ ОБУЧЕНИЯ
# ==========================================

epochs_range = range(1, EPOCHS + 1)

plt.figure(figsize=(12, 5))

# График ошибки
plt.subplot(1, 2, 1)

plt.plot(
    epochs_range,
    history["train_loss"],
    marker="o",
    label="Train Loss"
)

plt.plot(
    epochs_range,
    history["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.title("Изменение ошибки")
plt.xlabel("Эпоха")
plt.ylabel("Loss")
plt.legend()
plt.grid()

# График точности
plt.subplot(1, 2, 2)

plt.plot(
    epochs_range,
    history["train_accuracy"],
    marker="o",
    label="Train Accuracy"
)

plt.plot(
    epochs_range,
    history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.title("Точность модели")
plt.xlabel("Эпоха")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig("training_results.png")
plt.show()


# ==========================================
# 10. ВИЗУАЛИЗАЦИЯ ПРЕДСКАЗАНИЙ
# ==========================================

images, labels = next(iter(test_loader))

images = images[:10]
labels = labels[:10]

with torch.no_grad():

    outputs = model(images.to(DEVICE))

    probabilities = torch.softmax(outputs, dim=1)

    predictions = torch.argmax(probabilities, dim=1)


plt.figure(figsize=(15, 7))

for i in range(len(images)):

    # Возвращаем нормализованное изображение
    image = images[i].permute(1, 2, 0)
    image = image * 0.5 + 0.5
    image = image.clamp(0, 1)

    predicted_class = predictions[i].item()
    actual_class = labels[i].item()

    confidence = probabilities[i][predicted_class].item() * 100

    plt.subplot(2, 5, i + 1)

    plt.imshow(image.numpy())

    plt.title(
        f"Прогноз: {CLASSES[predicted_class]}\n"
        f"Правильно: {CLASSES[actual_class]}\n"
        f"Уверенность: {confidence:.1f}%"
    )

    plt.axis("off")

plt.tight_layout()

plt.savefig("predictions.png")
plt.show()


# ==========================================
# 11. СОХРАНЕНИЕ ИТОГОВ
# ==========================================

print("\nВсе результаты сохранены:")
print("- best_model.pth")
print("- training_results.png")
print("- predictions.png")

print("\nРабота программы завершена!")
