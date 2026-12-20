
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from dataset import get_data_loaders
from model import CatsDogsCNN


# ==========================================
# 1. НАСТРОЙКИ
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

EPOCHS = 12
LEARNING_RATE = 0.001

PATIENCE = 5
MODEL_PATH = BASE_DIR / "best_model_aug.pth"

# Используем GPU, если он доступен, иначе CPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Устройство для обучения:", device)


# ==========================================
# 2. ЗАГРУЗКА ДАННЫХ
# ==========================================

train_loader, val_loader, test_loader = get_data_loaders()


# ==========================================
# 3. СОЗДАНИЕ МОДЕЛИ
# ==========================================

model = CatsDogsCNN().to(device)

# Функция потерь
criterion = nn.CrossEntropyLoss()

# Оптимизатор
optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nМодель:")
print(model)


# ==========================================
# 4. СПИСКИ ДЛЯ СОХРАНЕНИЯ РЕЗУЛЬТАТОВ
# ==========================================

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

best_val_accuracy = 0.0
epochs_without_improvement = 0

# ==========================================
# 5. ОБУЧЕНИЕ МОДЕЛИ
# ==========================================

print("\nНачинаем обучение...\n")

for epoch in range(EPOCHS):

    # ------------------------------
    # Обучение
    # ------------------------------

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Обнуляем градиенты
        optimizer.zero_grad()

        # Прямой проход
        outputs = model(images)

        # Вычисляем ошибку
        loss = criterion(outputs, labels)

        # Обратное распространение ошибки
        loss.backward()

        # Обновляем веса
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        # Получаем предсказанные классы
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / total
    train_accuracy = correct / total * 100

    # ------------------------------
    # Проверка на Validation
    # ------------------------------

    model.eval()

    running_val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_val_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_loss = running_val_loss / val_total
    val_accuracy = val_correct / val_total * 100

    # Сохраняем результаты эпохи
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)

    # Вывод результатов
    print(f"Эпоха {epoch + 1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")
    print("-" * 40)

    # Сохраняем лучшую модель
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("Сохранена новая лучшая модель!")

    else:

        epochs_without_improvement += 1

        print(
            f"Нет улучшения: "
            f"{epochs_without_improvement}/{PATIENCE}"
        )

        if epochs_without_improvement >= PATIENCE:
            print("\nРанняя остановка обучения!")
            break

print("\nОбучение завершено!")
print(f"Лучшая Validation Accuracy: {best_val_accuracy:.2f}%")


# ==========================================
# 6. ПОСТРОЕНИЕ ГРАФИКОВ ОБУЧЕНИЯ
# ==========================================

epochs_range = range(1, len(train_losses) + 1)

plt.figure(figsize=(12, 5))

# График ошибки
plt.subplot(1, 2, 1)

plt.plot(
    epochs_range,
    train_losses,
    marker="o",
    label="Train Loss"
)

plt.plot(
    epochs_range,
    val_losses,
    marker="o",
    label="Validation Loss"
)

plt.title("График ошибки")
plt.xlabel("Эпоха")
plt.ylabel("Loss")
plt.legend()
plt.grid()

# График точности
plt.subplot(1, 2, 2)

plt.plot(
    epochs_range,
    train_accuracies,
    marker="o",
    label="Train Accuracy"
)

plt.plot(
    epochs_range,
    val_accuracies,
    marker="o",
    label="Validation Accuracy"
)

plt.title("График точности")
plt.xlabel("Эпоха")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(BASE_DIR / "training_results.png", dpi=300)

plt.show()


# ==========================================
# 7. ТЕСТИРОВАНИЕ ЛУЧШЕЙ МОДЕЛИ
# ==========================================

print("\nТестирование лучшей модели...")

# Загружаем лучшую сохранённую модель
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model.eval()

all_predictions = []
all_labels = []

test_loss = 0.0
test_total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        test_loss += loss.item() * images.size(0)
        test_total += labels.size(0)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(
            predicted.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

test_loss = test_loss / test_total

test_accuracy = accuracy_score(
    all_labels,
    all_predictions
) * 100

print("\nРЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.2f}%")


# ==========================================
# 8. МЕТРИКИ КЛАССИФИКАЦИИ
# ==========================================

class_names = ["Cat", "Dog"]

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        digits=4
    )
)


# ==========================================
# 9. МАТРИЦА ОШИБОК
# ==========================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print("\nМатрица ошибок:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")

plt.title("Матрица ошибок — модель с аугментацией")
plt.tight_layout()

plt.savefig(
    BASE_DIR / "confusion_matrix.png",
    dpi=300
)

plt.show()


print("\nВсе результаты сохранены в папке SII2!")
print(f"Модель: {MODEL_PATH.name}")
print("График обучения: training_results.png")
print("Матрица ошибок: confusion_matrix.png")
