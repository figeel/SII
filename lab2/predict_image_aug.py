
from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from model import CatsDogsCNN


# ==========================================
# НАСТРОЙКИ
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

# Папка с фотографиями из первой лабораторной
PHOTOS_DIR = BASE_DIR.parent / "lab1" / "my_images"

# Лучшая модель второй лабораторной
MODEL_PATH = BASE_DIR / "best_model_aug.pth"

# Файл с итоговой картинкой
RESULT_PATH = BASE_DIR / "predictions_result.png"

IMAGE_SIZE = 96

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASSES = ["Cat", "Dog"]

SUPPORTED_FORMATS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# ==========================================
# ПОДГОТОВКА ИЗОБРАЖЕНИЙ
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])


# ==========================================
# ЗАГРУЗКА МОДЕЛИ
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Не найдена модель: {MODEL_PATH}"
        )

    model = CatsDogsCNN().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    print("Модель успешно загружена!")

    return model


# ==========================================
# КЛАССИФИКАЦИЯ ФОТОГРАФИИ
# ==========================================

def predict_image(model, image_path):

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted = torch.max(
            probabilities, dim=1
        )

    class_name = CLASSES[predicted.item()]
    confidence = confidence.item() * 100

    return image, class_name, confidence


# ==========================================
# ЗАГРУЗКА ШРИФТА
# ==========================================

def load_font(size):

    font_path = Path("C:/Windows/Fonts/arial.ttf")

    if font_path.exists():
        return ImageFont.truetype(str(font_path), size)

    return ImageFont.load_default()


# ==========================================
# СОЗДАНИЕ ОБЩЕЙ КАРТИНКИ
# ==========================================

def create_result_image(results):

    columns = 3

    cell_width = 300
    cell_height = 340

    rows = (len(results) + columns - 1) // columns

    result_image = Image.new(
        "RGB",
        (columns * cell_width, rows * cell_height + 80),
        "white"
    )

    draw = ImageDraw.Draw(result_image)

    title_font = load_font(28)
    name_font = load_font(17)
    result_font = load_font(22)
    confidence_font = load_font(18)

    draw.text(
        (20, 20),
        "Результаты классификации Cats vs Dogs",
        fill="black",
        font=title_font
    )

    for index, (image, name, class_name, confidence) in enumerate(results):

        column = index % columns
        row = index // columns

        x = column * cell_width
        y = row * cell_height + 80

        # Создаем миниатюру фотографии
        thumbnail = image.copy()
        thumbnail.thumbnail((260, 240))

        image_x = x + (cell_width - thumbnail.width) // 2
        image_y = y + 10

        result_image.paste(
            thumbnail,
            (image_x, image_y)
        )

        # Название файла
        draw.text(
            (x + 15, y + 260),
            name[:30],
            fill="black",
            font=name_font
        )

        # Предсказанный класс
        draw.text(
            (x + 15, y + 285),
            f"Класс: {class_name}",
            fill="darkgreen",
            font=result_font
        )

        # Уверенность модели
        draw.text(
            (x + 15, y + 315),
            f"Уверенность: {confidence:.2f}%",
            fill="black",
            font=confidence_font
        )

    result_image.save(RESULT_PATH)

    print(f"\nКартинка сохранена: {RESULT_PATH}")


# ==========================================
# ГЛАВНАЯ ФУНКЦИЯ
# ==========================================

def main():

    print("Устройство:", DEVICE)
    print("Папка с фотографиями:", PHOTOS_DIR)

    # Проверяем наличие папки
    if not PHOTOS_DIR.exists():
        print("Папка my_images не найдена!")
        return

    # Получаем фотографии
    image_paths = sorted([
        path for path in PHOTOS_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_FORMATS
    ])

    if not image_paths:
        print("В папке my_images нет фотографий!")
        return

    print(f"Найдено фотографий: {len(image_paths)}")

    # Загружаем модель
    model = load_model()

    results = []

    print("\nНачинаем классификацию...\n")

    # Проверяем каждую фотографию
    for image_path in image_paths:

        try:
            image, class_name, confidence = predict_image(
                model,
                image_path
            )

            print(
                f"{image_path.name}: "
                f"{class_name} "
                f"({confidence:.2f}%)"
            )

            results.append((
                image,
                image_path.name,
                class_name,
                confidence
            ))

        except Exception as error:

            print(
                f"Ошибка обработки {image_path.name}: {error}"
            )

    if not results:
        print("Не удалось обработать фотографии.")
        return

    # Создаем итоговую картинку
    create_result_image(results)

    print("\nКлассификация завершена!")
    print(f"Успешно обработано: {len(results)}")


if __name__ == "__main__":
    main()
