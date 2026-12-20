# Лаба 3. Генерация текста

Обучил LSTM на английском тексте [«Алисы в Стране чудес»](https://www.gutenberg.org/ebooks/11). Даёшь начало фразы, а модель дописывает её по одному символу.

Модель уже обучена. Для примера можно запустить

```bash
python main.py --cpu --prompt "Alice was" --length 150 --sentence-end
```

Вместо `Alice was` можно написать своё начало на английском. Для обучения заново — `python main.py --epochs 24 --results my_results`.
