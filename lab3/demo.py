"""Run an interactive demonstration with the trained character model."""

import sys

import torch

from main import ROOT, SEED, generate, load_model, normalize, trim_to_sentence

MAX_LENGTH = 400


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    try:
        model, characters = load_model(ROOT / "results" / "model.pt", device)
    except OSError as error:
        print(f"Не удалось загрузить модель: {error}", file=sys.stderr)
        return 1

    print("Модель загружена на CPU. Введите начало фразы на английском.")
    print("Для выхода введите /exit или нажмите Ctrl+C.")
    while True:
        try:
            prompt = input("\nНачало фразы: ").strip()
            if prompt.lower() == "/exit":
                break
            if not prompt:
                continue
            generated = generate(model, characters, prompt, device, length=MAX_LENGTH)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        except ValueError as error:
            print(error)
            continue

        complete = trim_to_sentence(generated, len(normalize(prompt)))
        if complete is None:
            print(generated)
            print(f"Граница предложения не найдена в пределах {MAX_LENGTH} новых символов.")
        else:
            print(complete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
