"""Train a character language model, or generate text from saved weights."""

import argparse
import math
from pathlib import Path
import re
import sys
import unicodedata

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
CONTEXT = 96
EMBEDDING = 64
HIDDEN = 192
SEED = 42
PUNCTUATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-"})


def normalize(text):
    return unicodedata.normalize("NFC", text).translate(PUNCTUATION).lower()


def read_corpus(path):
    text = path.read_text(encoding="utf-8-sig")
    start = re.search(r"^\*\*\* START OF .*\*\*\*\s*$", text, re.MULTILINE)
    end = re.search(r"^\*\*\* END OF .*\*\*\*\s*$", text, re.MULTILINE)
    if start and end and start.end() < end.start():
        text = text[start.end():end.start()]
    return re.sub(r"\s+", " ", normalize(text)).strip()


def make_loader(text, vocabulary, shuffle):
    ids = torch.tensor([vocabulary.get(character, 0) for character in text])
    stride = CONTEXT // 2 if shuffle else CONTEXT
    windows = ids.unfold(0, CONTEXT + 1, stride)
    return DataLoader(TensorDataset(windows[:, :-1], windows[:, 1:]),
                      batch_size=32, shuffle=shuffle)


class CharacterModel(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, EMBEDDING)
        self.lstm = nn.LSTM(EMBEDDING, HIDDEN, batch_first=True)
        self.output = nn.Linear(HIDDEN, vocabulary_size)

    def forward(self, tokens, state=None):
        features, state = self.lstm(self.embedding(tokens), state)
        return self.output(features), state


def run_epoch(model, loader, device, optimizer=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    token_count = 0
    criterion = nn.CrossEntropyLoss()
    with torch.set_grad_enabled(training):
        for batch, (inputs, targets) in enumerate(loader, 1):
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits, _ = model(inputs)
            loss = criterion(logits.flatten(0, 1), targets.flatten())
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum += loss.item() * targets.numel()
            token_count += targets.numel()
            if batch == max_batches:
                break
    return loss_sum / token_count


@torch.inference_mode()
def generate(model, characters, prompt, device, length=200, temperature=0.65):
    model.eval()
    vocabulary = {character: index for index, character in enumerate(characters)}
    prompt = normalize(prompt)
    ids = [vocabulary.get(character, 0) for character in prompt[-CONTEXT:]]
    if not any(ids):
        raise ValueError("Начало должно содержать хотя бы один символ из обучающего корпуса.")
    logits, state = model(torch.tensor([ids], device=device))
    continuation = []
    for _ in range(length):
        scores = logits[0, -1, 1:] / temperature
        values, indices = scores.topk(min(8, scores.numel()))
        sampled = torch.multinomial(values.softmax(0), 1)
        token = indices[sampled] + 1
        continuation.append(characters[token.item()])
        logits, state = model(token.view(1, 1), state)
    return prompt + "".join(continuation)


def load_model(checkpoint, device):
    data = torch.load(checkpoint, map_location=device, weights_only=True)
    model = CharacterModel(len(data["characters"])).to(device)
    model.load_state_dict(data["weights"])
    return model, data["characters"]


def trim_to_sentence(text, prompt_length):
    last_end = None
    for boundary in re.finditer(r"""[.!?]+["')\]]*(?=\s|$)""", text):
        if boundary.start() >= prompt_length:
            last_end = boundary.end()
    return text[:last_end] if last_end is not None else None


def save_plot(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history) + 1)
    train_losses, val_losses = zip(*history)
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.plot(epochs, train_losses, marker=".", label="Train loss")
    axis.plot(epochs, val_losses, marker=".", label="Validation loss")
    axis.set(xlabel="Epoch", ylabel="Cross-entropy")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def train(args, device):
    text = read_corpus(args.corpus)
    split = int(len(text) * 0.9)
    train_text, val_text = text[:split], text[split:]
    if min(len(train_text), len(val_text)) <= CONTEXT:
        raise ValueError("В корпусе нужно не менее 970 символов после очистки.")
    characters = ["<UNK>"] + sorted(set(train_text))
    if len(characters) < 3:
        raise ValueError("В обучающей части слишком мало разных символов.")
    vocabulary = {character: index for index, character in enumerate(characters)}
    train_loader = make_loader(train_text, vocabulary, shuffle=True)
    val_loader = make_loader(val_text, vocabulary, shuffle=False)
    print(f"Train: {len(train_text):,} | Validation: {len(val_text):,} | "
          f"Словарь: {len(characters)}", flush=True)

    model = CharacterModel(len(characters)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    best = math.inf
    args.results.mkdir(parents=True, exist_ok=True)
    checkpoint = args.results / "model.pt"
    epochs = 1 if args.smoke else args.epochs
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer,
                               max_batches=3 if args.smoke else None)
        val_loss = run_epoch(model, val_loader, device)
        history.append((train_loss, val_loss))
        print(f"Эпоха {epoch:2}/{epochs} | Train loss {train_loss:.4f} | "
              f"Validation loss {val_loss:.4f}", flush=True)
        if val_loss < best:
            best = val_loss
            tmp = checkpoint.with_suffix(".tmp")
            torch.save({"weights": model.state_dict(), "characters": characters,
                        "epoch": epoch, "validation_loss": val_loss}, tmp)
            tmp.replace(checkpoint)

    model, characters = load_model(checkpoint, device)
    prompts = ["alice", "the rabbit", "once upon a time"]
    if not all(set(prompt) <= set(characters) for prompt in prompts):
        prompts = [train_text[index:index + 12] for index in (0, 64, 128)]
    examples = "\n\n".join(
        f"Начало: {prompt}\n{generate(model, characters, prompt, device)}"
        for prompt in prompts
    )
    (args.results / "examples.txt").write_text(examples + "\n", encoding="utf-8")
    (args.results / "metrics.csv").write_text(
        "epoch,train_loss,validation_loss\n" + "".join(
            f"{epoch},{a:.6f},{b:.6f}\n" for epoch, (a, b) in enumerate(history, 1)
        ), encoding="utf-8"
    )
    save_plot(history, args.results / "loss.png")
    print(f"\n{examples}\n\nРезультаты: {args.results}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data" / "corpus.txt")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--smoke", action="store_true", help="Проверка на трёх пакетах")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--prompt", help="Начало текста для генерации")
    parser.add_argument("--length", type=int, default=200)
    parser.add_argument("--sentence-end", action="store_true",
                        help="Завершить вывод на последней границе предложения")
    parser.add_argument("--temperature", type=float, default=0.65)
    args = parser.parse_args()
    args.results = args.results or ROOT / ("smoke_results" if args.smoke else "results")
    if min(args.epochs, args.length) < 1:
        parser.error("--epochs и --length должны быть положительными")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature должна быть конечным положительным числом")
    if args.smoke and args.prompt is not None:
        parser.error("Укажи --results для выбора весов и убери --smoke при генерации")
    if args.sentence_end and args.prompt is None:
        parser.error("--sentence-end требует --prompt")

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Устройство: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}")
    try:
        if args.prompt is None:
            train(args, device)
        else:
            model, characters = load_model(args.results / "model.pt", device)
            generated = generate(model, characters, args.prompt, device,
                                 args.length, args.temperature)
            if args.sentence_end:
                complete = trim_to_sentence(generated, len(normalize(args.prompt)))
                if complete is None:
                    print(
                        "Граница предложения не найдена в пределах --length.",
                        file=sys.stderr,
                    )
                else:
                    generated = complete
            print(generated)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
