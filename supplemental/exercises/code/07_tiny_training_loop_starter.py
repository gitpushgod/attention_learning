try:
    import torch
except ImportError as exc:
    raise SystemExit("Install PyTorch first: pip install torch") from exc


TEXT = "hello tiny transformer "


def build_vocab(text):
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def encode(text, stoi):
    return torch.tensor([stoi[ch] for ch in text], dtype=torch.long)


class TinyCharModel(torch.nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, d_model)
        self.output = torch.nn.Linear(d_model, vocab_size)

    def forward(self, input_ids):
        raise NotImplementedError("Implement embedding lookup and output projection")


def generate(model, start_id, steps, itos):
    model.eval()
    ids = [start_id]
    with torch.no_grad():
        for _ in range(steps):
            input_ids = torch.tensor(ids[-1:], dtype=torch.long)
            logits = model(input_ids)
            next_id = int(torch.argmax(logits[-1]))
            ids.append(next_id)
    return "".join(itos[i] for i in ids)


def main():
    torch.manual_seed(0)
    stoi, itos = build_vocab(TEXT)
    ids = encode(TEXT, stoi)

    inputs = ids[:-1]
    targets = ids[1:]

    model = TinyCharModel(vocab_size=len(stoi), d_model=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)

    for step in range(200):
        raise NotImplementedError(
            "Implement forward, cross-entropy loss, backward, and optimizer step"
        )

    print(generate(model, start_id=inputs[0].item(), steps=40, itos=itos))


if __name__ == "__main__":
    main()
