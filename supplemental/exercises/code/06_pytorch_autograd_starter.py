try:
    import torch
except ImportError as exc:
    raise SystemExit("Install PyTorch first: pip install torch") from exc


def make_data():
    x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    y = torch.tensor([[1.0], [3.0], [5.0], [7.0]])
    return x, y


def main():
    torch.manual_seed(0)

    x, y = make_data()
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    print("initial weight:", model.weight.item())
    print("initial bias:", model.bias.item())

    for step in range(20):
        raise NotImplementedError(
            "Implement zero_grad, forward pass, MSE loss, backward, and optimizer step"
        )

    print("final weight:", model.weight.item())
    print("final bias:", model.bias.item())


if __name__ == "__main__":
    main()
