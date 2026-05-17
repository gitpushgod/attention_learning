# 03.4 Modules and Optimizers

## Purpose

PyTorch modules organize parameters and computation. Optimizers update those
parameters using gradients.

You could write every operation manually, but real models need structure:

- named parameters
- reusable layers
- nested modules
- train/eval modes
- checkpoints
- optimizer parameter groups

`nn.Module` is the organizing unit.

## What a Module Does

A module is a Python object with:

- a `forward` method
- registered parameters
- registered submodules
- buffers when needed
- train/eval mode state

Example:

```python
class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)
```

When assigned as `self.linear`, the layer is registered. Its parameters appear
in:

```python
model.parameters()
model.named_parameters()
model.state_dict()
```

## Common Modules

### `nn.Linear`

Mathematics:

```text
y = x @ W.T + b
```

PyTorch stores weight shape as:

```text
(out_features, in_features)
```

This surprises people because the math is often written with `W` as
`(in_features, out_features)`.

### `nn.Embedding`

An embedding layer is a lookup table.

```text
input_ids: (B, T)
embedding_table: (vocab_size, embedding_dim)
output: (B, T, embedding_dim)
```

The input IDs are integers. Gradients update rows of the embedding table, not the
token IDs.

### `nn.LayerNorm`

LayerNorm normalizes features within each token representation.

For:

```text
x: (B, T, C)
```

LayerNorm usually normalizes over `C`.

It helps stabilize deep networks by keeping activation scale more controlled.

### `nn.Dropout`

Dropout randomly zeros activations during training.

```text
model.train(): dropout active
model.eval(): dropout disabled
```

This is why mode matters.

## Optimizers

Optimizers update parameters using gradients.

Common choices:

- SGD
- Adam
- AdamW

The optimizer does not know your task. It only sees parameters and gradients.

Minimal pattern:

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

## Parameter Groups

Optimizers can use parameter groups:

```python
optimizer = AdamW([
    {"params": decay_params, "weight_decay": 0.1},
    {"params": no_decay_params, "weight_decay": 0.0},
], lr=1e-3)
```

This is useful because not every parameter should receive weight decay. Biases
and normalization parameters are often treated differently.

## State Dicts

Model checkpoints use state dictionaries.

```python
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "step": step,
    "config": config,
}, path)
```

Saving only model weights is enough for inference, but not enough for exact
training resume. Training resume needs optimizer state and schedule state too.

## Good Habits

- keep model config explicit
- print parameter count
- inspect `named_parameters`
- overfit a tiny batch
- separate train and eval modes
- save checkpoints with config
- write shape assertions in forward passes
- log gradient norms

## Common Bugs

- Creating layers inside `forward` instead of `__init__`.
- Forgetting `super().__init__()`.
- Storing submodules in a plain Python list instead of `nn.ModuleList`.
- Passing no parameters to the optimizer.
- Leaving dropout active during evaluation.
- Loading a checkpoint into a mismatched config.
- Forgetting optimizer state when resuming training.

## Practice

1. Build a tiny model with `nn.Embedding` and `nn.Linear`.
2. Print every parameter name and shape.
3. Count trainable parameters.
4. Train for five steps and show that at least one parameter changes.
5. Save and reload a checkpoint.

## Project Checkpoint

Train a tiny character predictor and save a checkpoint containing model state,
optimizer state, step number, and config.
