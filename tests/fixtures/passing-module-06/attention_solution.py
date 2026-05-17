from __future__ import annotations

import math


def stable_softmax(row: list[float]) -> list[float]:
    assert row, "softmax row must not be empty"
    shifted = [value - max(row) for value in row]
    exps = [math.exp(value) for value in shifted]
    total = sum(exps)
    assert total > 0
    return [value / total for value in exps]


def causal_mask(size: int) -> list[list[bool]]:
    assert size > 0
    return [[key_pos <= query_pos for key_pos in range(size)] for query_pos in range(size)]


def single_query_attention(
    query: list[float],
    keys: list[list[float]],
    values: list[list[float]],
) -> list[float]:
    assert keys
    assert len(keys) == len(values)
    assert all(len(key) == len(query) for key in keys)
    assert all(len(value) == len(values[0]) for value in values)

    scale = math.sqrt(len(query))
    scores = [sum(q * k for q, k in zip(query, key)) / scale for key in keys]
    weights = stable_softmax(scores)
    output = [0.0 for _ in values[0]]
    for weight, value in zip(weights, values):
        for idx, value_component in enumerate(value):
            output[idx] += weight * value_component
    return output
