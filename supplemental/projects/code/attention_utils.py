import math
from typing import Iterable, List


Vector = List[float]
Matrix = List[Vector]


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def vector_add(a: Vector, b: Vector) -> Vector:
    return [x + y for x, y in zip(a, b)]


def scalar_multiply(scalar: float, vector: Vector) -> Vector:
    return [scalar * x for x in vector]


def weighted_sum(weights: Vector, vectors: Matrix) -> Vector:
    result = [0.0] * len(vectors[0])
    for weight, vector in zip(weights, vectors):
        result = vector_add(result, scalar_multiply(weight, vector))
    return result


def softmax(values: Vector) -> Vector:
    max_value = max(values)
    shifted = [value - max_value for value in values]
    exponentials = [math.exp(value) for value in shifted]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def transpose(matrix: Matrix) -> Matrix:
    return [list(column) for column in zip(*matrix)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    b_t = transpose(b)
    return [[dot(row, column) for column in b_t] for row in a]


def row_softmax(matrix: Matrix) -> Matrix:
    return [softmax(row) for row in matrix]


def apply_causal_mask(scores: Matrix) -> Matrix:
    masked: Matrix = []
    for row_index, row in enumerate(scores):
        masked_row = []
        for column_index, value in enumerate(row):
            if column_index > row_index:
                masked_row.append(-1e9)
            else:
                masked_row.append(value)
        masked.append(masked_row)
    return masked


def add_vectors_rowwise(a: Matrix, b: Matrix) -> Matrix:
    return [vector_add(row_a, row_b) for row_a, row_b in zip(a, b)]


def relu(vector: Vector) -> Vector:
    return [max(0.0, value) for value in vector]


def layer_norm(vector: Vector, eps: float = 1e-5) -> Vector:
    mean = sum(vector) / len(vector)
    variance = sum((value - mean) ** 2 for value in vector) / len(vector)
    denom = math.sqrt(variance + eps)
    return [(value - mean) / denom for value in vector]


def layer_norm_rows(matrix: Matrix) -> Matrix:
    return [layer_norm(row) for row in matrix]


def print_vector(name: str, vector: Vector) -> None:
    rounded = [round(value, 4) for value in vector]
    print(f"{name}: {rounded}")


def print_matrix(name: str, matrix: Matrix, row_labels: Iterable[str] | None = None) -> None:
    print(f"\n{name}")
    labels = list(row_labels) if row_labels is not None else ["" for _ in matrix]
    for label, row in zip(labels, matrix):
        rounded = [round(value, 4) if abs(value) < 1e8 else value for value in row]
        prefix = f"{label:>10} " if label else ""
        print(f"{prefix}{rounded}")

