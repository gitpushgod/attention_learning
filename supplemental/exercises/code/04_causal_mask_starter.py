import math


RAW_SCORES = [
    [1.7, 1.7, 2.1, 3.2],
    [2.5, 2.1, 2.5, 3.9],
    [2.5, 3.9, 4.9, 6.7],
    [3.9, 4.6, 5.7, 8.1],
]


def apply_causal_mask(scores):
    raise NotImplementedError("Implement apply_causal_mask")


def softmax(row):
    max_value = max(row)
    shifted = [value - max_value for value in row]
    exps = [math.exp(value) for value in shifted]
    total = sum(exps)
    return [value / total for value in exps]


def row_softmax(matrix):
    raise NotImplementedError("Implement row_softmax")


def main():
    masked = apply_causal_mask(RAW_SCORES)
    weights = row_softmax(masked)

    print("masked scores:")
    for row in masked:
        print(row)

    print("\nattention weights:")
    for row in weights:
        print(row)


if __name__ == "__main__":
    main()

