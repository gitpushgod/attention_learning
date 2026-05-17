import math


QUERY = [2.0, 1.0]
KEYS = [
    [2.0, 1.0],
    [1.0, 0.0],
    [0.0, 2.0],
]
VALUES = [
    [10.0, 0.0],
    [0.0, 10.0],
    [5.0, 5.0],
]


def dot(a, b):
    raise NotImplementedError("Implement dot")


def softmax(values):
    raise NotImplementedError("Implement softmax")


def weighted_sum(weights, vectors):
    raise NotImplementedError("Implement weighted_sum")


def single_query_attention(query, keys, values):
    raise NotImplementedError("Implement single_query_attention")


def main():
    output = single_query_attention(QUERY, KEYS, VALUES)
    print("attention output:", output)
    print("expected rough value: [9.3208, 0.6792]")


if __name__ == "__main__":
    main()

