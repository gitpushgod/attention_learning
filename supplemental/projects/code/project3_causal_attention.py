from attention_utils import (
    apply_causal_mask,
    matmul,
    print_matrix,
    row_softmax,
    transpose,
)


TOKENS = ["I", "love", "deep", "learning"]

X = [
    [1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0],
    [0.0, 2.0, 1.0],
    [1.0, 2.0, 1.0],
]

W_Q = [
    [1.0, 0.0],
    [0.5, 1.0],
    [0.0, 1.0],
]

W_K = [
    [1.0, 0.5],
    [0.0, 1.0],
    [1.0, 0.0],
]

W_V = [
    [1.0, 0.0],
    [0.0, 1.0],
    [0.5, 0.5],
]


def scale_scores(scores, d_k):
    scale = d_k ** 0.5
    return [[value / scale for value in row] for row in scores]


def main() -> None:
    print("Causal self-attention demo")
    print("--------------------------")
    print_matrix("Input token matrix X", X, TOKENS)

    q = matmul(X, W_Q)
    k = matmul(X, W_K)
    v = matmul(X, W_V)

    print_matrix("Queries Q", q, TOKENS)
    print_matrix("Keys K", k, TOKENS)
    print_matrix("Values V", v, TOKENS)

    raw_scores = matmul(q, transpose(k))
    scaled_scores = scale_scores(raw_scores, len(q[0]))
    masked_scores = apply_causal_mask(scaled_scores)
    attention_weights = row_softmax(masked_scores)
    outputs = matmul(attention_weights, v)

    print_matrix("Scaled score matrix", scaled_scores, TOKENS)
    print_matrix("Masked score matrix", masked_scores, TOKENS)
    print_matrix("Attention weights", attention_weights, TOKENS)
    print_matrix("Attention outputs", outputs, TOKENS)

    print("\nEvery row shows how one token distributes attention over earlier tokens.")


if __name__ == "__main__":
    main()
