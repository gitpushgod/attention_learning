from attention_utils import (
    add_vectors_rowwise,
    apply_causal_mask,
    layer_norm_rows,
    matmul,
    print_matrix,
    relu,
    row_softmax,
)


TOKENS = ["a", "tiny", "llm", "thinks"]

TOKEN_EMBEDDINGS = [
    [1.0, 0.2, 0.0, 0.5],
    [0.7, 1.0, 0.1, 0.2],
    [0.9, 0.8, 0.4, 0.1],
    [0.3, 0.9, 1.0, 0.4],
]

POSITION_EMBEDDINGS = [
    [0.0, 0.0, 0.0, 0.0],
    [0.1, 0.0, 0.1, 0.0],
    [0.2, 0.0, 0.2, 0.0],
    [0.3, 0.0, 0.3, 0.0],
]

W_Q = [
    [1.0, 0.0, 0.5, 0.0],
    [0.0, 1.0, 0.0, 0.5],
    [0.5, 0.0, 1.0, 0.0],
    [0.0, 0.5, 0.0, 1.0],
]

W_K = [
    [1.0, 0.4, 0.2, 0.0],
    [0.2, 1.0, 0.0, 0.3],
    [0.5, 0.1, 1.0, 0.0],
    [0.0, 0.4, 0.2, 1.0],
]

W_V = [
    [1.0, 0.0, 0.0, 0.3],
    [0.0, 1.0, 0.2, 0.0],
    [0.2, 0.0, 1.0, 0.1],
    [0.1, 0.3, 0.0, 1.0],
]

W1 = [
    [0.6, -0.2, 0.4, 0.0, 0.2],
    [0.1, 0.7, -0.1, 0.3, 0.0],
    [0.4, 0.0, 0.8, -0.2, 0.2],
    [0.0, 0.3, 0.1, 0.9, -0.1],
]

W2 = [
    [0.5, 0.0, 0.3, 0.0],
    [0.0, 0.6, 0.0, 0.2],
    [0.2, 0.0, 0.7, 0.1],
    [0.0, 0.2, 0.0, 0.8],
    [0.1, 0.0, 0.2, 0.0],
]


def transpose(matrix):
    return [list(column) for column in zip(*matrix)]


def scale_scores(scores, d_k):
    scale = d_k ** 0.5
    return [[value / scale for value in row] for row in scores]


def apply_mlp(x):
    hidden = matmul(x, W1)
    activated = [relu(row) for row in hidden]
    return matmul(activated, W2)


def main() -> None:
    print("Tiny transformer block demo")
    print("---------------------------")

    x = add_vectors_rowwise(TOKEN_EMBEDDINGS, POSITION_EMBEDDINGS)
    print_matrix("Input + position", x, TOKENS)

    normed_x = layer_norm_rows(x)
    q = matmul(normed_x, W_Q)
    k = matmul(normed_x, W_K)
    v = matmul(normed_x, W_V)

    scores = matmul(q, transpose(k))
    scaled_scores = scale_scores(scores, len(q[0]))
    masked_scores = apply_causal_mask(scaled_scores)
    weights = row_softmax(masked_scores)
    attention_out = matmul(weights, v)

    x_after_attention = add_vectors_rowwise(x, attention_out)
    normed_after_attention = layer_norm_rows(x_after_attention)
    mlp_out = apply_mlp(normed_after_attention)
    final_output = add_vectors_rowwise(x_after_attention, mlp_out)

    print_matrix("Attention weights", weights, TOKENS)
    print_matrix("After attention residual", x_after_attention, TOKENS)
    print_matrix("MLP output", mlp_out, TOKENS)
    print_matrix("Final block output", final_output, TOKENS)

    print("\nThis is a simplified pre-layer-norm transformer block with one attention head.")


if __name__ == "__main__":
    main()
