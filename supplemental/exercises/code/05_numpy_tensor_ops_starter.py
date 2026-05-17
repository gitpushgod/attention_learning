import math

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("Install NumPy first: pip install numpy") from exc


Q = np.array(
    [
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)

K = np.array(
    [
        [1.0, 0.0, 0.5],
        [0.0, 1.0, 0.5],
        [1.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)

V = np.array(
    [
        [10.0, 0.0],
        [0.0, 10.0],
        [5.0, 5.0],
    ],
    dtype=np.float32,
)


def stable_softmax(x, axis=-1):
    """Return softmax over one axis using the subtract-max stability trick."""
    raise NotImplementedError("Implement stable_softmax")


def causal_mask(size):
    """Return a boolean lower-triangular causal mask with shape (size, size)."""
    raise NotImplementedError("Implement causal_mask")


def numpy_attention(q, k, v, use_causal_mask=False):
    """Compute scaled dot-product attention with optional causal masking."""
    raise NotImplementedError("Implement numpy_attention")


def main():
    output, weights = numpy_attention(Q, K, V, use_causal_mask=True)

    print("weights shape:", weights.shape)
    print(weights)
    print("\noutput shape:", output.shape)
    print(output)

    assert weights.shape == (Q.shape[0], K.shape[0])
    assert output.shape == (Q.shape[0], V.shape[1])
    assert np.allclose(weights.sum(axis=-1), 1.0)

    expected_scale = math.sqrt(Q.shape[-1])
    print("\nscale:", expected_scale)


if __name__ == "__main__":
    main()
