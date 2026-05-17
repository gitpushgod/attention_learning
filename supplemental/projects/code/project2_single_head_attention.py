from attention_utils import dot, print_vector, softmax, weighted_sum


QUERY_LABEL = "current token"
MEMORY_LABELS = ["animal", "street", "tired"]

query = [2.0, 1.0]
keys = [
    [2.0, 1.0],
    [1.0, 0.0],
    [0.0, 2.0],
]
values = [
    [10.0, 0.0],
    [0.0, 10.0],
    [5.0, 5.0],
]


def main() -> None:
    print("Single-query attention demo")
    print("---------------------------")
    print_vector(f"{QUERY_LABEL} query", query)

    scores = [dot(query, key) for key in keys]
    for label, score in zip(MEMORY_LABELS, scores):
        print(f"score against {label:>6}: {round(score, 4)}")

    weights = softmax(scores)
    for label, weight in zip(MEMORY_LABELS, weights):
        print(f"weight on       {label:>6}: {round(weight, 4)}")

    output = weighted_sum(weights, values)
    print_vector("attention output", output)

    print("\nTry changing the query and predicting the new weights before rerunning.")


if __name__ == "__main__":
    main()

