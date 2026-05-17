TOKENS = ["cat", "dog", "pizza"]
EMBEDDING_TABLE = [
    [2.0, 1.0],
    [2.0, 0.0],
    [-1.0, 2.0],
]


def build_vocab(tokens):
    raise NotImplementedError("Implement build_vocab")


def lookup_embedding(token, vocab, embedding_table):
    raise NotImplementedError("Implement lookup_embedding")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def main():
    vocab = build_vocab(TOKENS)
    cat = lookup_embedding("cat", vocab, EMBEDDING_TABLE)
    dog = lookup_embedding("dog", vocab, EMBEDDING_TABLE)
    pizza = lookup_embedding("pizza", vocab, EMBEDDING_TABLE)

    print("vocab:", vocab)
    print("dog embedding:", dog)
    print("cat_dot_dog:", dot(cat, dog))
    print("cat_dot_pizza:", dot(cat, pizza))


if __name__ == "__main__":
    main()
