TEST_VECTOR_A = [2, 3]
TEST_VECTOR_B = [4, -1]


def vector_add(a, b):
    raise NotImplementedError("Implement vector_add")


def scalar_multiply(scalar, vector):
    raise NotImplementedError("Implement scalar_multiply")


def dot(a, b):
    raise NotImplementedError("Implement dot")


def main():
    print("vector_add:", vector_add(TEST_VECTOR_A, TEST_VECTOR_B))
    print("scalar_multiply:", scalar_multiply(2, [3, -2, 1]))
    print("dot:", dot([1, 2], [3, 4]))


if __name__ == "__main__":
    main()

