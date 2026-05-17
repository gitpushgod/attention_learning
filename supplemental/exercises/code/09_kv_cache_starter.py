class KVCache:
    def __init__(self):
        self.layers = {}

    def append(self, layer_index, key, value):
        """Append one timestep of key/value data to a layer cache."""
        raise NotImplementedError("Implement KV cache append")

    def get(self, layer_index):
        return self.layers[layer_index]

    def sequence_length(self, layer_index):
        raise NotImplementedError("Return cached sequence length for one layer")


def main():
    cache = KVCache()

    cache.append(layer_index=0, key=[1.0, 0.0], value=[10.0, 0.0])
    cache.append(layer_index=0, key=[0.0, 1.0], value=[0.0, 10.0])

    keys, values = cache.get(0)
    print("keys:", keys)
    print("values:", values)
    print("sequence length:", cache.sequence_length(0))

    assert cache.sequence_length(0) == 2


if __name__ == "__main__":
    main()
