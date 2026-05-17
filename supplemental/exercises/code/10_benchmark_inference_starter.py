import statistics
import time


def simulated_prefill(prompt_tokens):
    total = 0
    for token in prompt_tokens:
        total += token * token
    return total


def simulated_decode_step(state):
    return (state * 1664525 + 1013904223) % (2**32)


def generate(prompt_tokens, new_tokens):
    state = simulated_prefill(prompt_tokens)
    outputs = []
    for _ in range(new_tokens):
        state = simulated_decode_step(state)
        outputs.append(state % 100)
    return outputs


def benchmark(fn, warmup=5, runs=20):
    raise NotImplementedError("Implement warmup, repeated timing, and summary stats")


def main():
    prompt = list(range(512))
    new_tokens = 64

    stats = benchmark(lambda: generate(prompt, new_tokens))
    print(stats)


if __name__ == "__main__":
    main()
