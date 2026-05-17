import math
import random


TRUE_REWARD_PROBABILITIES = [0.2, 0.6, 0.8]


def softmax(values):
    max_value = max(values)
    exps = [math.exp(value - max_value) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def sample_action(probabilities):
    r = random.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if r <= cumulative:
            return index
    return len(probabilities) - 1


def pull_bandit(action):
    return 1.0 if random.random() < TRUE_REWARD_PROBABILITIES[action] else 0.0


def update_preferences(preferences, action, reward, baseline, learning_rate):
    raise NotImplementedError("Implement a simple policy-gradient style update")


def main():
    random.seed(0)
    preferences = [0.0, 0.0, 0.0]
    baseline = 0.0
    learning_rate = 0.1

    for step in range(500):
        probabilities = softmax(preferences)
        action = sample_action(probabilities)
        reward = pull_bandit(action)
        baseline = 0.99 * baseline + 0.01 * reward
        preferences = update_preferences(
            preferences, action, reward, baseline, learning_rate
        )

        if step % 100 == 0:
            print(step, "probs:", [round(p, 3) for p in probabilities])

    print("final preferences:", [round(p, 3) for p in preferences])
    print("final probabilities:", [round(p, 3) for p in softmax(preferences)])


if __name__ == "__main__":
    main()
