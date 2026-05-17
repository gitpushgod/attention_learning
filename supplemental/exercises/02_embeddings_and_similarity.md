# Exercise 2: Embeddings and Similarity

Use short Python snippets or the starter file for every answer in this exercise.

## Part A: token representations

1. Why is a one-hot representation bad at expressing similarity between words?
2. Why are embeddings better than one-hot vectors for language models?
3. What does it mean for two token embeddings to be "close" in vector space?

## Part B: simple similarity

Suppose:

- `cat = [2, 1]`
- `dog = [2, 0]`
- `pizza = [-1, 2]`

4. Compute `cat · dog`.
5. Compute `cat · pizza`.
6. Which token seems more similar to `cat` under this toy setup?

## Part C: context

7. Why can a fixed embedding for `bank` be insufficient?
8. What changes after attention is applied to a token embedding?
9. Explain the difference between a context-free representation and a context-aware representation.

## Part D: code reasoning

10. If embeddings already represent meaning, why do we still need attention?

## Part E: coding

Use [exercises/code/02_embedding_lookup_starter.py](code/02_embedding_lookup_starter.py).

11. Build the token-to-ID dictionary.
12. Implement the embedding lookup function.
13. Print the embedding for `dog`.
14. Compute the similarity scores for `cat` with `dog` and `pizza` in code.
15. Extend the table with one new token and test your lookup again.

Check your work with [exercises/self_check.md](self_check.md).
