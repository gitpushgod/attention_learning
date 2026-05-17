# Exercise 7: Pre-Training Data and Objectives

This exercise is about the system around the model.

## Part A: tokenization

1. Why do language models operate on token IDs instead of raw strings?
2. What tradeoff appears when vocabulary size gets larger?
3. What tradeoff appears when vocabulary size gets smaller?
4. Why can tokenization affect multilingual performance?

## Part B: dataset construction

5. What is train/test contamination?
6. Why can duplicate documents make evaluation misleading?
7. Why should preprocessing be deterministic?
8. What metadata would you keep for a training example?

## Part C: next-token objective

9. Given token IDs `[10, 20, 30, 40]`, what are the input tokens and target tokens for next-token prediction?
10. Why does one text sequence create many supervised examples?
11. What does validation loss measure?
12. Why can generated samples improve while validation loss stays noisy?

## Part D: optimization

13. What problem does learning-rate warmup address?
14. Why is gradient clipping useful?
15. What does gradient accumulation simulate?
16. What is the memory cost of AdamW beyond model weights?

## Part E: project planning

17. Design a tiny pre-training run on a local text file.
18. List the commands you would run.
19. List the metrics you would log.
20. List three ways the result could be misleading.

Check [exercises/self_check.md](self_check.md) after finishing.
