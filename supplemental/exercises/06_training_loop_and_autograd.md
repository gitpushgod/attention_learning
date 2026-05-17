# Exercise 6: Training Loop and Autograd

This exercise connects transformer intuition to trainable models.

## Part A: autograd basics

1. What does `requires_grad=True` mean?
2. What does `loss.backward()` compute?
3. Why should gradients usually be cleared before the next optimizer step?
4. What is the difference between a parameter and an activation?

## Part B: loss functions

5. For language modeling, why do logits have shape `(B, T, V)`?
6. Why do targets have shape `(B, T)`?
7. What does cross-entropy encourage the model to do?
8. Why is decreasing training loss alone not enough evidence of a good model?

## Part C: coding

Use [exercises/code/06_pytorch_autograd_starter.py](code/06_pytorch_autograd_starter.py).

9. Implement the missing forward calculation.
10. Implement the loss.
11. Run one optimizer step.
12. Print the loss before and after training for several steps.
13. Confirm at least one parameter changed.

## Part D: tiny language modeling

Use [exercises/code/07_tiny_training_loop_starter.py](code/07_tiny_training_loop_starter.py).

14. Build input-target pairs by shifting text by one character.
15. Implement a tiny model with an embedding and linear output head.
16. Train long enough to overfit a tiny string.
17. Generate a few characters from a starting prompt.

## Part E: debugging

18. What would you check if loss is `nan`?
19. What would you check if loss does not move?
20. What would you check if training is very slow?

Check [exercises/self_check.md](self_check.md) after finishing.
