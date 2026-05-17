# Exercise 8: RL and RLHF

Start with bandits before language-model alignment.

## Part A: RL vocabulary

1. Define policy, action, reward, return, value, and advantage.
2. Why is reward not the same thing as loss?
3. What is the exploration vs exploitation tradeoff?
4. Why can a reward function be gamed?

## Part B: bandits

Use [exercises/code/08_rl_bandit_policy_gradient_starter.py](code/08_rl_bandit_policy_gradient_starter.py).

5. Implement softmax over action preferences.
6. Sample actions from the policy.
7. Update preferences so rewarded actions become more likely.
8. Plot or print how action probabilities change over time.

## Part C: policy gradients

9. In plain English, what does a policy-gradient update do?
10. Why might high-variance rewards make learning unstable?
11. How does a baseline help?
12. What does an advantage estimate represent?

## Part D: RLHF-style systems

13. What is a reward model?
14. Why is a reference model used in many RLHF-style pipelines?
15. What is policy drift?
16. What is reward hacking?

## Part E: preference data

17. Write two model responses to the same prompt, one preferred and one rejected.
18. Describe what signal a reward model learns from that pair.
19. Explain why preference data quality matters.
20. List two limitations of preference optimization.

Check [exercises/self_check.md](self_check.md) after finishing.
