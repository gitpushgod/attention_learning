# Module 8 Exercises

Show reasoning, not just answers. For each written answer, include one concrete
example and one failure case.

## Fine-Tuning

1. Explain the difference between pre-training, supervised fine-tuning, and
   preference optimization.
2. Build five toy prompt-response examples for an instruction-tuned assistant.
3. For each example, mark which response tokens should contribute to loss and
   which prompt/template tokens should be masked.
4. Explain how a bad chat template can make a good dataset train poorly.
5. Write one validation prompt that tests format following, one that tests
   factuality, and one that tests refusal behavior.
6. Explain why validation data should match intended deployment use.

## LoRA and PEFT

1. Explain LoRA in words.
2. For a base linear layer `W: (1024, 4096)`, compute the parameter count for
   full fine-tuning.
3. For LoRA rank `r = 8`, compute the parameter count for matrices:

```text
A: (1024, 8)
B: (8, 4096)
```

4. Compare the full fine-tuning parameter count to the LoRA parameter count.
5. Explain what "low rank" means geometrically.
6. Explain why QLoRA can reduce memory while still training adapters.
7. List three quality risks of PEFT compared with full fine-tuning.

## Preference Data

1. Write five prompt/chosen/rejected triples.
2. For each triple, write the criterion:

```text
helpfulness
factuality
harmlessness
concision
tool-use correctness
```

3. Write one pair that specifically fights verbosity bias.
4. Write one pair that rejects a fluent but false answer.
5. Write one pair that teaches calibrated uncertainty.
6. Explain why the chosen answer is not necessarily perfect.
7. Identify where annotator bias could enter your dataset.

## Reward Models

1. Define a toy reward model using three hand-written features.
2. For one pair, compute:

```text
r_chosen
r_rejected
margin = r_chosen - r_rejected
P(chosen wins) = sigmoid(margin)
loss = -log(sigmoid(margin))
```

3. Compute the loss for margins `3`, `0`, and `-3`.
4. Explain why pairwise accuracy alone is not enough to trust a reward model.
5. Design one held-out evaluation for length bias.
6. Design one adversarial example that should receive low reward.

## RL Foundations

1. Implement a two-action bandit.
2. Track action counts, average reward, and regret.
3. Add epsilon-greedy exploration.
4. Add a softmax policy over action logits.
5. Explain exploration vs exploitation.
6. Explain the difference between reward, return, value, and advantage.
7. Write the REINFORCE-style intuition:

```text
increase log probability of actions with positive advantage
decrease log probability of actions with negative advantage
```

8. Map bandit terms to language-model response optimization.

## RLHF and Direct Preference Optimization

1. Draw the RLHF pipeline:

```text
SFT model -> preference data -> reward model -> policy optimization
```

2. Explain why RLHF often uses a reference model or KL penalty.
3. Explain what can happen if reward is optimized without a drift constraint.
4. Explain DPO at a high level without using equations.
5. Compare reward-model RLHF and DPO in terms of implementation complexity.
6. Explain one risk that both methods still share.

## Alignment Failure Modes

1. Explain reward hacking with an example.
2. Explain sycophancy with an example.
3. Explain how a model could exploit a reward for "long helpful answers."
4. Explain policy drift in plain language.
5. Design a red-team prompt for unsafe tool use.
6. Design a held-out preference set for factuality.
7. Write a short incident report for a toy model that learned the wrong shortcut.

## Reading Notes

Choose two papers from the Module 8 research trail. For each:

1. State the problem the paper addresses.
2. State the training signal it uses.
3. State the main engineering idea.
4. State one limitation or risk.
5. Write one question you would ask before using the method in production.
