# Self-Check Notes

These are short checks, not full worked solutions.

## Exercise 1

1. `[6, 2]`
2. `[6, -4, 2]`
3. `[0.6, 0.4]`
4. `11`
5. `-3`
6. `k1` because `q · k1 = 5` and `q · k2 = 2`
7. The first position
8. Roughly equal weights, about one-third each
9. Softmax makes weights positive and normalized so they can form a stable weighted average
10. Query asks what to look for, key describes what a token offers, value is the content blended into the output
11. `vector_add([2, 3], [4, -1])` should produce `[6, 2]`
12. `scalar_multiply(2, [3, -2, 1])` should produce `[6, -4, 2]`
13. `dot([1, 2], [3, 4])` should produce `11`
14. The file output should match your expected numeric answers
15. The goal is correct prediction before execution, not just getting code to run

## Exercise 2

1. One-hot vectors do not encode similarity; all distinct tokens are equally separate
2. Embeddings are dense, learned, and can place related tokens near one another
3. They share similar semantic or syntactic roles under the learned geometry
4. `4`
5. `0`
6. `dog`
7. The same token can mean different things in different contexts
8. It becomes context-aware because other tokens influence its new representation
9. Context-free means independent of the sentence; context-aware means shaped by surrounding tokens
10. Because embeddings give a starting point, but attention decides which other tokens matter now
11. The dictionary should map tokens to stable integer IDs such as `{"cat": 0, "dog": 1, "pizza": 2}`
12. Lookup should return the row corresponding to the token ID
13. The printed embedding for `dog` should be `[2.0, 0.0]`
14. `cat` should still score higher with `dog` than with `pizza`
15. The new token should get a new ID and a retrievable embedding row

## Exercise 3

1. Scores are `5`, `2`, `2`
2. `k1` first, then `k2` and `k3` tied
3. Approximate output:
   - first component: `0.91*10 + 0.045*0 + 0.045*5 = 9.325`
   - second component: `0.91*0 + 0.045*10 + 0.045*5 = 0.675`
   - result: about `[9.325, 0.675]`
4. Because `v1` got almost all the attention mass
5. Its score would also become `5`
6. They should get equal weight relative to each other
7. Language often depends on blended context, not one exact source
8. The `dot` implementation should reproduce the scores `5`, `2`, and `2`
9. `softmax([5, 2, 2])` should be close to `[0.9094, 0.0453, 0.0453]`
10. `weighted_sum` should return a vector close to `[9.3208, 0.6792]`
11. `single_query_attention` should produce the same weighted result
12. Small rounding differences are fine
13. The output should move toward whichever value vector gets the highest new score

## Exercise 4

1. Positions `1`, `2`, and `3`
2. That would leak future information and make training invalid for next-token prediction
3. They are set to a very negative number so their softmax weight becomes nearly zero
4. Different heads can capture different patterns
5. No; head diversity is part of the point
6. `layer norm -> attention -> residual add -> layer norm -> MLP -> residual add`
7. It transforms each token's features after context mixing
8. It preserves useful existing information and stabilizes deep training
9. Your wording can vary, but it should mention context mixing, per-token transformation, and preserved information flow
10. The masked score matrix should keep the lower triangle and block the upper triangle
11. Each row of attention weights should sum to about `1`
12. Masked future positions should have weights of `0` or extremely close to `0`
13. Because a causal model cannot use future information
14. The full project file should show the same masking idea at sequence scale

## Exercise 5

1. `(4, 3)`
2. `(2, 5, 16)`
3. `(B, H, T, T)`
4. Scaling prevents large dot products from making softmax too sharp as head dimension grows
5. The same length-`4` bias is added to each row
6. A common bug is accidentally adding a `(T,)` vector across the wrong axis of a `(B, T, C)` tensor
7. Shape assertions catch wrong assumptions before training hides them
8. `stable_softmax` should subtract the row maximum before exponentiating
9. `numpy_attention` should compute `softmax(q @ k.T / sqrt(d)) @ v`
10. The output shape should match the query sequence length and value width
11. NumPy should match the same data flow as plain Python, but with fewer explicit loops
12. PyTorch tensors should produce the same shape as NumPy arrays
13. `torch.matmul` handles matrix multiplication and batched matrix multiplication
14. GPU tensors should report a `cuda` device when CUDA is available
15. Printed shape, dtype, and device should be part of your debugging habit
16. NumPy makes vectorization and broadcasting easier
17. PyTorch adds autograd, modules, optimizers, and GPU execution
18. Any batch/sequence/head axis mix-up is easier to catch with explicit assertions

## Exercise 6

1. PyTorch should track operations on that tensor for gradient computation
2. It computes gradients of the loss with respect to contributing parameters
3. Otherwise gradients accumulate across steps unintentionally
4. Parameters are learned persistent tensors; activations are intermediate values produced during a forward pass
5. The model predicts a vocabulary distribution at every batch and sequence position
6. Each target is one correct token ID per batch and sequence position
7. Cross-entropy encourages high probability for the correct class
8. Training loss can improve through memorization or leakage
9. The forward pass should map inputs to predictions using differentiable operations
10. The loss should be a scalar
11. A step should call zero grad, forward, loss, backward, optimizer step
12. Loss should generally decrease on a tiny overfit example
13. At least one parameter tensor should differ after optimization
14. Inputs are all characters except the last; targets are all characters except the first
15. A tiny embedding plus linear head is enough to learn local character statistics
16. Overfitting a tiny string is a useful sanity check
17. Generated characters should become less random after training
18. Check learning rate, invalid operations, exploding gradients, and bad targets
19. Check data, loss, optimizer, gradients, and whether parameters are connected to the loss
20. Check device placement, batch size, data loading, and unnecessary Python loops

## Exercise 7

1. Token IDs are stable numerical inputs that can index embedding tables
2. Larger vocabularies can reduce sequence length but increase embedding/output parameter cost
3. Smaller vocabularies can increase sequence length and make long-context work harder
4. Token boundaries and compression differ across languages
5. Train/test contamination means evaluation examples or near-duplicates appear in training
6. Duplicates can make memorization look like generalization
7. Determinism makes bugs and experiments reproducible
8. Useful metadata includes source, license, timestamp, filters, token count, and split
9. Inputs `[10, 20, 30]`, targets `[20, 30, 40]`
10. Every next position creates a prediction target
11. Validation loss estimates next-token performance on held-out data
12. Samples are noisy and qualitative; validation loss is aggregate and can move slowly
13. Warmup avoids unstable large updates early in training
14. Clipping limits extreme gradients
15. It simulates a larger batch by accumulating gradients over multiple smaller batches
16. AdamW stores moment estimates, often adding substantial memory beyond weights and gradients
17. A good plan names corpus, tokenizer, sequence length, model size, optimizer, and evaluation split
18. Commands should cover setup, preprocessing, training, evaluation, and sampling
19. Log train loss, validation loss, tokens/sec, learning rate, gradient norm, memory, and samples
20. Leakage, duplicates, tiny validation sets, and cherry-picked samples can mislead

## Exercise 8

1. The policy chooses actions; rewards score outcomes; return accumulates reward; value estimates future return; advantage compares outcome to expectation
2. Reward comes from the environment or preference signal; loss is the differentiable objective used to update parameters
3. Exploration tries uncertain actions; exploitation uses currently promising actions
4. An optimizer can exploit loopholes in an imperfect reward
5. Softmax should map preferences to positive probabilities summing to one
6. Sampling should choose actions according to the current probabilities
7. Rewarded actions should become more likely over repeated updates
8. The best arm should usually gain probability if rewards are informative
9. Policy gradients increase likelihood of actions that produced better outcomes
10. High variance makes updates noisy and unstable
11. A baseline reduces variance by comparing reward to expectation
12. Advantage estimates how much better or worse an action was than expected
13. A reward model predicts scalar preference or quality scores
14. A reference model helps penalize excessive drift
15. Policy drift means the optimized policy moves too far from the desired base behavior
16. Reward hacking means exploiting the reward without satisfying the real goal
17. The preferred/rejected pair should differ in quality for the same prompt
18. The reward model learns which response features correlate with preference
19. Low-quality preferences train low-quality reward signals
20. Preference methods can inherit annotator bias, reward-model errors, and prompt sensitivity

## Exercise 9

1. Each generated token depends on previous generated tokens
2. Prefill processes the prompt; decode generates one new token step at a time
3. Higher temperature usually increases randomness; lower temperature sharpens the distribution
4. Greedy decoding can be repetitive or miss better longer continuations
5. The cache should store per-layer key/value tensors
6. Appending should concatenate on the sequence axis
7. Cached length should increase by one after each decode step
8. KV cache saves compute but consumes memory proportional to layers, heads, sequence length, and active requests
9. Batching improves hardware utilization
10. Waiting to form a batch can add queueing delay
11. Padding waste is compute spent on fake tokens added to equalize lengths
12. Continuous batching keeps the GPU busy as requests start and finish
13. Quantization reduces precision and usually memory footprint
14. Lower precision can distort weights, activations, or logits
15. FP32 is high precision, FP16/BF16 are common mixed-precision formats, INT8 and 4-bit reduce memory further with more risk
16. Measure quality, latency, throughput, memory, hardware, dtype, and workload
17. Tokens/sec should be reported with batch size and sequence length
18. Time to first token and total generation time capture different user experiences
19. Device, dtype, shape, and model size are required benchmark context
20. Without details, benchmark numbers are not reproducible or comparable

## Exercise 10

1. A kernel is a GPU function launched over many threads
2. A warp is a group of GPU threads scheduled together
3. Host-device transfer crosses a slower boundary than on-device memory access
4. GPUs are throughput machines and need enough parallel work
5. Elementwise operations often do little math per byte moved
6. Matrix multiplication reuses loaded data for many multiply-adds
7. Arithmetic intensity is operations per byte moved
8. Fusion reduces intermediate reads/writes and kernel launches
9. GPU utilization estimates how busy the device is
10. High utilization can still hide inefficient kernels or memory stalls
11. Too many tiny kernels suggests launch overhead or missed fusion
12. Repeated CPU-GPU transfers suggest misplaced tensors or sync points
13. Data parallelism splits batches across devices
14. Tensor parallelism splits large tensor operations across devices
15. Pipeline parallelism splits layers or stages across devices
16. All-reduce combines values across workers and returns the result to all workers
17. CUDA is NVIDIA's GPU programming platform
18. NCCL handles high-performance multi-GPU communication
19. TensorRT optimizes trained models for inference on NVIDIA hardware
20. Triton is useful for writing custom GPU kernels in Python-like code
21. A fair benchmark controls shapes, dtype, hardware, warmup, correctness, and timing method
22. Report exact hardware, software versions, shapes, dtype, batch, sequence length, and warmup
23. Warm up first and synchronize around measured regions when using GPU timing
24. Report numerical error or task quality next to speed
