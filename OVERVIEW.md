# Course Overview

This course is organized as a set of major categories, each broken into smaller submodules.

The goal is depth without losing navigation:

- top-level numbered folders show the main learning path
- each top-level folder contains focused submodules
- each submodule explains the idea, gives practice, and points toward a project
- the final capstone ties the whole system together
- [APPENDIX.md](APPENDIX.md) provides definitions, primary sources, frontier research links, and reading paths

## How to Navigate

Start with [00-orientation](00-orientation/README.md), then move in order.

Inside each main category:

1. Read the category `README.md` to understand the map.
2. Work through each numbered submodule folder.
3. Complete the exercises in the submodule.
4. Build or extend the suggested project.
5. Use the category-level `exercises.md` and `projects.md` as additional review.

## Main Categories

| Category | Purpose |
| --- | --- |
| [00-orientation](00-orientation/README.md) | Build the assumed foundations for the rest of the course |
| [01-programming-math-measurement](01-programming-math-measurement/README.md) | Learn practical Python engineering, numerical habits, testing, and measurement |
| [02-math-for-ai](02-math-for-ai/README.md) | Learn the math used directly in ML and AI systems |
| [03-numpy-pytorch-autograd](03-numpy-pytorch-autograd/README.md) | Move from manual math to tensor libraries and automatic differentiation |
| [04-data-tokenization-datasets](04-data-tokenization-datasets/README.md) | Turn raw data into model-ready tensors |
| [05-machine-learning-fundamentals](05-machine-learning-fundamentals/README.md) | Learn models, losses, metrics, baselines, neural networks, and error analysis |
| [06-attention-transformers](06-attention-transformers/README.md) | Build attention and transformer blocks from first principles |
| [07-training-pretraining-scaling](07-training-pretraining-scaling/README.md) | Train models, manage checkpoints, understand scaling and training failures |
| [08-finetuning-rl-alignment](08-finetuning-rl-alignment/README.md) | Adapt models with fine-tuning, preference learning, RL, and alignment methods |
| [09-inference-serving-optimization](09-inference-serving-optimization/README.md) | Serve models with attention to latency, throughput, KV cache, batching, and frameworks |
| [10-gpu-programming-systems](10-gpu-programming-systems/README.md) | Understand GPU execution, memory movement, profiling, and kernel-level performance |
| [11-distributed-training-networking](11-distributed-training-networking/README.md) | Understand networking, distributed training, collectives, and service reliability |
| [12-production-ai-engineering](12-production-ai-engineering/README.md) | Build evaluation, monitoring, safety, security, cost, and release discipline |
| [13-portfolio-capstone](13-portfolio-capstone/README.md) | Build an end-to-end AI engineering project |

## Learning Contract

For each submodule, produce evidence:

- short written explanation
- small implemented example
- tests or assertions
- measurement or evaluation when relevant
- notes on failure modes
- one practical improvement you would make next

The intended result is not just knowing terminology. The intended result is being able to build, debug, measure, and explain ML and AI systems from first principles.

When a module references a paper or unfamiliar term, use [APPENDIX.md](APPENDIX.md) as the course source map. The appendix is organized around the same progression as the course: tensors, transformers, training, alignment, inference, GPUs, distributed systems, and production AI.

## Interactive Grading

Use [GRADING.md](GRADING.md) to grade work from the shell.

Examples:

```bash
make grade
./grade rubric 05
./grade 05 --submission path/to/submission
./grade 05 --submission path/to/submission --ai
```

Local grading checks evidence and structure. AI grading reviews conceptual quality, implementation evidence, measurements, communication, and module-specific completeness.
