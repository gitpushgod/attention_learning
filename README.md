# AI and ML Engineering Course

This is a practical course for learning how LLM systems work and how to build, run, evaluate, and debug them.

It assumes you can already write basic Python. Everything else the course expects is listed explicitly below.

## What We Expect You To Know

Before the technical modules, you should be able to:

- run commands from a terminal
- navigate files and folders
- create a Python virtual environment
- install and import Python packages
- run a Python script from the repository root
- read and write basic JSON, CSV, and Markdown
- use `git status`, `git diff`, `git add`, and `git commit`
- write a small assertion or test
- understand that floating point numbers are approximate
- read a simple error traceback
- keep short notes about commands, results, and bugs

If any of those are weak, start with [00-orientation](00-orientation/README.md). The rest of the course builds through math, NumPy, PyTorch, data pipelines, ML fundamentals, transformers, pre-training, alignment, inference, GPU systems, distributed networking, production engineering, and a final capstone.

## Filesystem

The main course modules live at the repository root:

```text
.
|-- 00-orientation/
|-- 01-programming-math-measurement/
|-- 02-math-for-ai/
|-- 03-numpy-pytorch-autograd/
|-- 04-data-tokenization-datasets/
|-- 05-machine-learning-fundamentals/
|-- 06-attention-transformers/
|-- 07-training-pretraining-scaling/
|-- 08-finetuning-rl-alignment/
|-- 09-inference-serving-optimization/
|-- 10-gpu-programming-systems/
|-- 11-distributed-training-networking/
|-- 12-production-ai-engineering/
|-- 13-portfolio-capstone/
|-- supplemental/
|-- OVERVIEW.md
|-- GLOSSARY.md
|-- GRADING.md
|-- COURSE_IMPROVEMENTS.md
|-- APPENDIX.md
|-- grade
|-- utils/
`-- README.md
```

Each numbered module contains:

- `README.md`: course material
- `exercises.md`: written and coding exercises
- `projects.md`: applied projects
- numbered submodule folders for deeper lessons

## Start Here

1. Read [OVERVIEW.md](OVERVIEW.md)
2. Open [00-orientation/README.md](00-orientation/README.md)
3. Complete [00-orientation/exercises.md](00-orientation/exercises.md)
4. Build at least one project from [00-orientation/projects.md](00-orientation/projects.md)
5. Continue through modules `01` to `13`
6. Finish with [13-portfolio-capstone](13-portfolio-capstone/README.md)

## Course Map

| Module | Topic | What You Build |
| --- | --- | --- |
| 0 | [Foundations and Orientation](00-orientation/README.md) | environment report, learning plan |
| 1 | [Programming, Math, and Measurement](01-programming-math-measurement/README.md) | tiny linear algebra library, benchmark harness |
| 2 | [Math for AI](02-math-for-ai/README.md) | gradient descent demo, probability/softmax notebook |
| 3 | [NumPy, PyTorch, and Autograd](03-numpy-pytorch-autograd/README.md) | NumPy attention, PyTorch training loop |
| 4 | [Data, Tokenization, and Datasets](04-data-tokenization-datasets/README.md) | tokenizer, dataset builder |
| 5 | [Machine Learning Fundamentals](05-machine-learning-fundamentals/README.md) | baselines, linear classifier, tiny neural network |
| 6 | [Attention and Transformers](06-attention-transformers/README.md) | attention three ways, transformer block |
| 7 | [Training, Pre-Training, and Scaling](07-training-pretraining-scaling/README.md) | tiny character pre-trainer, scaling experiment |
| 8 | [Fine-Tuning, RL, and Alignment](08-finetuning-rl-alignment/README.md) | LoRA concept, reward model toy, bandit learner |
| 9 | [Inference, Serving, and Optimization](09-inference-serving-optimization/README.md) | inference server, KV-cache simulator |
| 10 | [GPU Programming and AI Systems](10-gpu-programming-systems/README.md) | PyTorch performance lab, kernel reading report |
| 11 | [Distributed Training and Networking](11-distributed-training-networking/README.md) | service simulator, load-balancing lab |
| 12 | [Production AI Engineering](12-production-ai-engineering/README.md) | evaluation harness, production checklist |
| 13 | [Portfolio Capstone](13-portfolio-capstone/README.md) | end-to-end AI system |

## Reference Files

- [OVERVIEW.md](OVERVIEW.md): course navigation and learning contract
- [GLOSSARY.md](GLOSSARY.md): shared vocabulary
- [GRADING.md](GRADING.md): local and AI-assisted grading commands. The root [grade](grade) command is the main interface.
- [COURSE_IMPROVEMENTS.md](COURSE_IMPROVEMENTS.md): gap analysis and next build plan
- [APPENDIX.md](APPENDIX.md): definitions, frontier papers, articles, source map, and further reading paths
- [supplemental/](supplemental/README.md): legacy attention-first exercises, projects, and starter code

## Learning Loop

Use the same loop in every module:

1. Explain the idea in plain English.
2. Work a tiny numerical example.
3. Implement the smallest version.
4. Add tests or assertions.
5. Measure behavior.
6. Write down failure cases.
7. Build a project.

## Suggested Pace

- Month 1: foundations, terminal workflow, math, measurement, NumPy, PyTorch
- Month 2: data, tokenization, ML fundamentals, baselines, neural networks
- Month 3: attention, transformers, pre-training objectives, scaling intuition
- Month 4: RL, preference learning, reward modeling, PPO-style updates
- Month 5: inference optimization, KV cache, batching, quantization, serving frameworks
- Month 6: CUDA/GPU mental models, distributed training, networking, profiling, capstone portfolio

## Running Supplemental Demos

```bash
python3 supplemental/projects/code/project2_single_head_attention.py
python3 supplemental/projects/code/project3_causal_attention.py
python3 supplemental/projects/code/project4_transformer_block_demo.py
```

Later exercises use NumPy and PyTorch:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy torch transformers datasets accelerate einops pytest

python3 supplemental/exercises/code/01_vector_basics_starter.py
python3 supplemental/exercises/code/03_attention_step_starter.py
python3 supplemental/exercises/code/05_numpy_tensor_ops_starter.py
python3 supplemental/exercises/code/06_pytorch_autograd_starter.py
```

## Interactive Grading

Check the course structure:

```bash
make grade
```

Print a module rubric:

```bash
./grade rubric 06
```

Grade a submission folder locally:

```bash
./grade 06 --submission path/to/submission
```

Use AI grading when a provider API key is configured:

```bash
./grade 06 --submission path/to/submission --ai
```

Ask for line-anchored comments on one file:

```bash
./grade 02 --file path/to/answer.py --ai --comments
```

For full setup instructions, including API key configuration, submission folder
layout, alternate providers, model overrides, inline comments, and
troubleshooting, see [GRADING.md](GRADING.md).

## Completion Standard

You are done with the course when your capstone shows:

- data pipeline
- model training or adaptation
- evaluation
- inference service
- benchmark
- networking/request-path reasoning
- production-readiness review
- clear explanation of tradeoffs and failure modes
