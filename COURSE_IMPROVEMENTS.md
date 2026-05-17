# Course Gaps and Improvement Plan

The current course is structurally strong: it has a clean module path, submodules, exercises, projects, supplemental code, a glossary, and a shell-based grader.

The next improvement is depth and interactivity.

## Current Strengths

- Clear 0-to-1 path from foundations to capstone
- Root-level module folders that are easy to navigate
- Four submodules inside every main category
- Exercises and projects embedded in every main module
- Supplemental code and older attention-first material preserved
- Local and optional AI-assisted grading through `utils/grading/grader.py`

## Main Gaps

### 1. Worked Examples

Many submodules explain what to do, but not every concept has a complete worked example.

Add worked examples for:

- matrix multiplication by hand
- stable softmax
- cross-entropy
- one gradient descent step
- single-query attention
- causal mask construction
- multi-head attention shapes
- next-token target shifting
- KV-cache memory estimate
- all-reduce with four workers
- latency and throughput calculation

### 2. Runnable Labs

The course should include more lab folders with commands, expected output, and tests.

Recommended structure:

```text
06-attention-transformers/
  labs/
    lab01_single_query_attention/
      README.md
      starter.py
      tests.py
```

Each lab should include:

- objective
- starter code
- command to run
- expected output
- common failure modes
- extension challenge

### 3. Reference Solutions

Learners need a way to recover after getting stuck.

Add solution folders selectively:

```text
solutions/
  01-programming-math-measurement/
  03-numpy-pytorch-autograd/
  06-attention-transformers/
```

Keep solutions separate from starter code so learners do not read them too early.

### 4. More Modern AI Engineering Topics

The course covers the main model/training/inference/systems path, but modern AI engineering often also includes:

- retrieval-augmented generation
- vector databases and embeddings search
- tool use and agents
- structured outputs and function calling
- multimodal models
- dataset governance and licensing
- experiment tracking
- model registry and artifact management
- CI for ML systems
- model cards and data cards

These could become new modules or advanced submodules.

### 5. More Assessment Types

The grader now supports local evidence checks and optional AI grading. It should eventually support:

- module-specific rubrics
- auto-running tests
- checking expected files
- checking benchmark tables
- checking capstone documentation
- generating a learning report across all modules

### 6. Visual Explanations

Some topics need diagrams:

- tensor shapes
- transformer block data flow
- KV cache
- prefill vs decode
- load balancer to GPU worker path
- all-reduce
- GPU grid/block/thread hierarchy

These can be Markdown diagrams first. Images can come later.

## Smoothness Improvements

### Add Readiness Checks

Every module should start with:

- what you should already know
- what you will learn
- what you will build
- how you know you are ready to move on

### Add Module Completion Checklists

Example:

```text
You understand Module 6 if you can:
- compute attention by hand for one query
- implement causal masking
- explain Q/K/V
- write multi-head attention shapes
- debug a wrong mask
- build one transformer block
```

### Add Learning Paths

Offer tracks:

- beginner path: conceptual plus small code
- builder path: all projects
- systems path: inference, GPU, networking
- research path: training, scaling, alignment

### Add Capstone Milestones

Break the final capstone into checkpoints:

1. Proposal
2. Data pipeline
3. Baseline
4. Model
5. Training/adaptation
6. Evaluation
7. Inference service
8. Benchmark
9. Production review
10. Final defense

## Recommended Next Build Steps

1. Add `labs/` to modules `02`, `03`, `05`, `06`, `07`, `09`, `10`, and `11`.
2. Add `CHECKPOINT.md` to every main module.
3. Add worked examples to the highest-friction submodules.
4. Add module-specific grader rubrics.
5. Add an advanced `14-rag-agents-multimodal` module or fold those topics into production and inference.
6. Add capstone templates for proposal, eval report, benchmark report, and production review.

## Highest-Impact Immediate Additions

If adding only five things next, add:

1. Worked attention calculation with numbers.
2. Runnable tiny transformer training lab.
3. KV-cache simulator lab with memory math.
4. Distributed serving simulator lab.
5. Capstone template pack.
