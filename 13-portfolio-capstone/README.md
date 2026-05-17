# Module 13: Portfolio Capstone

## Submodules

- [13.1 Capstone Planning](01-capstone-planning/README.md)
- [13.2 System Implementation](02-system-implementation/README.md)
- [13.3 Evaluation and Benchmarking](03-evaluation-benchmarking/README.md)
- [13.4 Final Defense](04-final-defense/README.md)

## Goal

Build a final project that demonstrates end-to-end AI engineering depth.

The capstone is not a demo. It is an argument that you understand the full stack:

```text
data
-> tokenizer
-> tensors
-> model
-> training objective
-> evaluation
-> inference
-> GPU and memory constraints
-> networking and reliability
-> production readiness
```

Use [APPENDIX.md](../APPENDIX.md) as your source map. Your capstone should cite research or official documentation for the major design choices you make.

## Capstone Standard

The capstone should show:

- first-principles understanding
- working code
- clear data pipeline
- model training or adaptation
- evaluation
- inference serving
- performance measurement
- reliability thinking
- documented tradeoffs

It should also show negative evidence:

- what failed
- what was too slow
- what was too expensive
- what degraded quality
- what you chose not to build
- what risk remains

Real engineering work is not only the final happy path.

## Suggested Capstone: Tiny LLM System

Build a small language-model system:

```text
raw text
-> tokenizer
-> dataset builder
-> tiny transformer training
-> checkpoint
-> evaluation
-> inference server
-> benchmark
-> monitoring plan
```

This does not need to be large. It needs to be complete and well explained.

Minimum evidence:

- tokenizer round-trip tests
- dataset card
- train/validation split report
- model shape table
- parameter count
- training loss curve
- validation metric
- generation examples
- inference latency measurement
- KV cache explanation, even if your toy model does not implement a production cache
- GPU or CPU performance note
- production readiness checklist

## Alternative Capstones

You can also build:

- inference optimization lab for a small open model
- preference optimization toy system
- GPU kernel performance study
- distributed serving simulator
- retrieval-augmented generation service with evaluation
- multimodal model serving prototype

## Documentation Bar

Your capstone README should include:

- problem statement
- architecture diagram
- setup commands
- data description
- model description
- training command
- evaluation results
- inference command
- benchmark table
- failure cases
- cost/performance tradeoffs
- future work

Add a source section with at least:

- one transformer/source architecture paper
- one data or evaluation source
- one training or alignment source
- one inference or serving source
- one GPU or distributed systems source
- one production, safety, or risk source

The point is not citation decoration. The point is to explain how your design connects to known work.

## Interview Bar

Be ready to explain:

- why the architecture was chosen
- what the shapes are
- what the objective optimizes
- where the bottleneck is
- what happens at inference time
- how networking affects latency
- how GPU memory affects throughput
- how you would scale the system
- how you would monitor it in production

Also be ready to walk through one request:

```text
user input
-> validation
-> tokenization
-> model call
-> decoding
-> streaming
-> logging/metrics
-> response
```

and one training example:

```text
raw record
-> cleaned record
-> token IDs
-> input/label shift
-> forward pass
-> loss
-> backward pass
-> optimizer step
```

## Final Defense Checklist

Your final defense should include:

- architecture diagram
- tensor shape walkthrough
- training objective explanation
- evaluation results
- baseline comparison
- inference benchmark
- bottleneck analysis
- safety/privacy review
- cost estimate
- rollback/operations plan
- source map

If you cannot explain one of these, that is the next gap to fill.
