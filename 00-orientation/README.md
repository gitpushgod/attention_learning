# Module 0: Foundations and Orientation

## Submodules

- [00.1 Learning Workflow](01-learning-workflow/README.md)
- [00.2 Terminal, Files, and Environments](02-terminal-files-environments/README.md)
- [00.3 Git, Data Formats, and Debugging](03-git-data-debugging/README.md)
- [00.4 Measurement, Hardware, and Documentation](04-measurement-hardware-docs/README.md)

## Goal

This module states the working knowledge expected by the rest of the course.

Assume you can read and write basic Python. Before moving quickly through later modules, you should also be comfortable with the terminal, project files, virtual environments, Git, common data formats, debugging, testing, measurement, floating point basics, hardware vocabulary, and reading documentation.

You do not need mastery. You do need enough familiarity that later modules do not turn into unexplained setup problems.

## Expected Starting Skills

You should be able to:

- open a terminal and run commands
- use `pwd`, `ls`, `cd`, `mkdir`, `cp`, `mv`, `cat`, and `rg`
- create and activate a Python virtual environment
- install a package and import it from Python
- run scripts from the repository root
- explain absolute and relative paths
- inspect `.txt`, `.csv`, `.json`, `.jsonl`, and Markdown files
- use `git status`, `git diff`, `git add`, and `git commit`
- read a small Python traceback
- write a small assertion or test
- time a function with a clear setup
- explain CPU, GPU, RAM, VRAM, disk, and network at a high level
- keep a short engineering log with commands, results, bugs, and fixes

## What This Module Is For

Use this module when you hit a sentence like:

- "create a virtual environment"
- "install dependencies"
- "serialize the config as JSON"
- "time the function after warmup"
- "the tensor is on the wrong device"
- "the benchmark is not reproducible"
- "the server is listening on a port"
- "commit the working version"

If those ideas are new, pause here and build the missing foundation.

## The Course Stack

The rest of the course builds upward:

```text
basic programming
-> terminal and files
-> environments and packages
-> numerical data
-> tensors and gradients
-> models and objectives
-> training systems
-> inference systems
-> GPU performance
-> distributed/networked systems
-> production AI products
```

When confused, move one layer down.

## Foundation 1: Terminal and Files

You should be comfortable with:

- printing the current directory with `pwd`
- listing files with `ls`
- changing directories with `cd`
- creating folders with `mkdir`
- copying files with `cp`
- moving files with `mv`
- reading files with `cat`, `less`, or an editor
- searching files with `rg`
- running Python scripts with `python3 script.py`

Why it matters:

AI engineering is full of files: datasets, checkpoints, configs, logs, scripts, and results. If the filesystem feels mysterious, everything else slows down.

## Foundation 2: Paths and Project Structure

Important ideas:

- absolute path: starts from the filesystem root
- relative path: starts from the current directory
- working directory: where a command runs
- repository root: top folder of a project
- source folder: code
- data folder: raw or processed data
- output folder: generated artifacts

Good habit:

Run commands from the repo root unless the instructions say otherwise.

## Foundation 3: Python Environments and Packages

Python projects need dependency isolation.

Common workflow:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy torch pytest
python3 -c "import numpy, torch; print('ok')"
```

Important terms:

- environment: isolated Python installation plus packages
- package: installed library
- dependency: package your code needs
- version: specific release of a package
- import path: where Python looks for modules

Why it matters:

Many AI bugs are actually environment bugs: wrong Python, wrong package version, missing CUDA support, or running from the wrong directory.

## Foundation 4: Git Basics

Git lets you track project history.

Core commands:

```bash
git status
git diff
git add path
git commit -m "message"
git log --oneline
```

Concepts:

- working tree: current files
- staged changes: changes selected for commit
- commit: snapshot with a message
- branch: movable line of work
- diff: what changed

Why it matters:

AI projects involve many experiments. Git protects working versions and makes changes reviewable.

## Foundation 5: Data Formats

Common formats:

- `.txt`: plain text
- `.csv`: table-like rows and columns
- `.json`: structured key-value data
- `.jsonl`: one JSON object per line, common for datasets
- `.yaml`: human-readable config format
- `.pt` or `.pth`: common PyTorch checkpoint files
- `.safetensors`: tensor checkpoint format designed for safer loading
- `.npy` or `.npz`: NumPy arrays

First-principles question:

"What structure is this file storing, and how will my program parse it?"

## Foundation 6: Configuration

Experiments need explicit configuration.

Common config values:

- random seed
- dataset path
- model size
- batch size
- sequence length
- learning rate
- optimizer
- device
- dtype
- output directory

Bad habit:

Hide important experiment settings in random script edits.

Good habit:

Print or save the config with every run.

## Foundation 7: Debugging

Debugging loop:

1. Reproduce the problem.
2. Reduce the problem to a small case.
3. State what you expected.
4. Inspect what actually happened.
5. Change one thing.
6. Verify the fix.

AI-specific debugging checks:

- print tensor shapes
- print dtypes
- print devices
- inspect one batch
- overfit one tiny batch
- check for `nan` and `inf`
- compare against a hand-computed tiny example

## Foundation 8: Testing

Tests protect assumptions.

Useful test types:

- shape tests
- dtype tests
- small numerical example tests
- encode/decode round-trip tests
- deterministic seed tests
- API contract tests
- regression tests for known bugs

You do not need a giant test suite on day one. You do need the instinct to test important assumptions.

## Foundation 9: Floating Point and Numerical Error

Computers store many numbers approximately.

Important ideas:

- floats are not exact real numbers
- `0.1 + 0.2` may not equal exactly `0.3`
- compare floats with tolerances
- large exponentials can overflow
- subtracting the max before softmax improves stability
- lower precision saves memory but can change results

This matters everywhere: softmax, loss functions, gradients, mixed precision, quantization, and benchmarks.

## Foundation 10: Randomness and Reproducibility

Training often uses randomness:

- initialization
- shuffling
- dropout
- sampling
- data augmentation

Control what you can:

```python
import random
import numpy as np
import torch

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
```

Reproducibility is not perfect across every device and library version, but seeds make debugging much easier.

## Foundation 11: Measurement

A measurement is useful only when the setup is clear.

Record:

- hardware
- software versions
- input size
- batch size
- dtype
- device
- warmup steps
- number of runs
- mean or median
- what exactly was timed

For GPU timing, synchronization matters because GPU work is often asynchronous.

Bad claim:

"This is faster."

Better claim:

"On this hardware, for batch `8`, sequence `512`, dtype `float16`, median decode step time fell from `X` to `Y` after warmup."

## Foundation 12: Hardware Mental Model

You do not need computer architecture mastery yet, but know this:

- CPU: good at flexible control flow and low-latency tasks
- GPU: good at many similar numerical operations in parallel
- RAM: main system memory
- VRAM: GPU memory
- disk: persistent storage, much slower than memory
- network: communication between machines, slower and less reliable than local memory

Most AI systems are constrained by one or more of:

- compute
- memory capacity
- memory bandwidth
- network bandwidth
- latency
- storage I/O
- cost

## Foundation 13: Processes, Ports, and Services

A running program is a process.

A server process can listen on a port.

Example:

```text
localhost:8000
```

Means:

- `localhost`: this machine
- `8000`: port number

Why it matters:

Inference systems are usually services. Later modules discuss HTTP, streaming, load balancing, and distributed workers. This is the smallest mental model.

## Foundation 14: Reading Documentation

Documentation is part of the job.

When reading docs, look for:

- install command
- minimal example
- expected input types
- expected shapes
- return values
- device and dtype rules
- warnings
- version notes

Do not copy examples blindly. Translate them into:

- what goes in
- what comes out
- what assumptions are required

## Foundation 15: Engineering Communication

Good technical notes answer:

- What did I run?
- What happened?
- What did I expect?
- What changed?
- What evidence supports the conclusion?
- What remains uncertain?

This course expects written notes because AI engineering decisions are rarely obvious from code alone.

## What AI Engineering Covers

AI engineering is not only model architecture.

It includes:

- mathematical foundations
- tensor programming
- data pipelines
- tokenization
- transformer implementation
- pre-training and fine-tuning
- RL and preference optimization
- inference runtime behavior
- GPU and memory performance
- distributed systems and networking
- evaluation, monitoring, and safety
- product and reliability constraints

## Engineering Log

Keep one file or notebook for every module.

For each exercise and project, record:

- command run
- input shapes
- output shapes
- loss or benchmark result
- observed bug
- fix
- remaining uncertainty

This habit matters more than memorizing APIs.

## Readiness Check

You are ready to move on when you can:

- run a Python script from the terminal
- create and activate a virtual environment
- install and import a package
- explain absolute vs relative paths
- inspect a text, JSON, or CSV file
- use `git status` and read a diff
- write a tiny test or assertion
- explain why float comparisons need tolerances
- run a simple timing measurement
- explain CPU vs GPU at a high level
- describe what a port is
- keep a short engineering log
