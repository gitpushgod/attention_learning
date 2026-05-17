# 00.2 Terminal, Files, and Environments

## Purpose

AI engineering uses many files: datasets, configs, checkpoints, logs, scripts, metrics, and generated artifacts. You need to navigate them confidently.

## Core Ideas

Know these commands:

```bash
pwd
ls
cd
mkdir
cp
mv
cat
less
rg
python3 script.py
```

Know these concepts:

- current working directory
- absolute path
- relative path
- repository root
- virtual environment
- installed package
- import path

## Environment Habit

Use an isolated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy torch pytest
```

Then verify imports:

```bash
python3 -c "import numpy, torch; print('ok')"
```

## Practice

1. Run `pwd`.
2. List the repo root.
3. Create a scratch folder.
4. Create and read a small text file.
5. Create a virtual environment and import NumPy.

## Project Checkpoint

Write an environment report with Python version, package versions, OS, and available compute device.
