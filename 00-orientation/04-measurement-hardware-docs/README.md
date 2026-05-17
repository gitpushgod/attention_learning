# 00.4 Measurement, Hardware, and Documentation

## Purpose

AI engineering is measurement-heavy. You need to know what you are timing, where computation runs, and how to read library docs.

## Hardware Mental Model

- CPU: flexible control flow and low-latency tasks
- RAM: main system memory
- disk: persistent storage, slower than RAM
- GPU: parallel numerical throughput
- VRAM: GPU memory
- network: communication between machines

Common bottlenecks:

- compute
- memory capacity
- memory bandwidth
- storage I/O
- network latency
- network bandwidth

## Benchmark Basics

Record:

- hardware
- software versions
- input size
- dtype
- device
- warmup steps
- number of timed runs
- mean or median

Do not trust a benchmark that hides its setup.

## Reading Docs

For every API, identify:

- input types
- output type
- shape rules
- dtype/device rules
- examples
- warnings

## Practice

Read the docs for `torch.matmul` or `numpy.matmul`. Write a tiny example and a shape rule.

## Project Checkpoint

Benchmark a simple Python function and report setup, mean, median, and input size.
