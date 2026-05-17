# 01.4 Benchmarking and Measurement

## Purpose

Performance claims need evidence. Benchmarks must say what was measured and under what conditions.

## Benchmark Anatomy

A useful benchmark includes:

- input size
- number of warmup runs
- number of measured runs
- timing method
- mean and median
- hardware
- software versions
- whether setup time is included

## Warmup

Warmup matters because the first run may include setup:

- imports
- memory allocation
- compilation
- cache effects
- GPU context initialization

## CPU vs GPU Timing

GPU work can be asynchronous. Later, when using GPUs, you may need synchronization around timing regions.

## Practice

Benchmark:

- pure Python dot product
- pure Python matrix multiplication
- stable softmax

Increase input size and record how runtime changes.

## Project Checkpoint

Build a reusable benchmark helper that accepts a function, warmup count, run count, and input description.
