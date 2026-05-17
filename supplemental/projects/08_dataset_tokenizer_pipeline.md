# Project 8: Dataset and Tokenizer Pipeline

## Goal

Build the data path that turns raw text into training tensors.

## Tasks

1. Read raw text files.
2. Filter empty or very short documents.
3. Deduplicate exact duplicates.
4. Split train and validation sets.
5. Train or implement a tokenizer.
6. Encode text into token IDs.
7. Pack token IDs into fixed-length examples.
8. Produce input-target pairs.

## Deliverables

- tokenizer
- dataset builder
- data summary report
- split metadata
- tests for encode/decode
- notes on leakage risks

See also [04-data-tokenization-datasets/projects.md](../../04-data-tokenization-datasets/projects.md).
