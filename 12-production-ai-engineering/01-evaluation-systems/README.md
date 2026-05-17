# 12.1 Evaluation Systems

## Purpose

Production AI needs repeatable evaluation, not only demos. A demo answers "Can this work once?" An evaluation system answers "Does this still work after changes?"

References:

- HELM: https://arxiv.org/abs/2211.09110
- OpenAI Evals: https://github.com/openai/evals
- BIG-bench: https://arxiv.org/abs/2206.04615

## Evaluation Layers

Use multiple layers:

- unit tests
- data validation
- prompt template tests
- golden prompts
- benchmark datasets
- adversarial examples
- tool-use tests
- structured-output tests
- human review
- online metrics

No single layer is enough. Unit tests catch obvious software regressions. Benchmarks catch task regressions. Human review catches qualitative failures. Online metrics catch production distribution shift.

## What To Store

Every evaluation run should store:

- eval run ID
- model version
- prompt version
- code version
- retrieval index version
- tool configuration
- decoding parameters
- input
- output
- expected properties
- automatic scores
- human labels, if any
- failure tags

If you cannot reproduce an evaluation, you cannot trust its trend line.

## Rubrics

For open-ended outputs, define what good means.

Possible dimensions:

- factuality
- completeness
- concision
- instruction following
- safety
- tool-use correctness
- citation quality
- mathematical correctness
- structured-output validity
- calibration or uncertainty

Good rubric item:

```text
The answer cites only sources present in retrieved context.
```

Weak rubric item:

```text
The answer is good.
```

## Exact Checks Versus Judgment Checks

Exact checks are deterministic:

- JSON parses
- required key exists
- number equals expected value
- citation URL is in allowed set
- no banned field appears

Judgment checks require a model judge or human:

- answer is complete
- reasoning is clear
- summary preserves nuance
- recommendation is appropriate

Use exact checks wherever possible. Use model or human judgment where exact checks cannot capture the task.

## Regression Testing

Keep examples that previously failed. They become regression tests.

A regression case should include:

- original input
- observed bad output
- expected behavior
- failure category
- fix that addressed it
- date added

Regression sets should grow over time. They are institutional memory.

## Model-as-Judge Caution

LLM judges can be useful, but they are not ground truth.

Risks:

- bias toward verbose answers
- sensitivity to prompt wording
- inconsistency
- inability to verify hidden facts
- same-family bias if judge resembles candidate model

Mitigations:

- calibrate against human labels
- use pairwise comparisons when appropriate
- randomize answer order
- include judge rationales for audit
- use exact checks for objective properties

## Online Evaluation

Production metrics include:

- user feedback
- task completion
- escalation rate
- retry rate
- correction rate
- latency
- cost
- safety filter outcomes
- human override rate

Online metrics can be noisy because user behavior changes. Treat them as signals, not automatic proof.

## Practice

Write five golden prompts and expected answer properties.

For each prompt, include:

- input
- expected properties
- exact checks
- judgment checks
- failure tags

## Project Checkpoint

Build an evaluation harness for a toy assistant or model service.

Include:

- prompt dataset
- expected properties
- automatic checks
- optional model-judge field
- human review field
- regression report
- versioned output artifact
