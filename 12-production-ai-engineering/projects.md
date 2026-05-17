# Module 12 Projects

## Project 12.1: AI Service Evaluation Harness

Build a test runner for model responses.

Deliverables:

- prompt dataset
- expected properties
- automatic checks
- manual review field
- regression report
- versioned model/prompt/config metadata
- tests that exact checks fail on bad outputs

Add tests and assertions for:

- every evaluation case has an ID
- every output is tied to a model and prompt version
- exact checks fail on intentionally malformed outputs
- regression cases remain in the suite after fixes
- summary counts match the number of evaluated cases

## Project 12.2: Observability Dashboard Spec

Design a dashboard for an LLM service.

Include:

- traffic
- errors
- latency percentiles
- queue depth
- GPU memory
- tokens/sec
- time to first token
- cost estimate
- model version
- alert thresholds
- incident runbook links

Add validation assertions for the dashboard spec:

- every alert has an owner
- every graph has a unit
- latency panels include p50, p95, and p99
- model version is available on every request metric
- cost estimates state their assumptions

## Project 12.3: Safety and Failure Mode Review

Pick one AI application and write:

- threat model
- prompt injection examples
- data leakage risks
- unsafe output risks
- mitigations
- tests
- residual risks
- trust boundaries
- tool permission boundaries

Add tests or review assertions for:

- prompt injection cases are included
- tool arguments are schema-validated
- secrets are never present in model-visible context
- logs redact sensitive fields
- high-risk tool calls require confirmation

## Project 12.4: Production Readiness Checklist

Create a launch checklist covering:

- tests
- evaluation
- monitoring
- rollback
- privacy
- security
- cost
- support process

Add launch-gate assertions:

- rollback has been tested
- golden prompts pass
- observability dashboard exists
- on-call owner is assigned
- privacy review is complete
- security review is complete
- cost budget is documented

## Project 12.5: AI Risk and Evaluation Research Brief

Write a production-readiness research brief using:

- NIST AI RMF: https://www.nist.gov/itl/ai-risk-management-framework
- NIST Generative AI Profile: https://www.nist.gov/itl/ai-risk-management-framework/generative-artificial-intelligence-profile
- OWASP LLM Top 10: https://owasp.org/www-project-top-10-for-large-language-model-applications/
- HELM: https://arxiv.org/abs/2211.09110
- OpenAI Evals: https://github.com/openai/evals

Include:

- risk categories
- evaluation strategy
- observability plan
- security controls
- privacy controls
- release gates
- rollback plan
