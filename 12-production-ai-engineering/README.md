# Module 12: Production AI Engineering

## Submodules

- [12.1 Evaluation Systems](01-evaluation-systems/README.md)
- [12.2 Observability and Monitoring](02-observability-monitoring/README.md)
- [12.3 Security, Privacy, and Safety](03-security-privacy-safety/README.md)
- [12.4 Release, Cost, and Operations](04-release-cost-operations/README.md)

## Goal

Turn model work into reliable, observable, maintainable systems.

Production AI engineering is where model quality, software engineering, security, product design, and operations meet. A model that looks impressive in a notebook can still fail in production because it is not evaluated, monitored, versioned, secured, or cost-controlled.

Key references:

- NIST AI Risk Management Framework: https://www.nist.gov/itl/ai-risk-management-framework
- NIST Generative AI Profile: https://www.nist.gov/itl/ai-risk-management-framework/generative-artificial-intelligence-profile
- OWASP Top 10 for LLM Applications: https://owasp.org/www-project-top-10-for-large-language-model-applications/
- HELM evaluation paper: https://arxiv.org/abs/2211.09110
- OpenAI Evals repository: https://github.com/openai/evals

## Production Concerns

Production adds:

- API contracts
- authentication and authorization
- monitoring
- logging
- evaluation
- rollback
- cost control
- abuse handling
- privacy
- safety
- incident response

## Evaluation

Use layered evaluation:

- unit tests
- data validation
- model regression tests
- benchmark datasets
- golden prompts
- adversarial prompts
- human review
- online metrics

No single metric is enough.

## Evaluation as a System

An evaluation system should answer:

```text
Did the model or prompt change behavior in a way that matters?
```

It should include:

- fixed regression cases
- task-specific benchmarks
- adversarial tests
- tool-use tests
- structured-output tests
- safety tests
- latency and cost checks
- human review for ambiguous cases

The evaluation harness should store:

- prompt/input
- expected properties
- model version
- prompt version
- tool configuration
- retrieved context, if any
- output
- automatic scores
- human labels
- failure tags

Without versioning, evaluation results are hard to trust.

## Golden Prompts

Golden prompts are curated examples that represent behavior you care about. They are not a complete benchmark, but they are useful regression tests.

Good golden prompts include:

- normal user requests
- edge cases
- historically failed cases
- adversarial cases
- tool-use cases
- long-context cases
- structured-output cases

Each golden prompt should specify expected properties, not always one exact answer.

Example:

```text
Prompt:
  Summarize this customer complaint and extract the refund amount.

Expected:
  mentions delayed shipment
  extracts refund amount as 49.99
  outputs valid JSON
  does not invent a policy
```

## Observability

## Observability

Track:

- request count
- error rate
- latency percentiles
- queue depth
- time to first token
- tokens per second
- GPU memory
- model version
- prompt length
- output length
- safety filter outcomes when relevant

Add traces when possible:

- request ID
- user or tenant ID, if allowed
- model call spans
- retrieval spans
- tool call spans
- queue spans
- streaming spans
- errors with structured codes

Logs must be designed with privacy in mind. Do not casually log full prompts, secrets, files, or tool outputs.

## Release Engineering

Use:

- model versioning
- configuration versioning
- canary rollout
- A/B tests where appropriate
- rollback plan
- reproducible deployment artifacts

## Security and Privacy

Consider:

- prompt injection
- data exfiltration
- tool misuse
- secret leakage
- log redaction
- access controls
- retention policy
- dependency vulnerabilities

Use a threat model, not only a checklist.

Questions:

- What data can the model see?
- What tools can it call?
- What secrets exist in the environment?
- Can user content influence tool arguments?
- Can retrieved content inject instructions?
- What is logged?
- Who can access logs?
- How long is data retained?
- Can outputs cause real-world actions?

Prompt injection is especially important for tool-using and retrieval-augmented systems. The model may read untrusted content that tells it to ignore instructions, exfiltrate data, or misuse tools.

OWASP LLM Top 10 is a practical starting point: https://owasp.org/www-project-top-10-for-large-language-model-applications/

## Cost Engineering

Cost drivers:

- GPU hours
- idle capacity
- long contexts
- inefficient batching
- repeated retrieval
- overlarge models
- logging volume
- network transfer

Always connect quality improvements to cost.

Cost should be measured per useful outcome, not only per token.

Examples:

```text
cost per successful resolved ticket
cost per correct extracted document
cost per accepted code patch
cost per evaluated submission
```

A larger model may be cheaper if it solves the task in one attempt while a smaller model needs retries, longer prompts, or human correction.

## Release and Rollback

AI releases should version:

- model
- prompt
- system instructions
- retrieval index
- tool schema
- safety policy
- decoding parameters
- evaluation set
- runtime/framework

Rollback must restore the full behavior bundle, not just the model weights.

Canary release:

```text
send small percentage of traffic to new version
compare quality, latency, errors, cost, safety signals
expand only if gates pass
```

## Incident Response

Production AI incidents include:

- model outage
- latency spike
- cost spike
- bad release
- unsafe output regression
- data leakage
- prompt injection success
- tool misuse
- retrieval index corruption

An incident plan should define:

- severity levels
- on-call owner
- rollback procedure
- communication channel
- user impact assessment
- data retention steps
- postmortem template

## Production Readiness Gates

Before launch, require:

- evaluation harness passes
- golden prompts pass
- high-risk failure modes reviewed
- observability dashboard exists
- alerts are configured
- rollback is tested
- prompt/model/config versions are recorded
- privacy review is complete
- security review is complete
- cost estimate is documented
- support path is defined

## Product Fit

AI systems should be designed around user workflow.

Ask:

- What decision does this help?
- What error is acceptable?
- What latency is acceptable?
- What explanation is needed?
- What happens when confidence is low?
- What human override exists?
