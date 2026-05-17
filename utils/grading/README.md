# Grading Utilities

This folder contains the course grader implementation.

The preferred command is the repository-root wrapper:

- `../../grade`: short shell wrapper

## Do Not Edit During Coursework

Learners should not modify files in `utils/grading/` as part of completing exercises or projects.

Treat these files as course infrastructure:

- `grader.py`: command-line grader implementation

If you are submitting work for a module, put your work in a separate submission folder, not inside `utils/`.

## Commands

From the repository root:

```bash
./grade scan
./grade list
./grade doctor
./grade rubric 06
./grade 06 --submission path/to/submission
./grade 06 --submission path/to/submission --ai
./grade 02 --file path/to/answer.py --ai --comments
```

The `Makefile` provides shortcuts for common commands:

```bash
make grade
make grade-list
```

The implementation path also works:

```bash
python3 utils/grading/grader.py grade 06 --submission path/to/submission
```

Supported AI provider modes:

- `openai`: OpenAI Responses API
- `openai-chat`: OpenAI-compatible `/v1/chat/completions` APIs
- `anthropic`: Anthropic Messages API
- `groq`: Groq OpenAI-compatible API
- `cerebras`: Cerebras OpenAI-compatible API
- `openrouter`: OpenRouter OpenAI-compatible API
- `fireworks`: Fireworks OpenAI-compatible API
- `together`: Together AI OpenAI-compatible API
- `baseten`: Baseten OpenAI-compatible API

See [../../GRADING.md](../../GRADING.md) for provider setup, environment
variables, and inline comment workflow.
