# Interactive Grading

This course includes a lightweight grader.

The main grader entry points live at the repository root:

- [grade](grade): short shell wrapper

The implementation lives in [utils/grading/grader.py](utils/grading/grader.py).
Use `./grade` from the repository root for the normal workflow.

## Quick Commands

Check course structure:

```bash
make grade
```

List modules and submodules:

```bash
make grade-list
```

Print a rubric for one module:

```bash
./grade rubric 06
```

Locally check a submitted folder:

```bash
./grade 06 --submission path/to/submission
```

Generate a prompt you can paste into an AI assistant:

```bash
./grade prompt 06 --submission path/to/submission
```

Use AI grading with the OpenAI API:

```bash
export OPENAI_API_KEY="your_api_key_here"
./grade 06 --submission path/to/submission --ai
```

Override the model:

```bash
AI_GRADER_MODEL="gpt-5.2" ./grade 06 --submission path/to/submission --ai
```

Grade one file and write line-anchored comments:

```bash
./grade 02 --file path/to/answer.py --ai --comments
```

## AI Grader Setup

The AI grader uses the OpenAI Responses API to review a completed module
submission against the course material and rubric. It can also call
OpenAI-compatible chat-completions APIs and Anthropic's Messages API. Local
grading works without network access, but AI grading requires a configured API
key.

### 1. Confirm Python Works

From the repository root, run:

```bash
python3 --version
make grade
./grade doctor
```

Expected result:

- `python3 --version` prints a Python 3 version.
- `make grade` lists the course modules and reports `status: ok`.
- `./grade doctor` checks the root wrapper, utility implementation, provider,
  model, and API key environment. It may warn about missing API keys until you
  configure AI grading.

The grader uses only the Python standard library, so there is no package install
step for the grader itself.

The repo also includes a short wrapper command:

```bash
./grade 06 --submission submissions/module-06
```

The utility path also works, but new docs use `./grade`.

### 2. Create a Submission Folder

The AI grader needs actual work to review. Put the work for one module in a
folder outside `utils/grading/`.

Recommended layout:

```text
submissions/
`-- module-06/
    |-- README.md
    |-- code/
    |-- tests/
    |-- results/
    `-- notes.md
```

At minimum, include:

- what you built
- commands to run it
- expected output
- tests or assertions
- results or measurements
- known gaps

The grader reads common text and code files:

```text
.md, .txt, .py, .json, .jsonl, .yaml, .yml, .csv
```

It ignores files like caches and unsupported binary artifacts.

### 3. Run Local Grading First

Before using the API, run the local evidence check:

```bash
./grade 06 --submission submissions/module-06
```

Local mode checks for readable files, written explanation, implementation
evidence, tests or assertions, and results or measurements. It cannot deeply
judge conceptual quality, but it catches missing submission evidence before you
pay for an API call.

### 4. Configure an API Provider

The grader supports these provider modes:

```text
openai       OpenAI Responses API
openai-chat  Custom OpenAI-compatible /v1/chat/completions API
anthropic    Anthropic Messages API
groq         Groq OpenAI-compatible API
cerebras     Cerebras OpenAI-compatible API
openrouter   OpenRouter OpenAI-compatible API
fireworks    Fireworks OpenAI-compatible API
together     Together AI OpenAI-compatible API
baseten      Baseten OpenAI-compatible API
```

The default provider is `openai`.

#### OpenAI Responses API

Set:

```bash
export OPENAI_API_KEY="your_api_key_here"
```

Run:

```bash
./grade 06 --submission submissions/module-06 --ai --provider openai
```

#### OpenAI-Compatible APIs

Use `openai-chat` for custom providers or local servers that expose a
`/v1/chat/completions` endpoint.

Set:

```bash
export AI_GRADER_PROVIDER="openai-chat"
export AI_GRADER_BASE_URL="https://provider.example.com/v1"
export AI_GRADER_API_KEY="your_api_key_here"
export AI_GRADER_MODEL="provider-model-name"
```

Run:

```bash
./grade 06 --submission submissions/module-06 --ai
```

For local OpenAI-compatible servers that do not require a real key, set a dummy
value:

```bash
export AI_GRADER_API_KEY="local"
```

#### Named OpenAI-Compatible Providers

Most hosted inference providers use the OpenAI chat-completions schema but a
different base URL and API key. The grader has presets for the common ones:

| Provider | Base URL | API key env var |
| --- | --- | --- |
| `groq` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` |
| `cerebras` | `https://api.cerebras.ai/v1` | `CEREBRAS_API_KEY` |
| `openrouter` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| `fireworks` | `https://api.fireworks.ai/inference/v1` | `FIREWORKS_API_KEY` |
| `together` | `https://api.together.ai/v1` | `TOGETHER_API_KEY` |
| `baseten` | `https://inference.baseten.co/v1` | `BASETEN_API_KEY` |

Examples:

```bash
export GROQ_API_KEY="your_key"
./grade 06 --submission submissions/module-06 --ai --provider groq --model llama-3.3-70b-versatile
```

```bash
export CEREBRAS_API_KEY="your_key"
./grade 06 --submission submissions/module-06 --ai --provider cerebras --model llama3.1-8b
```

```bash
export OPENROUTER_API_KEY="your_key"
./grade 06 --submission submissions/module-06 --ai --provider openrouter --model openai/gpt-4o-mini
```

```bash
export FIREWORKS_API_KEY="your_key"
./grade 06 --submission submissions/module-06 --ai --provider fireworks --model accounts/fireworks/models/llama-v3p1-70b-instruct
```

```bash
export TOGETHER_API_KEY="your_key"
./grade 06 --submission submissions/module-06 --ai --provider together --model meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8
```

```bash
export BASETEN_API_KEY="your_key"
./grade 06 --submission submissions/module-06 --ai --provider baseten --model deepseek-ai/DeepSeek-V4-Pro
```

Provider-neutral fallback:

```bash
export AI_GRADER_API_KEY="your_key"
./grade 06 --submission submissions/module-06 --ai --provider groq --model provider-model-name
```

Override a provider base URL when needed:

```bash
export GROQ_BASE_URL="https://api.groq.com/openai/v1"
export BASETEN_BASE_URL="https://model-your_model_id.api.baseten.co/v1"
```

OpenRouter optionally accepts attribution headers:

```bash
export OPENROUTER_HTTP_REFERER="https://your-site.example"
export OPENROUTER_APP_TITLE="AI Engineering Course Grader"
```

#### Anthropic Messages API

Set:

```bash
export ANTHROPIC_API_KEY="your_api_key_here"
```

Run:

```bash
./grade 06 --submission submissions/module-06 --ai --provider anthropic --model your-anthropic-model
```

#### Shared Environment Variables

These work across provider modes:

```bash
export AI_GRADER_PROVIDER="openai"
export AI_GRADER_MODEL="gpt-5.2"
export AI_GRADER_API_KEY="provider_api_key"
export AI_GRADER_BASE_URL="https://provider.example.com/v1"
```

`AI_GRADER_API_KEY` is a provider-neutral fallback. Provider-specific variables
such as `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` also work.

Check that a variable is available:

```bash
echo "$OPENAI_API_KEY"
```

For a persistent local setup, add the export line to your shell profile, such as
`~/.zshrc`, then open a new terminal or run:

```bash
source ~/.zshrc
```

Do not commit API keys to this repository.

### 5. Run AI Grading

Run:

```bash
./grade 06 --submission submissions/module-06 --ai
```

You can use either the module number:

```bash
./grade 06 --submission submissions/module-06 --ai
```

or the full module folder name:

```bash
./grade 06-attention-transformers --submission submissions/module-06 --ai
```

The AI grader sends:

- the module `README.md`
- the module `exercises.md`
- the module `projects.md`
- the module submodule READMEs
- the readable files in your submission folder

It returns:

- total score out of 20
- category scores out of 4
- strengths
- gaps
- required fixes
- optional stretch work
- one next-step plan

### 6. Choose a Model

The default model comes from `AI_GRADER_MODEL` if set, otherwise the grader uses
the default in [utils/grading/grader.py](utils/grading/grader.py).

Temporary override for one command:

```bash
./grade 06 --submission submissions/module-06 --ai --model gpt-5.2
```

Shell-level override:

```bash
export AI_GRADER_MODEL="gpt-5.2"
./grade 06 --submission submissions/module-06 --ai
```

### 7. Grade the Current Folder

If `grade` is available on your `PATH`, you can run it from inside a module
folder:

```bash
cd 06-attention-transformers
grade --ai
```

The grader infers the module from the current directory and treats the current
directory as the submission.

Without changing `PATH`, run the wrapper by relative path:

```bash
cd 06-attention-transformers
../grade --ai
```

If your project folder is outside the course module tree, pass the module
explicitly:

```bash
grade 06 --submission path/to/project --ai
```

### 8. Grade One File

Use `--file` as an alias for `--submission`:

```bash
./grade 02 --file path/to/answer.py --ai
```

This sends only that file, plus the selected module context, to the AI grader.

### 9. Inline Comments

Use `--comments` to ask the grader for line-anchored comments:

```bash
./grade 02 --file path/to/answer.py --ai --comments
```

The grader adds line numbers to the submitted file content before sending it to
the model. The review asks for comments in this style:

```text
path/to/answer.py:17
severity: required
comment: Explain the missing edge case and how to fix it.
```

By default, comment mode prints the review and writes it to:

```text
.grade/inline-comments.md
```

The `.grade/` folder is ignored by Git because it is generated review output.

Use `--output` to choose a different destination:

```bash
./grade 02 --file path/to/answer.py --ai --comments --output reviews/answer-review.md
```

The grader does not edit the submitted file. It leaves review comments in a
separate Markdown file so the student's work stays unchanged.

### 10. Manual AI Review Fallback

If you do not want the script to call the API directly, generate a review prompt:

```bash
./grade prompt 06 --submission submissions/module-06 > grading-prompt.md
```

Then paste `grading-prompt.md` into an AI assistant manually.

This is useful when:

- you want to inspect exactly what context will be sent
- API access is unavailable
- you want to use a different review tool

For a prompt that requests inline comments:

```bash
./grade prompt 06 --submission submissions/module-06 --comments > grading-prompt.md
```

## About `/grade`

A literal `/grade` command is usually an editor or AI-assistant slash command,
not a normal shell command. This repository provides the shell command
`./grade`. To get close to the desired workflow:

```bash
export PATH="/path/to/attention_learning:$PATH"
cd 06-attention-transformers
grade --ai --comments
```

If your editor or agent supports custom slash commands, configure `/grade` to run
one of these shell commands:

```bash
grade --ai --comments
grade 06 --submission path/to/project --ai --comments
grade 02 --file path/to/answer.py --ai --comments
```

## Troubleshooting

### API Key Is Not Set

The provider key is missing from the current shell session.

For OpenAI:

```bash
export OPENAI_API_KEY="your_api_key_here"
```

For Anthropic:

```bash
export ANTHROPIC_API_KEY="your_api_key_here"
```

For named OpenAI-compatible providers, set the matching key, for example:

```bash
export GROQ_API_KEY="your_api_key_here"
export OPENROUTER_API_KEY="your_api_key_here"
export FIREWORKS_API_KEY="your_api_key_here"
```

For provider-neutral setup:

```bash
export AI_GRADER_API_KEY="your_api_key_here"
```

Then rerun the AI grading command.

### I Am Not Sure What Command To Run

Run:

```bash
./grade
```

From the repository root, this prints common commands and the module list.

### `Submission path does not exist`

The folder path is wrong or the submission has not been created yet.

Check:

```bash
ls submissions/module-06
```

Then rerun with the correct path.

### `AI grader API request failed: 401`

The API key is missing, invalid, expired, or not available to the shell running
the command.

Check:

```bash
echo "$OPENAI_API_KEY"
```

Then set a valid key and rerun.

### `AI grader API request failed: 429`

The request was rate limited or the account does not have enough available
quota. Wait and retry, or use a different configured account.

### Wrong Provider or Base URL

If the API returns a 404 or a provider-specific schema error, check that provider
mode and base URL match.

For OpenAI-compatible chat-completions APIs:

```bash
export AI_GRADER_PROVIDER="openai-chat"
export AI_GRADER_BASE_URL="https://provider.example.com/v1"
```

The grader appends `/chat/completions` to `AI_GRADER_BASE_URL`.

### The AI Grade Missed Important Work

The grader can only review files it can read. Make sure your submission includes
plain-text evidence:

- a `README.md` explaining what you built
- commands and expected outputs
- code files
- tests or assertions
- result logs or measurements

If important work is only in screenshots, notebooks with hidden outputs, or
binary files, summarize it in Markdown.

## What Local Mode Checks

Local mode is deterministic and does not call any API.

It checks for evidence:

- readable files
- written explanation
- implementation files
- tests or assertions
- results or measurements

Local mode cannot judge deep conceptual quality. Use AI mode or human review for that.

## What AI Mode Grades

AI mode reads:

- the module `README.md`
- the module `exercises.md`
- the module `projects.md`
- the module submodule READMEs
- the submitted files

It grades:

- conceptual understanding
- implementation evidence
- measurement/evaluation
- engineering communication
- module-specific completeness

## Suggested Submission Layout

For each module, a submission folder should contain:

```text
submission/
|-- README.md
|-- code/
|-- tests/
|-- results/
`-- notes.md
```

At minimum, include:

- what you built
- commands to run it
- expected output
- tests or assertions
- results or measurements
- known gaps
