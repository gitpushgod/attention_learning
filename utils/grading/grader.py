#!/usr/bin/env python3
"""Course grader for the AI and ML engineering curriculum.

The grader has two modes:

- local mode: deterministic rubric and structure checks with no network
- ai mode: sends module context and a submission to a configured model API

Local mode is intentionally conservative. It cannot judge conceptual quality, but it
does catch missing evidence and produces a useful rubric before AI review.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


MODULE_RE = re.compile(r"^\d\d-[a-z0-9-]+$")
SUBMODULE_RE = re.compile(r"^\d\d-[a-z0-9-]+$")


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for candidate in [current.parent, *current.parents]:
        if (candidate / "README.md").exists() and any(
            child.is_dir() and MODULE_RE.match(child.name)
            for child in candidate.iterdir()
        ):
            return candidate
    raise RuntimeError("Could not locate course repository root.")


ROOT = find_repo_root()
DEFAULT_MODEL = os.environ.get("AI_GRADER_MODEL", "gpt-5.2")
DEFAULT_PROVIDER = os.environ.get("AI_GRADER_PROVIDER", "openai")
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
MAX_FILE_CHARS = 16_000
MAX_TOTAL_CHARS = 80_000
READABLE_SUFFIXES = {".md", ".txt", ".py", ".json", ".jsonl", ".yaml", ".yml", ".csv"}
PROVIDER_ALIASES = {
    "base-ten": "baseten",
    "open-router": "openrouter",
    "together-ai": "together",
}
PROVIDER_CONFIGS = {
    "openai": {
        "kind": "responses",
        "base_url": "https://api.openai.com/v1",
        "keys": ["AI_GRADER_API_KEY", "OPENAI_API_KEY"],
    },
    "openai-chat": {
        "kind": "chat",
        "base_url": "https://api.openai.com/v1",
        "keys": ["AI_GRADER_API_KEY", "OPENAI_API_KEY"],
    },
    "anthropic": {
        "kind": "anthropic",
        "base_url": "https://api.anthropic.com",
        "keys": ["AI_GRADER_API_KEY", "ANTHROPIC_API_KEY"],
    },
    "groq": {
        "kind": "chat",
        "base_url": "https://api.groq.com/openai/v1",
        "keys": ["AI_GRADER_API_KEY", "GROQ_API_KEY"],
    },
    "cerebras": {
        "kind": "chat",
        "base_url": "https://api.cerebras.ai/v1",
        "keys": ["AI_GRADER_API_KEY", "CEREBRAS_API_KEY"],
    },
    "openrouter": {
        "kind": "chat",
        "base_url": "https://openrouter.ai/api/v1",
        "keys": ["AI_GRADER_API_KEY", "OPENROUTER_API_KEY"],
    },
    "fireworks": {
        "kind": "chat",
        "base_url": "https://api.fireworks.ai/inference/v1",
        "keys": ["AI_GRADER_API_KEY", "FIREWORKS_API_KEY"],
    },
    "together": {
        "kind": "chat",
        "base_url": "https://api.together.ai/v1",
        "keys": ["AI_GRADER_API_KEY", "TOGETHER_API_KEY"],
    },
    "baseten": {
        "kind": "chat",
        "base_url": "https://inference.baseten.co/v1",
        "keys": ["AI_GRADER_API_KEY", "BASETEN_API_KEY"],
    },
}
PROVIDER_CHOICES = sorted({*PROVIDER_CONFIGS, *PROVIDER_ALIASES})


@dataclass(frozen=True)
class Module:
    path: Path

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def title(self) -> str:
        readme = self.path / "README.md"
        if not readme.exists():
            return self.name
        for line in readme.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("# "):
                return line[2:].strip()
        return self.name

    @property
    def submodules(self) -> list[Path]:
        return sorted(
            child
            for child in self.path.iterdir()
            if child.is_dir() and SUBMODULE_RE.match(child.name)
        )


def find_modules() -> list[Module]:
    return [
        Module(path)
        for path in sorted(ROOT.iterdir())
        if path.is_dir() and MODULE_RE.match(path.name)
    ]


def resolve_module(name: str) -> Module:
    modules = find_modules()
    for module in modules:
        if module.name == name or module.name.startswith(f"{name}-"):
            return module
    valid = ", ".join(module.name for module in modules)
    raise SystemExit(f"Unknown module '{name}'. Valid modules: {valid}")


def infer_module(value: str | None, submission: Path | None = None) -> Module:
    if value:
        return resolve_module(value)

    candidates: list[Path] = []
    if submission is not None:
        candidates.append(submission.resolve())
        candidates.extend(submission.resolve().parents)
    candidates.append(Path.cwd().resolve())
    candidates.extend(Path.cwd().resolve().parents)

    modules = find_modules()
    for candidate in candidates:
        for module in modules:
            try:
                candidate.relative_to(module.path.resolve())
            except ValueError:
                continue
            return module

    valid = ", ".join(module.name for module in modules)
    raise SystemExit(
        "Could not infer module from the current directory or submission path. "
        f"Pass one explicitly, for example: grade 06 --submission PATH. Valid modules: {valid}"
    )


def is_repo_root(path: Path) -> bool:
    return path.resolve() == ROOT.resolve()


def short_module(module: Module) -> str:
    return f"{module.name}: {module.title}"


def print_quick_start() -> int:
    print("AI and ML Engineering Course Grader\n")
    print("Common commands:")
    print("  ./grade scan")
    print("  ./grade list")
    print("  ./grade doctor")
    print("  ./grade 02 --submission path/to/submission")
    print("  ./grade 02 --file path/to/answer.py --ai --comments")
    print("\nFrom inside a module folder:")
    print("  ../grade")
    print("  ../grade --ai --comments")
    print("\nModules:")
    for module in find_modules():
        print(f"  {short_module(module)}")
    return 0


def read_limited(path: Path, max_chars: int = MAX_FILE_CHARS) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[TRUNCATED]\n"


def markdown_headings(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.startswith("#")]


def module_context(module: Module) -> str:
    chunks: list[str] = []
    total = 0
    files = [module.path / "README.md", module.path / "exercises.md", module.path / "projects.md"]
    files += [sub / "README.md" for sub in module.submodules]
    for path in files:
        if not path.exists():
            continue
        rel = path.relative_to(ROOT)
        body = read_limited(path)
        chunk = f"\n\n--- FILE: {rel} ---\n{body}"
        if total + len(chunk) > MAX_TOTAL_CHARS:
            chunks.append("\n\n[COURSE CONTEXT TRUNCATED]\n")
            break
        chunks.append(chunk)
        total += len(chunk)
    return "".join(chunks)


def numbered_text(text: str) -> str:
    return "\n".join(f"{idx:>5}: {line}" for idx, line in enumerate(text.splitlines(), start=1))


def submission_context(path: Path, *, line_numbers: bool = False) -> str:
    if not path.exists():
        raise SystemExit(f"Submission path does not exist: {path}")
    files: list[Path]
    if path.is_file():
        files = [path]
    else:
        files = [
            p
            for p in sorted(path.rglob("*"))
            if p.is_file()
            and ".git" not in p.parts
            and "__pycache__" not in p.parts
            and p.suffix.lower() in READABLE_SUFFIXES
        ]

    chunks: list[str] = []
    total = 0
    for file_path in files:
        rel = file_path.relative_to(path) if path.is_dir() else file_path.name
        body = read_limited(file_path)
        if line_numbers:
            body = numbered_text(body)
        chunk = f"\n\n--- SUBMISSION FILE: {rel} ---\n{body}"
        if total + len(chunk) > MAX_TOTAL_CHARS:
            chunks.append("\n\n[SUBMISSION CONTEXT TRUNCATED]\n")
            break
        chunks.append(chunk)
        total += len(chunk)
    if not chunks:
        return "[No readable submission files found.]"
    return "".join(chunks)


def local_scan() -> int:
    modules = find_modules()
    print(f"Found {len(modules)} modules\n")
    issues = 0
    for module in modules:
        missing = [
            name
            for name in ["README.md", "exercises.md", "projects.md"]
            if not (module.path / name).exists()
        ]
        sub_count = len(module.submodules)
        status = "ok" if not missing and sub_count else "needs attention"
        if missing or not sub_count:
            issues += 1
        print(f"{module.name}: {module.title}")
        print(f"  status: {status}")
        print(f"  submodules: {sub_count}")
        if missing:
            print(f"  missing: {', '.join(missing)}")
    return 1 if issues else 0


def rubric_text(module: Module) -> str:
    return f"""# Grading Rubric: {module.title}

Score each category from 0 to 4.

1. Conceptual understanding
   - 0: no clear explanation
   - 1: mostly copied terms
   - 2: partial explanation with gaps
   - 3: correct explanation with useful examples
   - 4: first-principles explanation with tradeoffs and failure modes

2. Implementation evidence
   - 0: no implementation
   - 1: incomplete or non-running fragments
   - 2: basic implementation but weak checks
   - 3: working implementation with tests/assertions
   - 4: working implementation, tests, edge cases, and clear structure

3. Measurement or evaluation
   - 0: no measurement
   - 1: vague claims
   - 2: one result with limited context
   - 3: reproducible measurement with setup details
   - 4: measurement plus interpretation, limits, and next experiment

4. Engineering communication
   - 0: hard to follow
   - 1: missing commands or assumptions
   - 2: understandable but incomplete
   - 3: clear commands, results, and notes
   - 4: clear enough for another engineer to reproduce and review

5. Module-specific completeness
   - 0: ignores module goals
   - 1: addresses only one small part
   - 2: covers main exercise or project but misses important submodules
   - 3: covers most submodules and at least one project
   - 4: covers all relevant submodules, exercises, project evidence, and reflection

Recommended result labels:

- 0-8: redo
- 9-13: incomplete
- 14-17: passing
- 18-20: strong

Reviewer should return:

- total score
- category scores
- specific strengths
- specific gaps
- required fixes
- optional stretch work
"""


def local_grade(module: Module, submission: Path | None, *, show_rubric: bool = False) -> int:
    print(f"Module: {short_module(module)}")
    if show_rubric:
        print()
        print(rubric_text(module))
    else:
        print(f"Rubric: ./grade rubric {module.name[:2]}")
    if submission is None:
        print("No submission path provided. Use --submission PATH to check evidence files.")
        return 0

    score = 0
    checks: list[tuple[str, bool, str]] = []
    files = list(submission.rglob("*")) if submission.is_dir() else [submission]
    readable = [
        p
        for p in files
        if p.is_file() and p.suffix.lower() in READABLE_SUFFIXES
    ]
    text_files = [p for p in readable if p.suffix.lower() in {".md", ".txt"}]
    code_files = [p for p in readable if p.suffix.lower() == ".py"]
    test_like = [p for p in readable if "test" in p.name.lower() or "assert" in read_limited(p, 2_000)]
    result_like = [
        p
        for p in readable
        if any(word in read_limited(p, 4_000).lower() for word in ["result", "benchmark", "loss", "metric", "latency", "score"])
    ]

    checks.append(("has readable files", bool(readable), f"{len(readable)} readable files"))
    checks.append(("has written explanation", bool(text_files), f"{len(text_files)} text/markdown files"))
    checks.append(("has implementation evidence", bool(code_files), f"{len(code_files)} Python files"))
    checks.append(("has tests or assertions", bool(test_like), f"{len(test_like)} files mention tests/assertions"))
    checks.append(("has results or measurements", bool(result_like), f"{len(result_like)} files mention results/metrics"))

    print(f"Submission: {submission}")
    print("\nLocal evidence checks:")
    for label, ok, detail in checks:
        print(f"  {'PASS' if ok else 'WARN'} {label}: {detail}")
        if ok:
            score += 1
    print(f"\nLocal evidence score: {score}/5")
    print("Use --ai for conceptual grading when a provider API key is configured.")
    return 0 if score >= 3 else 1


def ai_prompt(module: Module, submission: Path, *, comments: bool = False) -> str:
    comment_instructions = ""
    if comments:
        comment_instructions = """

Also include an "Inline Comments" section.

For each inline comment:
- cite the exact submitted file path and line number as `path:line`
- quote only the short relevant snippet if needed
- explain the issue or improvement
- label severity as `required`, `suggestion`, or `praise`

Focus inline comments on the highest-value feedback. Do not comment on every line.
"""

    return f"""You are grading a student's work for an AI and ML engineering course.

Grade strictly but constructively. Use only the provided module context and submission.

Return markdown with:

1. Total score out of 20
2. Category scores out of 4 for:
   - conceptual understanding
   - implementation evidence
   - measurement/evaluation
   - engineering communication
   - module-specific completeness
3. Strengths
4. Gaps
5. Required fixes
6. Optional stretch work
7. One concise next-step plan
{comment_instructions}

Do not invent evidence that is not in the submission.

{rubric_text(module)}

COURSE MODULE CONTEXT:
{module_context(module)}

STUDENT SUBMISSION:
{submission_context(submission, line_numbers=comments)}
"""


def extract_response_text(payload: dict) -> str:
    if isinstance(payload.get("output_text"), str):
        return payload["output_text"]

    parts: list[str] = []
    for item in payload.get("output", []):
        for content in item.get("content", []):
            if isinstance(content.get("text"), str):
                parts.append(content["text"])
            elif isinstance(content.get("output_text"), str):
                parts.append(content["output_text"])
    return "\n".join(parts) if parts else json.dumps(payload, indent=2)


def normalize_provider(provider: str) -> str:
    normalized = PROVIDER_ALIASES.get(provider, provider)
    if normalized not in PROVIDER_CONFIGS:
        valid = ", ".join(PROVIDER_CHOICES)
        raise SystemExit(f"Unknown provider '{provider}'. Valid providers: {valid}")
    return normalized


def provider_config(provider: str) -> dict[str, object]:
    return PROVIDER_CONFIGS[normalize_provider(provider)]


def provider_env_prefix(provider: str) -> str:
    return normalize_provider(provider).replace("-", "_").upper()


def provider_base_url(provider: str) -> str:
    provider = normalize_provider(provider)
    config = provider_config(provider)
    env_prefix = provider_env_prefix(provider)
    return (
        os.environ.get(f"{env_prefix}_BASE_URL")
        or os.environ.get("AI_GRADER_BASE_URL")
        or str(config["base_url"])
    ).rstrip("/")


def provider_endpoint(provider: str) -> str:
    provider = normalize_provider(provider)
    config = provider_config(provider)
    kind = config["kind"]
    base_url = provider_base_url(provider)
    if kind == "responses":
        return f"{base_url}/responses"
    if kind == "anthropic":
        return f"{base_url}/v1/messages"
    return f"{base_url}/chat/completions"


def require_api_key(provider: str) -> str:
    provider = normalize_provider(provider)
    key_names = provider_config(provider)["keys"]
    for name in key_names:
        value = os.environ.get(str(name))
        if value:
            return value
    joined = " or ".join(str(name) for name in key_names)
    raise SystemExit(f"{joined} is not set. Run local mode or export an API key.")


def call_openai_responses(prompt: str, model: str, provider: str = "openai") -> str:
    api_key = require_api_key(provider)
    body = json.dumps({"model": model, "input": prompt}).encode("utf-8")
    request = urllib.request.Request(
        provider_endpoint(provider),
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    return perform_json_request(request)


def chat_headers(provider: str, api_key: str) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if normalize_provider(provider) == "openrouter":
        referer = os.environ.get("OPENROUTER_HTTP_REFERER")
        title = os.environ.get("OPENROUTER_APP_TITLE")
        if referer:
            headers["HTTP-Referer"] = referer
        if title:
            headers["X-Title"] = title
    return headers


def call_openai_chat(prompt: str, model: str, provider: str = "openai-chat") -> str:
    api_key = require_api_key(provider)
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a strict but constructive course grader."},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        provider_endpoint(provider),
        data=body,
        method="POST",
        headers=chat_headers(provider, api_key),
    )
    return perform_json_request(request)


def call_anthropic(prompt: str, model: str) -> str:
    api_key = require_api_key("anthropic")
    body = json.dumps(
        {
            "model": model,
            "max_tokens": int(os.environ.get("AI_GRADER_MAX_TOKENS", "4096")),
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        provider_endpoint("anthropic"),
        data=body,
        method="POST",
        headers={
            "x-api-key": api_key,
            "anthropic-version": os.environ.get("ANTHROPIC_VERSION", "2023-06-01"),
            "Content-Type": "application/json",
        },
    )
    return perform_json_request(request)


def extract_chat_text(payload: dict) -> str:
    choices = payload.get("choices", [])
    if choices:
        message = choices[0].get("message", {})
        if isinstance(message.get("content"), str):
            return message["content"]
    return json.dumps(payload, indent=2)


def extract_anthropic_text(payload: dict) -> str:
    parts: list[str] = []
    for item in payload.get("content", []):
        if isinstance(item.get("text"), str):
            parts.append(item["text"])
    return "\n".join(parts) if parts else json.dumps(payload, indent=2)


def perform_json_request(request: urllib.request.Request) -> str:
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"AI grader API request failed: {exc.code}\n{detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"AI grader API request failed: {exc}") from exc

    url = request.full_url
    if "/chat/completions" in url:
        return extract_chat_text(payload)
    if "anthropic.com" in url or "/v1/messages" in url:
        return extract_anthropic_text(payload)
    return extract_response_text(payload)


def call_model(provider: str, prompt: str, model: str) -> str:
    provider = normalize_provider(provider)
    kind = provider_config(provider)["kind"]
    if kind == "responses":
        return call_openai_responses(prompt, model, provider)
    if kind == "chat":
        return call_openai_chat(prompt, model, provider)
    if kind == "anthropic":
        return call_anthropic(prompt, model)
    raise SystemExit(f"Unknown provider kind '{kind}' for provider '{provider}'.")


def write_review_output(text: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text.rstrip() + "\n", encoding="utf-8")
    print(f"\nWrote review to {output}")


def ai_grade(module: Module, submission: Path, model: str, provider: str, *, comments: bool = False, output: Path | None = None) -> int:
    print(f"Module: {short_module(module)}")
    print(f"Submission: {submission}")
    print(f"Provider: {provider}")
    print(f"Model: {model}")
    if comments:
        print("Comments: enabled")
    print()
    prompt = ai_prompt(module, submission, comments=comments)
    text = call_model(provider, prompt, model)
    print(text)
    if output is None and comments:
        output = Path(".grade/inline-comments.md")
    if output is not None:
        write_review_output(text, output)
    return 0


def print_prompt(module: Module, submission: Path, *, comments: bool = False) -> int:
    print(ai_prompt(module, submission, comments=comments))
    return 0


def list_modules() -> int:
    for module in find_modules():
        print(f"{module.name}: {module.title}")
        for sub in module.submodules:
            title = sub.name
            readme = sub / "README.md"
            if readme.exists():
                headings = markdown_headings(readme.read_text(encoding="utf-8", errors="replace"))
                if headings:
                    title = headings[0].lstrip("# ").strip()
            print(f"  - {sub.name}: {title}")
    return 0


def api_key_names(provider: str) -> list[str]:
    return [str(name) for name in provider_config(provider)["keys"]]


def has_any_env(names: list[str]) -> bool:
    return any(bool(os.environ.get(name)) for name in names)


def doctor(provider: str, model: str) -> int:
    provider = normalize_provider(provider)
    print("Grader setup check\n")
    issues = 0

    checks = [
        ("repo root", ROOT.exists(), str(ROOT)),
        ("modules found", bool(find_modules()), f"{len(find_modules())} modules"),
        ("root wrapper", (ROOT / "grade").exists(), str(ROOT / "grade")),
        ("utility implementation", (ROOT / "utils/grading/grader.py").exists(), "utils/grading/grader.py"),
    ]

    for label, ok, detail in checks:
        print(f"{'PASS' if ok else 'WARN'} {label}: {detail}")
        if not ok:
            issues += 1

    key_names = api_key_names(provider)
    key_ok = has_any_env(key_names)
    print(f"{'PASS' if key_ok else 'WARN'} provider key: {' or '.join(key_names)}")

    print(f"Provider: {provider}")
    print(f"Model: {model}")
    kind = provider_config(provider)["kind"]
    if kind == "chat":
        print(f"Chat completions URL: {provider_endpoint(provider)}")
    elif kind == "anthropic":
        print(f"Anthropic messages URL: {provider_endpoint(provider)}")
    else:
        print(f"Responses URL: {provider_endpoint(provider)}")

    print()
    if issues:
        print("Doctor found setup issues.")
        return 1
    if not key_ok:
        print("Doctor checks passed for local grading. Configure an API key before AI grading.")
        return 0
    print("Doctor checks passed.")
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grade course exercises and projects.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("scan", help="Check course module structure.")
    subparsers.add_parser("list", help="List modules and submodules.")

    doctor_parser = subparsers.add_parser("doctor", help="Check grader setup and provider configuration.")
    doctor_parser.add_argument("--provider", choices=PROVIDER_CHOICES, default=DEFAULT_PROVIDER)
    doctor_parser.add_argument("--model", default=DEFAULT_MODEL)

    rubric_parser = subparsers.add_parser("rubric", help="Print a module rubric.")
    rubric_parser.add_argument("module", help="Module number or folder name, e.g. 06 or 06-attention-transformers")

    prompt_parser = subparsers.add_parser("prompt", help="Print an AI grading prompt for manual use.")
    prompt_parser.add_argument("module", nargs="?")
    prompt_parser.add_argument("--submission", "--file", required=True, type=Path)
    prompt_parser.add_argument("--comments", action="store_true", help="Ask for path:line inline comments.")

    grade_parser = subparsers.add_parser("grade", help="Grade a submission locally or with AI.")
    grade_parser.add_argument("module", nargs="?")
    grade_parser.add_argument("--submission", "--file", type=Path, default=Path.cwd())
    grade_parser.add_argument("--ai", action="store_true", help="Use a configured model API.")
    grade_parser.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        default=DEFAULT_PROVIDER,
        help="Model API provider. Use openai-chat with AI_GRADER_BASE_URL for custom OpenAI-compatible APIs.",
    )
    grade_parser.add_argument("--model", default=DEFAULT_MODEL)
    grade_parser.add_argument("--comments", action="store_true", help="Ask for path:line inline comments.")
    grade_parser.add_argument("--output", type=Path, help="Write AI review markdown to this path.")
    grade_parser.add_argument("--show-rubric", action="store_true", help="Print the full rubric before local checks.")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "scan":
        return local_scan()
    if args.command == "list":
        return list_modules()
    if args.command == "doctor":
        return doctor(args.provider, args.model)
    if args.command == "rubric":
        print(rubric_text(resolve_module(args.module)))
        return 0
    if args.command == "prompt":
        return print_prompt(infer_module(args.module, args.submission), args.submission, comments=args.comments)
    if args.command == "grade":
        if args.module is None and is_repo_root(Path.cwd()) and is_repo_root(args.submission):
            return print_quick_start()
        module = infer_module(args.module, args.submission)
        if args.ai:
            return ai_grade(
                module,
                args.submission,
                args.model,
                args.provider,
                comments=args.comments,
                output=args.output,
            )
        if args.comments:
            print("Inline comments require --ai. Running local evidence checks only.\n")
        return local_grade(module, args.submission, show_rubric=args.show_rubric)

    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
