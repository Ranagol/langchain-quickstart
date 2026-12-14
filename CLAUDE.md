# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A learning/scratch project for LangChain (v1.x). It is at the starting stage: the only code is a stub `main()` in `src/langchain_quickstart/__init__.py`. Expect to build it out incrementally.

- Python 3.11, managed with `uv` (build backend `uv_build`, src layout: package lives in `src/langchain_quickstart/`).
- Dependencies: `langchain>=1.6` and `langchain-openrouter`. Models are accessed through **OpenRouter**, not directly via OpenAI/Anthropic SDKs.
- `OPENROUTER_API_KEY` is read from `.env`. Nothing loads `.env` automatically yet (no `python-dotenv` dependency), so either export it in the shell or add loading code.

- LangSmith tracing is configured through `LANGSMITH_*` variables in `.env`: EU endpoint, agent ID `langchain-quickstart`, environment `local`. It uses agent addressing, so don't add `LANGSMITH_PROJECT`. LangChain traces automatically; scripts must call `wait_for_all_tracers()` before they exit, or the last traces are lost.
- Run scripts with `uv run --env-file .env <script>.py`. The system `python3` has no dependencies installed.

## Commands

```bash
uv sync                          # install/update the venv from uv.lock
uv run langchain-quickstart      # run the console script (calls langchain_quickstart:main)
uv add <package>                 # add a dependency (updates pyproject.toml + uv.lock)
```

No test, lint or format tooling is configured yet.

## Skills

LangChain agent skills are vendored in `.agents/skills/` (pinned in `skills-lock.json`, sourced from `langchain-ai/langchain-skills`) and symlinked into `.claude/skills/`. Use `langchain-build-agent` before writing LangChain/LangGraph/Deep Agents code, since the APIs change quickly. Don't edit the vendored skill files by hand.
