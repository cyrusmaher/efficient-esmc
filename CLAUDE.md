# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Code review workflow

The required commit-splitting + per-commit roborev review workflow is defined
globally in `~/.claude/CLAUDE.md` and applies here. In short: break work into
logical commits, run `/roborev-review <sha>` on each, and present/resolve
findings. roborev is configured to review with `codex` / `gpt-5.5` at `maximum`
reasoning (Codex effort `xhigh`).

This repo is already initialized for roborev (daemon + post-commit hook), so
commits are also auto-reviewed as a backstop.
