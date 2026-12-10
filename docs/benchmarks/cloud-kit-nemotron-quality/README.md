# Coding quality of Nemotron 3 Nano on the ring

> **Scope.** This folder keeps the experiment's own scenario makers, summarizers and scorers. The launch, staging and readiness scripts that provisioned the rented machines are not published; the README still names them where it describes what was run.

The question (the owner, 2026-11-26, before building a coding agent tool on the ring): does the model program well enough, and do the ring's approximations change that?

- `tasks.py`: 16 small programming tasks with tests (written for this check, each test run against a reference solution before use) and 4 first moves of a coding agent with five tools (graded: a well-formed call of a right tool with the right values).
- `make_scenarios.py`: the 40 scenarios (each task as the reference, the BF16 share on the 4-byte wire, and as the product, the integer stack on the 8-bit wire), in the model's own conversation format with thinking on, ending at `<|im_end|>` or after 1,200 tokens (`"stop"`).
  The format is rebuilt from the checkpoint's `chat_template.jinja` (huggingface.co, `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`, revision bf77c317..., 10,504 bytes, SHA-256 ab7813c3...; not committed); the text after the tools' list was compared with the file word for word.
- `grade.py RESULTS OUT` collects the answers and writes all their code to `OUT/code.py.txt` for reading; `--run` then runs each programming answer with its tests (`python -I`, a fresh folder, 20 s). Read the code first: it is the model's.

**What it cannot say:** one turn only (the ring runs a fixed list of scenarios), so no multi-step agent work; 20 tasks are few and small; greedy answers (no sampling).

First run (2026-11-26): [PERF-243](../performance-index.md), [answers](../nemotron-nano-quality-answers.txt). Tests executed on 2026-11-27: 11 of 16 passed by both ([grades](../nemotron-nano-quality-grades.json)).
