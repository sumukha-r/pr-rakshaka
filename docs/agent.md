# v2: the agent

v1 is a fixed pipeline: pick the changed files, build one prompt per file, ask the model once, filter the answer. v2 lets the model **look before it decides**: it can read files, find the tests for a file, search the codebase for existing code and trace who calls a changed function, then answer. Everything it says still has to pass the v1 filters. v1 stays the default and is the baseline (git tag `v1.0`); the agent is an opt-in mode, measured against it on sealed test sets.

**Result in one line:** with a capable hosted model the agent keeps the true findings and drops most false alarms, at 4 to 8 times the time; with a small local model it does not help. Numbers and limits: [`evaluation/RESULTS.md`](../evaluation/RESULTS.md).

## How one review runs

```
PR diff ──► for each changed file / new function:
              prompt  ──►  model ──► tool call? ──yes──► run tool ──► result back to the model
                              ▲                                   │
                              └───────────────────────────────────┘
                              no tool call ──► final JSON ──► filters ──► findings
```

The loop (`src/agent/loop.py`) stops when the model answers or a budget runs out (steps, tool calls, tokens, seconds); it then asks once for a best final answer without tools. A reply that is not valid JSON gets one repair turn. If a check requires looking (`min_tool_calls`), an answer with no tool use is sent back once with "look first".

The same loop also exists as a LangGraph state machine (`src/agent/graph.py`: `gate → model → tools → finish`). Select it with `AGENT_ENGINE=langgraph`. Tests run 13 scripted conversations through both engines and require identical answers, traces and messages, so the graph is a different way of writing the same agent, not a different agent.

## Tools (`src/agent/tools.py`)

| Tool | What it does |
|---|---|
| `read_file` | Read a file at the PR's last commit (`head`) or just before it (`base`); `pattern` returns only matching lines |
| `find_tests` | Test files that probably cover a source file; a lead, not proof |
| `pr_context` | Title, description, changed files |
| `search_code` | Keyword search over the code index (before the PR) |
| `find_similar` | Semantic search over the same index: "does something like this already exist?" |
| `find_callers` | Where a function is called, so a hot-path claim can be checked against real callers |
| `pr_comments` | Live reviews only; absent in evaluation |

Tools only read. Nothing writes to GitHub and no PR code is ever run.

## Guard rails

- **Evidence-only, as in v1.** A finding must quote a line the PR adds, pass the substance gate and stay within the per-file cap.
- **Citations must be real.** For reuse, the model may only cite an existing function that a tool or the starting points actually showed it.
- **Pinned reads.** `ref` can only be `head` or `base`, so in an evaluation the agent can never read the fix.
- **No comments in evaluation.** A reviewer's comment is the label; `pr_comments` does not exist in that mode.
- **Untrusted data.** PR text and tool output are wrapped as data, closing tags inside them are neutralised, and the system prompt says never to follow instructions found there.
- **Budgets, caching, retries.** Commit-addressed GitHub reads are cached on disk, identical tool calls are not repeated, rate limits and overloads are retried, and a malformed tool call is reported back to the model.
- **Fallback.** For live use a failed agent can fall back to the v1 check. In evaluation the fallback is off, so a failure shows as "not run", not as a v1 result.

## What the agent does per check

- **Missing tests:** the v1 rules plus stricter ones: a test counts only if it exercises the new behaviour, and to say "covered" the model must quote the test name and its assertion line.
- **Reuse:** exact copies are reported without a model, as in v1. For other new functions the agent starts from the closest existing code, then looks further with `find_similar`, `search_code` and `read_file`.
- **Smell (`agent-m3`):** the v1 smell prompt plus `find_callers`. The prompt names the functions the diff changes and the model must check their callers before answering.

## Running and measuring

```
python -m src.agent.smoke <PR URL> --provider remote          # does tool calling work on this model?
python -m evaluation.run_eval --split dev2 --provider remote --mode agent
python -m evaluation.run_eval --split dev2 --provider remote --mode agent-m3
python -m evaluation.score --split dev2 --providers remote remote-agent remote-agent-m3 --common
python -m src.agent.trace_view evaluation/runs/dev2/remote-agent-m3/traces -o traces.html
```

Modes: `pipeline` (v1), `agent` (missing tests and reuse as agents) and `agent-m3` (also the smell agent). Runs are saved under `evaluation/runs/<split>/<provider>[-agent|-agent-m3]/` with one trace per model turn and tool call. `trace_view` turns the traces into a single HTML page; a sample is in [`docs/traces/`](traces/). The score table adds seconds, tokens and tool calls per PR, so the cost of looking sits next to the accuracy.

## Limits

- Calls are sequential, so an agent review is slower and uses more tokens than v1 (about 23k tokens and 40 to 70 seconds per PR on a free hosted model).
- It needs a model that can call tools. Small local models can, but the loop does not make them better.
- The smell agent produced no valid finding on any sealed run; it is experimental.
- The agent is not wired into the web app, `main.py` or the GitHub Action, which run v1.
