# Architecture - pr-rakshaka

## What it is

pr-rakshaka is an LLM-powered pull request reviewer. It takes a GitHub PR URL, reads the actual code diff, and makes intelligent judgments about three critical review concerns, not with regex rules, but with a language model that understands what the code does and why.

The LLM is the brain of the system, not a formatter bolted on at the end.

---

## How it works end-to-end

```mermaid
flowchart TD
    A["🔗 GitHub PR URL\ne.g. github.com/org/repo/pull/42"]

    A --> B["📥 pr_parser.py — PR Ingestion\nGitHub REST API · extracts unified diff patches\nreturns PullRequest + PRFile dataclasses"]

    B --> C["🧠 RAG Context Builder — Codebase Memory\nChromaDB vector store · all-MiniLM-L6-v2 embeddings\nretrieves top-3 similar code chunks per changed file"]

    B --> D1
    B --> D2
    B --> D3
    C --> D2

    subgraph checks["⚙️ Three LLM checks (v1, default)  —  Groq, local Ollama or any OpenAI-compatible API"]
        D1["🧪 Check 1 · Missing Tests\nDid new logic get a test written?\nReads the test files the PR changes"]
        D2["♻️ Check 2 · Possible Reuse / Duplication\nDoes this already exist in the codebase?\nRAG context · cosine > 0.92 = duplication"]
        D3["🔥 Check 3 · Hot-path Smells\nN+1 I/O · repeated work in loops · quadratic scans · blocking calls in async\nPre-signal: radon complexity of the functions the diff touches"]
    end

    B -.->|"opt-in (evaluation, AGENT_ENGINE)"| AG
    subgraph agent["🤖 v2 agent (src/agent) — same three checks, model can look first"]
        AG["Loop or LangGraph graph: model ⇄ read-only tools\nread_file · find_tests · search_code · find_similar · find_callers\nbudgets · repeat memo · untrusted-data wrapping · trace"]
    end

    D1 --> E
    D2 --> E
    D3 --> E
    AG -.-> E

    E["🛡️ Evidence Aggregator — Hallucination Filter (src/llm/aggregator.py)\nEvery finding must quote a line the diff ADDS\nThen a quality gate drops bare-name and comment evidence and hedged smells\nApplied inside each check, then once more in main.py"]

    E --> F["📝 Report Generator\nDeterministic: renders only verified findings\nas a Markdown review comment (no extra LLM pass)"]

    F --> G["📊 Streamlit app · CLI · opt-in GitHub Action comment\nFindings + evidence snippets + diff viewer"]
```


---

## Module map

```
pr-rakshaka/
├── main.py                       # Runs the three checks, final evidence pass, writes the report (v1)
├── app.py                        # Streamlit web app (demo limits when DEMO_MODE=1)
├── requirements.txt              # Full install; requirements-action.txt is the light one for the Action
├── .env.example                  # Every environment variable, no secrets
│
├── src/
│   ├── ingestion/                # pr_parser.py (GitHub API → PullRequest/PRFile), diff_defs.py
│   ├── rag/                      # indexer.py (ChromaDB, per-commit collections), retriever.py, fingerprint.py
│   ├── checks/                   # v1 checks: missing_tests.py, reuse_detector.py, hot_path_smells.py, smell_catalog.py
│   ├── llm/                      # client.py (Groq / local / remote), prompts.py, aggregator.py (evidence filter), compare.py
│   ├── report/generator.py       # Deterministic Markdown report
│   ├── agent/                    # v2 (opt-in)
│   │   ├── loop.py               #   the agent loop: budgets, memo, repair, untrusted-data wrapping
│   │   ├── graph.py              #   the same loop as a LangGraph state machine (AGENT_ENGINE=langgraph)
│   │   ├── tools.py              #   read-only tools pinned to the PR's commits
│   │   ├── checks.py, prompts.py #   the three agent checks and their prompts
│   │   ├── llm.py, github.py, cache.py  # tool-calling client, GitHub reads, on-disk cache
│   │   ├── trace_view.py         #   saved traces → one HTML page
│   │   └── smoke.py              #   does tool calling work on this model?
│   ├── integrations/github_comment.py   # post or update one review comment on a PR
│   └── pipeline/nightly.py       # steps of the optional nightly maintenance job
│
├── airflow/dags/pr_rakshaka_nightly.py  # optional Airflow DAG over src/pipeline
├── .github/workflows/            # rakshaka-review.yml (reusable), rakshaka.yml (label-triggered caller)
├── examples/github-action-caller.yml    # template for other repositories
│
├── evaluation/                   # real-PR evaluation, see evaluation/README.md and RESULTS.md
│   ├── labels/, eval_set.csv     # labelled PRs (JSON per PR; the older 68 in one CSV)
│   ├── split.json                # dev/test splits (dev, test, dev2, test2) with test fingerprints and audit trail
│   ├── collect_candidates.py, label_candidates.py, snapshot.py   # find, label (with model help), rebuild PRs
│   ├── run_eval.py, score.py, compare_runs.py, auto_judge.py     # run, score, diff two runs, model-judge findings
│   └── runs/, judgements.csv     # saved reviews and verdicts
│
├── docs/                         # architecture.md (this), agent.md (v2 design), traces/ (sample trace page)
└── tests/unit/                   # offline unit tests (no keys, GPU or network); tests/integration/ needs a model
```
---

## Key design decisions

**LLM as reviewer, not classifier**
The model reads actual diffs and makes judgments the way a senior engineer would, not by matching patterns. A regex can tell you "no test file was touched." Only an LLM can tell you "this new branch in `_validate_input()` is the kind of logic that breaks silently under edge inputs and needs a test."

**RAG for codebase awareness**
Without RAG, the LLM only sees the diff and has no idea what the rest of the codebase looks like. RAG closes that gap: when a PR adds a `calculate_similarity()` function, the LLM gets told that `utils/math.py` already exports one with the same signature. Now it can say something meaningful.

**Evidence-only principle**
Any finding not grounded in a specific line from the diff is dropped before it reaches the user. This is not optional. Hallucinated findings destroy trust in a code review tool faster than missing a real one.

**Deterministic report**
The report generator does not call a model. Every sentence in it is either a finding that already passed the evidence filter or a fact about the run (which checks ran, token counts, how many findings were dropped). A summarising model could add claims nobody verified.

**Static analysis as a hint, not the answer**
radon runs before the smell check and its complexity numbers go into the prompt as context, not out as findings. A high score reaches the model as: *"radon flagged this function at complexity 12 - does the diff justify it?"* The LLM decides. The tool just provides numbers.

**A real quote can still be a poor finding**
Real-PR evaluation showed models quoting genuine lines that point at nothing: a bare identifier, a comment, or a hedge such as "could be expensive if the data is large". After the evidence filter, a small deterministic gate drops those shapes and caps missing-tests findings at two per file. It is a stopgap: some hedges still pass (see `evaluation/RESULTS.md`).

**Evaluated on snapshots, not final diffs**
A merged PR's diff usually already contains the fix a reviewer asked for, and an index of the current code already contains the function being added. The evaluation therefore rebuilds each PR at the commit the reviewer saw and indexes the repository at the PR's base commit. Index builds carry a marker while unfinished so a half-built index is never mistaken for a complete one.


**The agent is opt-in, and v1 stays the default**
Measured on sealed test sets, the agent finds no more problems than the one-call pipeline. With a capable hosted model it keeps the same true findings and drops most false alarms, at 4 to 8 times the time; with a small local model it adds noise. So the app, the command line and the GitHub Action run v1, and the agent is a precision mode you ask for (`docs/agent.md`, `evaluation/RESULTS.md`).

**Tools read, never act**
Agent tools are read-only, pinned to the PR's base and head commits, with budgets on steps, tool calls, tokens and seconds. In evaluation the agent cannot see the reviewer's comments or any later commit, so it cannot read the answer. PR text and tool output reach the model wrapped as untrusted data.

**One agent, two ways of writing it**
The loop is plain Python (`loop.py`). `graph.py` expresses the same logic as a LangGraph graph, and tests require identical behaviour from both. The plain loop is the default because it is simpler to debug; the graph is there for tooling that draws graphs and traces.

**The GitHub Action never runs the PR's code**
It reads the PR through the API and checks out only pr-rakshaka itself, so a label-triggered run with secrets cannot execute a contributor's code. It posts one comment and edits it on a re-run.

---

## Tech stack

| Layer | Tool | Role |
|---|---|---|
| PR ingestion | GitHub REST API + requests | Fetch diffs and metadata |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Encode code chunks for RAG |
| Vector store | ChromaDB | Persist + retrieve similar code |
| LLM | Groq API (`openai/gpt-oss-20b`, free), local Ollama (Qwen) or any OpenAI-compatible API (e.g. Gemini) | All three checks (the report is deterministic, no LLM) |
| Orchestration | Plain Python (`main.py`); agent loop in plain Python or LangGraph | Runs the checks; the agent is opt-in |
| Pre-filter | radon (complexity) | Signal fed into the smell prompt |
| UI | Streamlit; command line; GitHub Actions comment | Three ways to read the same review |
| Scheduling | Airflow (optional) | Nightly label check, tests and index refresh |
| Language | Python 3.11 | Everything |
