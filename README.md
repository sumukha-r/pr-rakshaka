# pr-rakshaka 🛡️

*Rakshaka (रक्षक) - guardian, protector in Sanskrit*

An LLM-powered pull request reviewer that reads your diffs the way a senior engineer would, not with regex rules, but by actually understanding what the code does and whether the change makes sense.

https://github.com/user-attachments/assets/708cb824-3475-4774-a3a3-9a5cb64901a9

<p align="center">
  <img src="https://github.com/user-attachments/assets/9c9650cc-e9a1-4d43-bdd4-90ec6e2cd450" width="32%" />
  <img src="https://github.com/user-attachments/assets/4ce86457-55ac-4d3c-b4d8-dcb39d737c56" width="32%" />
  <img src="https://github.com/user-attachments/assets/2972f035-9a15-46d7-964d-a21f961c2eb4" width="32%" />
</p>

---

Try it yourself: https://pr-rakshaka-bbs7et8y9yu8rck3qfzldq.streamlit.app/

## What it does

You paste a GitHub PR URL. pr-rakshaka fetches the diff, reads it, and runs three focused checks:

**Missing Tests**
Did this change introduce logic that can fail silently under edge inputs? Is there any evidence a test was written for it? If not, it tells you exactly which function or branch was left uncovered and why it matters.

**Possible Reuse / Duplication**
Does this new code reinvent something that already exists in the codebase? Using vector search over the indexed repo, the LLM is shown the most similar existing functions. If the PR is duplicating logic, it names the original. If the similarity is high enough, it calls it a duplication outright.

**Hot-path Smells**
Does the added code introduce a performance risk on a hot path: an N+1 query or request per item, expensive work repeated in a loop, a quadratic scan, a blocking call inside `async def`, an avoidable full copy of a large iterable? The LLM reads unchanged loop and function lines as context, but only quotes lines the PR adds, and says what may cost rather than claiming it is slow.

If there is no concrete evidence for a finding, nothing is said. The reviewer stays silent rather than guessing.

---

## Evaluation

Measured on **136 real pull requests**: 68 from Airflow, scikit-learn and Django, and 68 fresh ones from httpx, matplotlib, numpy, pandas and Flask. Each set is split once into dev PRs (used to tune prompts) and sealed test PRs (run once, nothing changed afterwards). Each PR is rebuilt at the commit the reviewer actually saw, the reuse index is built at its base commit, and labels come from human reviewers' own comments.

**v1, sealed original test, missing-tests check** (the only check with enough data to rate):

| Model | Recall | Precision (approx.) |
|---|---|---|
| Groq `gpt-oss-20b` | 88% (15/17) | 71% |
| Local Qwen | 59% (10/17) | 69% |

**v1 vs the v2 agent, fresh sealed test set, hosted model, missing tests** (13 PRs with a problem, 16 clean):

| Version | PRs caught | Precision | Silent on clean PRs | Seconds per PR |
|---|---|---|---|---|
| v1 pipeline | 7/13 | 47% | 10/16 | 12 |
| agent | 7/13 | 82% | 14/16 | 68 |
| agent + caller tracing | 8/13 | 83% | 14/16 | 53 |

- The agent finds **no more problems** than the one-call pipeline, but with a capable model it keeps the same true findings and drops most false alarms, at 4 to 8 times the time. With a small local model it adds noise instead. So v1 stays the default and the agent is an opt-in precision mode.
- The same check catches about 82% of PRs on the human-reviewed original set and about 54% on the fresh one, so expect the lower figure on new repositories.
- **Reuse** and **smell** have too few positive cases to rate (2 and 1 on the fresh set). The smell check produced no valid finding in any sealed run and is experimental.
- Every number is a small-set count, findings were judged by a model and then reviewed by hand, and a retried PR's result is its second attempt.

Tables, the debugging log and limitations: [`evaluation/RESULTS.md`](evaluation/RESULTS.md). To reproduce: [`evaluation/README.md`](evaluation/README.md).

---

## Why

Code review is the highest-leverage point to catch bad patterns before they compound. Most automated tools are linters, they match rules. pr-rakshaka makes judgments.

## How it works

```
PR URL → fetch diff (GitHub API)
       → retrieve similar code from codebase (ChromaDB + RAG)
       → three checks, each prompting the LLM with the actual diff
       → evidence filter drops any finding that does not quote a line the PR adds
       → deterministic Markdown report (no LLM summarising pass)
       → Streamlit app, command line, or a comment on the PR
```

The LLM is the decision-maker throughout. It runs on Groq (`openai/gpt-oss-20b`, free tier), a local Ollama model, or any OpenAI-compatible API such as Gemini, switchable per run. radon computes complexity for the functions a PR touches and passes it to the smell check as a hint; the LLM still makes the call. The report is built without an LLM on purpose: a summarising model could add claims nobody checked, which would break the evidence-only rule.

**v2 agent (optional).** The same checks can run as an agent: the model may read files, find tests, search the repo and trace callers before it answers, inside step, token and time budgets, using read-only tools pinned to the PR's commits. Every answer still passes the evidence filter. It exists in two equivalent forms, a plain loop and a LangGraph graph (`AGENT_ENGINE=langgraph`), and every run leaves a trace you can render with `python -m src.agent.trace_view`. It is used by the evaluation, not by the app. Design: [`docs/agent.md`](docs/agent.md).

Full design: [`docs/architecture.md`](docs/architecture.md)

---

## Setup

```bash
git clone https://github.com/sumukha-r/pr-rakshaka
cd pr-rakshaka
pip install -r requirements.txt

# add your Groq API key (free at console.groq.com)
export GROQ_API_KEY=your_key_here

# optional: GitHub token for private repos or higher rate limits
export GITHUB_TOKEN=your_token_here

# optional: use a local model through Ollama instead of Groq
export LOCAL_MODEL=qwen2.5-coder:7b

# the reuse check needs the repo indexed once (slow on large repos)
python src/rag/indexer.py owner/repo
```

### Run the web app

```bash
streamlit run app.py
```

Paste a PR URL, choose the model backend and which checks to run, and press Analyse. Results appear in four tabs: Findings, Diff, PR comment (downloadable as Markdown or JSON) and Run details. The sidebar also has an option to index the repo first if it has not been indexed yet.

### Or use the command line

```bash
python main.py https://github.com/owner/repo/pull/123            # prints a Markdown review
python main.py <PR URL> --provider groq --out review.md
python main.py <PR URL> --checks tests,smells                     # skip the reuse check
python main.py <PR URL> --json                                    # machine-readable
python main.py <PR URL> --index                                   # index the repo first if needed
```

The web app and the command line call the same function, so they always give the same review.

### Tests

Run the offline unit tests (no keys, no GPU, no network) with `python -m pytest`. The scripts in `tests/integration/` compare the Groq and local models on hand-written cases and do need a model.

> The reuse check only runs on repositories that have been indexed. On any other repo it is skipped and the report says so, rather than guessing.

### Optional extras

- **GitHub Action:** copy [`examples/github-action-caller.yml`](examples/github-action-caller.yml) to `.github/workflows/` in your repo, add a `GROQ_API_KEY` secret and a `rakshaka` label, then label a PR. It posts one review comment and updates it on a re-run. It reads the PR through the API and never checks out or runs the PR's code. It runs v1 and skips the reuse check (no index).
- **Nightly job:** [`airflow/dags/pr_rakshaka_nightly.py`](airflow/dags/pr_rakshaka_nightly.py) validates the labels, runs the unit tests and refreshes the indexes. It loads in Airflow 3 and its steps are unit-tested; it has not been run on a schedule. Airflow is not needed to use anything else.
- **Other model backends:** `--provider remote` with `REMOTE_BASE_URL`, `REMOTE_API_KEY` and `REMOTE_MODEL`. Every variable is listed in [`.env.example`](.env.example).

---

## Stack

- **Groq API** (`openai/gpt-oss-20b`, free tier), **Ollama** (local, e.g. Qwen2.5-Coder) and any OpenAI-compatible API (e.g. Gemini) - LLM reviewer
- **ChromaDB** + **sentence-transformers** (all-MiniLM-L6-v2) - vector search for codebase context
- **GitHub REST API** - PR diff fetching
- **Streamlit** - web app
- **radon** - complexity signals for the smell check
- **LangGraph** (optional) - the agent loop as a graph; **Airflow** (optional) - nightly job; **GitHub Actions** (optional) - PR comment
- **pytest** - offline unit tests

---

## Status

| Module | Status |
|---|---|
| PR ingestion, RAG indexer and retriever | v1 |
| Checks: missing tests, possible reuse, hot-path smells | v1 |
| Evidence aggregator and deterministic report | v1 |
| Pipeline entry point (`main.py`), Streamlit app (`app.py`) | v1 |
| Evaluation on real PRs (`evaluation/`) | v1 and v2, results in `evaluation/RESULTS.md` |
| Agent: loop, read-only tools, three agent checks (`src/agent/`) | v2, opt-in, evaluated |
| LangGraph version of the loop, trace viewer | v2, tested equivalent to the loop |
| GitHub Action (label-triggered review comment) | v2, tried on one real PR |
| Airflow nightly job | v2, example; loads in Airflow 3, not scheduled |

## Known limitations

- Python only: PRs that change no Python source files are skipped.
- The reuse check needs the repository indexed first, and the index reflects the code at the time it was built. The GitHub Action therefore skips it.
- Evaluated on small real-PR sets: reuse and smell have too few positive cases to rate, and the smell check produced no valid finding on sealed runs.
- The agent is slower and costlier than v1 (about 23k tokens and 40 to 70 seconds per PR on a free hosted model), helps only with a capable model, and is not wired into the app or the Action.
- The smell check's quality gate does not catch every hedged finding, and test-infrastructure files can draw "not tested" findings.
- Findings are leads for a human reviewer, not verdicts. Each one quotes the line it is based on so it can be checked quickly.

---
