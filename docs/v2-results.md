# v2 results: does the agent beat the pipeline?

v1 is a fixed pipeline: one model call per check, with the evidence filter on top. v2 gives the same
checks an agent loop: the model can read files, find tests, search the repo and trace callers before it
answers. The question was simple: **does the extra machinery earn its cost?**

## How it was measured

- **Labelled pull requests** from 8 open-source repos (Airflow, Django, scikit-learn, matplotlib, numpy, pandas, httpx, Flask), each with the problem a reviewer actually raised.
- **Sealed test sets.** Two sets were split off before any tuning and each was run once per model and version: the first test set (34 PRs) and a second, fresh set, `test2` (34 PRs from new repos). Tuning happened on separate dev sets only.
- **Label audit.** Before any model ran on `test2`, labels whose problem could not be seen from the diff and repo code were set aside (8 labels; recorded in `evaluation/split.json`). The first test set's labels were human-reviewed; `test2` labels were model-proposed and auto-accepted, so they are noisier.
- **Models.** A hosted model (Gemini 3.5 Flash-Lite) and a local 7B model. Never mixed in one table.
- **Judging.** Each finding was judged valid / invalid / trivial: first by a different model, then reviewed by hand. Only `valid` counts as correct; `trivial` and `invalid` count as wrong.
- **Metrics.** *PRs caught* = of the PRs that have a real problem, how many got at least one matching finding. *Precision* = valid findings / all judged findings. *Silent on clean PRs* = PRs with no problem where the check stayed quiet.

## Results: missing tests

The only check with enough labelled PRs to compare.

**Hosted model, `test2` (13 PRs with a problem, 16 clean)**

| version | PRs caught | precision | silent on clean PRs | findings per PR | sec/PR | tokens/PR |
|---|---|---|---|---|---|---|
| v1 pipeline | 7/13 | 47% (9/19) | 10/16 | 0.66 | 12 | n/a |
| agent | 7/13 | 82% (9/11) | 14/16 | 0.38 | 68 | 22.8k |
| agent + caller tracing | 8/13 | 83% (10/12) | 14/16 | 0.41 | 53 | 23.6k |

**Hosted model, first test set (17 with a problem, 3 clean)**

| version | PRs caught | precision | silent on clean PRs | findings per PR | sec/PR |
|---|---|---|---|---|---|
| v1 pipeline | 14/17 | 77% (17/22) | 1/3 | 1.1 | 5 |
| agent | 12/17 | 86% (12/14) | 3/3 | 0.7 | 38 |

**Local 7B model, `test2`**

| version | PRs caught | precision | silent on clean PRs | findings per PR | sec/PR |
|---|---|---|---|---|---|
| v1 pipeline | 6/13 | 47% (7/15) | 10/16 | 0.52 | 8.5 |
| agent | 7/13 | 36% (8/22) | 6/16 | 0.76 | 43 |
| agent + caller tracing | 7/13 | 40% (8/20) | 7/16 | 0.69 | 40 |

**Local 7B model, first test set**

| version | PRs caught | precision | silent on clean PRs | findings per PR | sec/PR |
|---|---|---|---|---|---|
| v1 pipeline | 10/17 | 69% (11/16) | 0/2 | 0.84 | 7 |
| agent | 9/17 | 69% (9/13) | 1/2 | 0.68 | 73 |

## What the results show

1. **With a capable model, the agent keeps the true findings and drops most false alarms.** On `test2` the pipeline made 9 valid and 10 invalid findings; the agent made 9 valid and 2 invalid. It costs 4 to 8 times the time and about 23k tokens per PR.
2. **With a small local model, the agent does not help.** Precision fell, and it raised more false alarms on clean PRs. The loop helps a model that can use tools well and adds noise for one that cannot.
3. **Neither version finds more problems.** The agent catches the same number of PRs, or one to two fewer. Those gaps are inside run-to-run noise. The agent and the agent with caller tracing run identical missing-tests code, and still differ by one PR.
4. **Reuse: no difference.** Each version found one of the four reuse PRs across both sealed sets, but different ones. The agent's find was a case where the evidence lives outside the diff, which is what the design is for; one case is an anecdote, not a pattern.
5. **The hot-path smell check produced no valid findings on any sealed run** (1 to 5 findings per run, all judged wrong). It is kept as experimental and should not be relied on.
6. **Recall depends heavily on the labels.** Catching rates fall from 82% on the human-reviewed set to about 54% on `test2` (v1, hosted model). New repos and noisier labels are the likely causes, so the lower figure is the safer estimate.

## Decision

v1 stays the default for the app and the GitHub Action: it is 4 to 8 times faster and cheaper, works offline, and finds as many problems. The agent is an opt-in precision mode for a capable hosted model, for when false alarms cost more than waiting.

## Limits

- Small samples: 13 and 17 PRs with a problem in the missing-tests comparison, 2 for reuse, none usable for smell. One PR moves a rate by 6 to 8 points.
- Labels come from reviewer comments, so a real problem nobody mentioned counts against the tool, and `test2` labels were not hand-reviewed.
- Judging used a model first; hand review corrected it but was not exhaustive.
- Failed API calls were retried until each PR completed; a retried PR's result is from its second attempt.
- Free-tier hosted models, so latency includes waits caused by rate limits and overloads.

## Reproduce

```
python -m evaluation.run_eval --split test2 --provider remote --final                    # v1
python -m evaluation.run_eval --split test2 --provider remote --mode agent --final       # agent
python -m evaluation.run_eval --split test2 --provider remote --mode agent-m3 --final    # agent + caller tracing
python -m evaluation.score --split test2 --providers remote remote-agent remote-agent-m3 --common
```
