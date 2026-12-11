# Evaluation results

How well do the three checks work on **real pull requests**, and how was that measured? This page gives the v2 comparison first, then the v1 numbers, how they were produced, what was found and fixed along the way, and where they should not be trusted.

Short version (v1): the **missing-tests check** is the one with enough data to say something. The **reuse** and **smell** checks rarely raise a false alarm, but the set has too few positive cases (5 and 6, and only 1 of the 6 smell cases could be scored) to measure how often they catch a real issue. Treat those two as early observations.

## v2: does the agent beat the pipeline?

v1 asks the model once per check. The v2 agent lets the same checks read files, find tests, search the repo and trace callers before answering (`docs/agent.md`). The question: **does that earn its cost?**

### How it was measured

- **Two sealed test sets, each run once per model and version:** the original `test` (34 PRs, Airflow / Django / scikit-learn, human-reviewed labels) and a fresh `test2` (34 PRs from httpx, matplotlib, numpy, pandas and Flask, model-proposed labels accepted without review, so noisier). Tuning used separate dev sets only; the agent code and prompts were frozen before the sealed runs.
- **Label audit before any model touched `test2`:** 8 labels whose problem could not be seen from the diff and repo code (a reviewer's remark about another project, a question, a regression found later) were set to `out_of_scope`. The edit is recorded in `split.json` with the old fingerprint and reason; the tool refuses it once any run exists for the split.
- **Models:** a hosted model (Gemini 3.5 Flash-Lite) and a local 7B (Qwen). Never mixed in one table.
- **Judging:** each finding that matched no label was judged `valid` / `invalid` / `trivial`, first by a different model, then reviewed by hand. Only `valid` counts as right.
- **Metrics:** *PRs caught* = of the PRs with a real problem, how many got at least one matching finding (strict line-level recall is lower: 23 to 29% on `test2`). *Precision* = valid / judged findings. *Silent on clean PRs* = quiet PRs with no finding.

### Missing tests (the only check with enough PRs to compare)

Hosted model, `test2` (13 PRs with a problem, 16 clean):

| Version | PRs caught | Precision | Silent on clean | Findings per PR | Sec per PR | Tokens per PR |
|---|---|---|---|---|---|---|
| v1 pipeline | 7/13 | 47% (9/19) | 10/16 | 0.66 | 12 | n/a |
| agent | 7/13 | 82% (9/11) | 14/16 | 0.38 | 68 | 22.8k |
| agent + caller tracing | 8/13 | 83% (10/12) | 14/16 | 0.41 | 53 | 23.6k |

Hosted model, original test (17 with a problem, 3 clean):

| Version | PRs caught | Precision | Silent on clean | Findings per PR | Sec per PR |
|---|---|---|---|---|---|
| v1 pipeline | 14/17 | 77% (17/22) | 1/3 | 1.1 | 5 |
| agent | 12/17 | 86% (12/14) | 3/3 | 0.7 | 38 |

Local 7B, `test2` and original test:

| Set | Version | PRs caught | Precision | Silent on clean | Sec per PR |
|---|---|---|---|---|---|
| test2 | v1 pipeline | 6/13 | 47% (7/15) | 10/16 | 8.5 |
| test2 | agent | 7/13 | 36% (8/22) | 6/16 | 43 |
| test2 | agent + caller tracing | 7/13 | 40% (8/20) | 7/16 | 40 |
| test | v1 pipeline | 10/17 | 69% (11/16) | 0/2 | 7 |
| test | agent | 9/17 | 69% (9/13) | 1/2 | 73 |

### What this supports

1. **With a capable model the agent keeps the true findings and drops most false alarms.** On `test2` v1 made 9 valid and 10 invalid findings; the agent made 9 valid and 2 invalid. Cost: 4 to 8 times the time and about 23k tokens per PR.
2. **With a small local model the agent does not help:** precision fell and it raised more false alarms on clean PRs.
3. **Neither version finds more problems.** The agent catches the same number of PRs or one or two fewer. The agent and agent-plus-tracing run identical missing-tests code and still differ by one PR, which is the size of the run-to-run noise.
4. **Reuse shows no difference.** Each version found 1 of the 4 reuse PRs across both sealed sets, but different ones (the agent's was a case where the evidence lives outside the diff, which is what the design is for; one case is an anecdote). **Smell:** the hot-path smell check produced no valid finding in any sealed run (1 to 5 findings per run, all judged wrong), so it is experimental.
5. **Recall depends on the labels and repositories:** about 82% PRs caught on the human-reviewed original test, about 54% on `test2` (v1, hosted model). The lower figure is the safer estimate for new repositories.

**Decision:** v1 stays the default for the app, the command line and the GitHub Action. The agent is an opt-in precision mode for a capable hosted model.

### v2 limits

- 13 and 17 PRs with a problem in the missing-tests comparison, 2 for reuse, none usable for smell: one PR moves a rate by 6 to 8 points.
- Labels come from reviewer comments, so a real problem nobody mentioned counts against the tool; `test2` labels were not hand-reviewed.
- Judging used a model first; the hand review was not exhaustive.
- API failures were retried until each PR completed (`--retry-failed`), so a retried PR's result is its second attempt. Free-tier hosted models also make the timings include rate-limit waits.
- The agent was not run on the original test with caller tracing (`agent-m3`); that mode is covered by `test2` only.

---

# v1 (the original three checks)

## What was measured (v1)

- **68 real PRs** from Apache Airflow, scikit-learn and Django, each labelled by check as `finding` (a human reviewer raised that concern), `none` (a quiet PR with nothing to report) or excluded (unclear / out of scope). The labels come from reviewers' own comments, linked in [`eval_set.csv`](eval_set.csv).
- **Split once, in advance:** 34 dev PRs (used to tune prompts) and 34 test PRs, sealed. The split is stored in `split.json` with a fingerprint of the test labels; the runner refuses to score the test set without `--final`, refuses a second run, and refuses if the labels changed.
- **Snapshot, not final diff.** A merged PR's diff usually already contains the fix the reviewer asked for. Each PR is rebuilt at the commit the reviewer actually saw, and the reuse index is built at the PR's *base* commit, so the answer is not already in the index.
- **Two backends:** Groq `openai/gpt-oss-20b` and local Ollama (Qwen). One run each per round.

### Metrics

| Metric | Meaning |
|---|---|
| recall | Of the issues a reviewer raised, how many did a finding match (same file, and the quoted line if the label names one). |
| precision | Of the findings produced, how many were right. A finding that matches a label counts as right; every other finding was judged blind (`valid` / `invalid` / `trivial`). Only `valid` counts as right. |
| silent on none | Of the PRs labelled quiet, how many got no finding at all. This is strict: a finding on a quiet PR counts against it even if it is a fair point. |
| per PR | Findings per scored PR. |
| not run | Checks that could not be scored (see "Data gaps"). |

## Results (v1)

### Final dev run (after two tuning rounds)

| Check | Model | PRs | Recall | Precision | Silent on none | Per PR | Not run |
|---|---|---|---|---|---|---|---|
| missing_tests | Groq | 24 | 88% (14/16) | 77% (20/26) | 2/8 | 1.08 | 4 |
| missing_tests | local | 24 | 88% (14/16) | 90% (19/21) | 7/8 | 0.88 | 4 |
| reuse | Groq | 8 | 33% (1/3) | 100% (1/1) | 5/5 | 0.12 | 0 |
| reuse | local | 8 | 33% (1/3) | 100% (1/1) | 5/5 | 0.12 | 0 |
| smell | Groq | 9 | 100% (1/1) | 100% (2/2) | 8/8 | 0.22 | 2 |
| smell | local | 9 | 100% (1/1) | 100% (1/1) | 8/8 | 0.11 | 2 |

These numbers were tuned against, so they are optimistic.

### Sealed test run (run once, no changes afterwards)

| Check | Model | PRs | Recall | Precision* | Silent on none | Per PR | Not run |
|---|---|---|---|---|---|---|---|
| missing_tests | Groq | 20 | 88% (15/17) | 71% (15/21) | 0/3 | 1.05 | 3 |
| missing_tests | local | 20 | 59% (10/17) | 69% (11/16) | 1/3 | 0.80 | 3 |
| reuse | Groq | 11 | 0% (0/2) | n/a (no findings) | 9/9 | 0.0 | 0 |
| reuse | local | 11 | 0% (0/2) | n/a (no findings) | 9/9 | 0.0 | 0 |
| smell | Groq | 9 | n/a (no positives) | n/a (no findings) | 9/9 | 0.0 | 3 |
| smell | local | 9 | n/a (no positives) | 0% (0/5) | 6/9 | 0.56 | 3 |

\* **Precision on the test set is approximate.** Unmatched findings were judged after a quick look, in repositories too large to learn in an afternoon; most unmatched findings were marked `invalid` or `trivial` when the diff alone did not show the gap. That probably *understates* precision. Recall does not depend on judging.

### What the numbers support

- **Missing tests (best-supported).** Groq found 14 of 16 expected issues on dev and 15 of 17 on the sealed test set, so its recall held up on unseen PRs. The local model fell from 14/16 to 10/17, so its dev result did not carry over. Both models over-flag: on the 8 quiet dev PRs Groq stayed silent on 2 and local on 7; the test set has only 3 quiet PRs, so it says little about this. Rough test precision is about 70% for both models.
- **Reuse.** Both models were silent on all 14 quiet PRs across dev and test (no false alarms), but together found 1 of 5 expected duplicates. Why it missed the rest has not been diagnosed: the duplicate may not have been among the three retrieved candidates (a search problem) or the model may have rejected a correct candidate (a prompt problem).
- **Smell.** The label file has 6 positives, but 5 of them could not be rebuilt (see "Data gaps"), so only 1 was scored (in dev) and recall cannot be assessed. What can be said is that Groq raised no finding on 17 quiet PRs, while the local model raised findings on 3 of 9 quiet test PRs, none judged right.

Every comparison here is one run on a small set. Differences of one or two findings are within the run-to-run variation of an LLM and should not be read as a ranking of the models.

## How it was debugged

Real PRs exposed problems the hand-written fixtures never did.

| Problem found | Fix |
|---|---|
| Merged PRs already contain the fix, so "missing tests" looked wrong | Rebuild each PR at the commit the reviewer saw (GitHub compare API) |
| The reuse index held the very function being added | Index the repo at the PR's base commit; collection named per commit |
| Smell check quoted comments, hedged guesses ("could be expensive if large") and praised optimisations as smells | Prompt rules, plus a deterministic quality gate after the evidence filter |
| One gap reported as three findings, each quoting a bare name (`waiters`, `array_properties`) | Prompt rule and gate: evidence must be a code line, at most two findings per file |
| GitHub timeouts while indexing Airflow, and a half-built index treated as complete | Retries with backoff; a marker that exists only while a build is unfinished |
| Scorer counted a PR with no Python files as a failed check | A skip for "no Python" now counts as silence |

Dev round 1 to round 2: smell precision for the local model rose from 25% to 100% (findings per PR 0.44 to 0.11), and missing-tests precision for the local model rose from 79% to 90%. The same changes did not help Groq's missing-tests precision (82% to 77%), which is within run-to-run noise.

Evidence-only filtering: on the final dev run the filters removed 14 of 37 raw missing-tests findings from the local model and 1 of 27 from Groq. The count mixes quotes not found in the diff with findings rejected by the quality gate.

## Known gaps and limitations

- **Small sets.** 5 reuse and 6 smell positives in the label file (1 smell positive scored); 3 quiet missing-tests PRs in the test split. Percentages on these are counts, not rates.
- **Labels come from reviewer comments.** A reviewer's silence is not proof a PR is fine, and a comment is not always a complete list of issues. Silent-on-none is therefore a strict measure.
- **Approximate test precision** (see above), judged by one person with limited context.
- **Data gaps skew toward positives.** For 6 dev PRs and 6 test PRs GitHub returned 404 when rebuilding the snapshot (the commit is gone, probably because the branch was force-pushed or deleted). They are reported as "not run", not scored, and the labels were not edited afterwards. The counts show these were almost certainly all PRs where a reviewer *had* raised an issue: all 11 quiet missing-tests PRs and all 17 quiet smell PRs were scored, while 7 of 40 missing-tests positives and 5 of 6 smell positives were not. PRs that attract review comments are the ones that get rebased, so the scored set has fewer positives than the label file. Recovering the old commits was not attempted in v2.
- **The quality gate has a hole.** Hedges phrased as "may be repeated work if the result can be cached" pass it; three of the local model's wrong smell findings and Groq's on one Airflow PR had that shape. It was found on the test set, so it was not changed afterwards. Fixing it was not part of v2.
- **Test-infrastructure files** (for example scikit-learn's `estimator_checks.py`) are treated as source code and can draw "not tested" findings.
- **One run per model per split**, with no repeat to measure variance.
- **Python only**, and three repositories.

## Reproducing

See [`README.md`](README.md) in this folder for the commands. The per-PR run outputs are in `runs/`, the blind judging file is `judgements.csv`, the labelled PRs are `eval_set.csv`, and the split is `split.json`.
