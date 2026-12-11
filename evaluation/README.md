# Evaluation on real pull requests

Results, the debugging log and limitations: [`RESULTS.md`](RESULTS.md).

The fixtures in `tests/integration/` were written by hand and the prompts were tuned against them, so they no longer say how the tool behaves on code it has never seen. This folder measures that on real, merged pull requests, with a dev set to tune against and a test set that is run once. It compares three versions: `pipeline` (v1), `agent` and `agent-m3` (v2).

## Steps

1. **Collect candidates** (needs `GITHUB_TOKEN`):
   `python -m evaluation.collect_candidates --repos pandas-dev/pandas numpy/numpy --per-hint 40`
   writes `evaluation/candidates.csv`: PRs where a reviewer asked for a test, flagged a performance problem or pointed at existing code, plus quiet PRs as negatives. Each row records `snapshot_sha`, the commit the reviewer was looking at.
2. **Label.** `python -m evaluation.label_candidates evaluation/candidates.csv --limit 25` writes one JSON file per PR into `evaluation/labels/`. Add `--assist` to have a model propose labels, `--auto` to accept them without a prompt (each is marked "auto-accepted, not reviewed by a human"). `expect` is `finding`, `none`, or `out_of_scope` (left out of scoring). The original 68 PRs are in `eval_set.csv`; if a PR is in both places the JSON file wins. Check with `python -m evaluation.labels validate`.
3. **Split once:** `python -m evaluation.split --seed 11`, then commit `split.json` and tag it. A later batch of new labels gets its own round: `--round 2 --seed 31` creates `dev2` and `test2` and leaves the old sets untouched. Each test split stores a fingerprint of its labels.
4. **Tune on dev:** `python -m evaluation.run_eval --split dev --provider groq`, then `python -m evaluation.score --split dev`. Read the failures, change a prompt, repeat. Stop after about two or three rounds. Runs resume: a PR that already has a result is skipped.
5. **Judge extra findings.** The scorer adds every finding that matched no label to `judgements.csv`, shuffled and without the model name. Fill the `verdict` column (`valid` / `invalid` / `trivial`; only `valid` counts as right; blank rows leave precision marked provisional), or let a different model draft them with `--auto-judge --judge-provider remote` (check it first with `python -m evaluation.auto_judge --calibrate`). Your verdicts always win over the model's.
6. **Audit labels before the test run, if at all.** If labels in a test split must change, do it before any model has run on it, then `python -m evaluation.split --refingerprint test2 --reason "..."`. The command refuses once any result exists for that split and keeps the old fingerprint and your reason in `split.json`.
7. **Test once, with one model per comparison:**
   ```
   python -m evaluation.run_eval --split test2 --provider remote --final                    # v1
   python -m evaluation.run_eval --split test2 --provider remote --mode agent --final       # agent
   python -m evaluation.run_eval --split test2 --provider remote --mode agent-m3 --final    # agent + caller tracing
   python -m evaluation.score   --split test2 --providers remote remote-agent remote-agent-m3 --common
   ```
   A second run is refused. If API failures or an interruption left PRs without a result, finish with `--retry-failed`; PRs that already have a result are never re-run. Do not change a prompt afterwards: if you do, the test set has become a dev set.

## Reading the numbers

* **recall** is strict (same file, and the quoted line if the label names one); **PR recall** counts a PR as caught if any target matched.
* **precision**: findings that were right (matched a label, or judged `valid`), out of all judged.
* **silent on none**: PRs labelled `none` where the tool reported nothing.
* **per PR**, **sec/PR**, **tok/PR**, **calls**: how much it says and what looking costs.
* **not run**: checks that failed or were skipped. A check that errors is also a result.
* `--common` scores only the PRs every listed run completed, so versions are compared on the same PRs. Use one model per table.
* `python -m evaluation.compare_runs --split dev2 --base remote --other remote-agent-m3` shows which PRs one run lost or gained, with the agent's own explanation and its tool calls.

With these set sizes the counts are small. Report them as "7 of 13", not as a precise percentage.

## Why the PR is reviewed as of the reviewer's comment

By the time a PR was merged the author had usually fixed what the reviewer asked for, so the merged diff has the test and the tool would rightly say nothing. Each label stores `snapshot_sha` and the PR is rebuilt from the diff up to that commit (`snapshot.py`). The reuse index is built at the PR's base commit (collection `owner__repo__at_<sha>`), so a 2020 PR is compared with 2020 code. Each snapshot is built once, takes a few minutes the first time, and is reused by every later run. You can build one yourself: `python src/rag/indexer.py owner/repo <commit sha>`.
