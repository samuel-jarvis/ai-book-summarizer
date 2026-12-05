# Chat eval experiment log

How the chat pipeline's quality is measured and how each change moved the numbers.
The benchmark itself is described in [chat/README.md](chat/README.md). Snapshots of
every recorded run live in [history/](history/).

## Results over time

Retrieval counts labeled quotes found among the retrieved chunks. Correct is the AI
judge's verdict over completed cases. Snapshots are only comparable when they use the
same case labels (the `cases_hash` in each snapshot).

| Snapshot | Cases | Change | Comparison retrieval | Comparison correct | Overall retrieval | Overall correct |
|---|---|---|---|---|---|---|
| `baseline-v1` (superseded) | 12 | none (starting point) | 2/8 | 0/3 | 7/14 | 8/12 |
| `baseline-v2` | 23 | none; more cases | 4/14 | 1/6 (+1 failed) | 12/25 | 14/22 |
| `baseline-v2-holdout` | 6 | none; held-out cases | 2/4 | 1/2 | 5/7 | 5/6 |
| `exp1-per-book-slots` | 23 | per-book slots (min 2 per book) | 5/16 | 0/7 | 13/27 | 13/23 |
| `exp1-per-book-slots-holdout` | 6 | per-book slots (min 2 per book) | 2/4 | 0/2 | 5/7 | 4/6 |
| `exp2-split-queries` | 23 | question split into focused searches | 4/14 (007 failed) | 0/6 (+1 failed) | 12/25 | 13/22 |
| `exp2-split-queries-holdout` | 6 | question split into focused searches | 2/2 (023 failed) | 1/1 (+1 failed) | 5/5 | 5/5 |
| `exp3-c300-k6` | 23 | 300-token chunks, top 6 | 3/16 | 0/7 | 9/27 | 11/23 |
| `exp3-c300-k6-holdout` | 6 | 300-token chunks, top 6 | 2/2 (023 failed) | 1/1 (+1 failed) | 4/5 | 4/5 |
| `exp3-c300-k16` | 23 | 300-token chunks, top 16 | 3/10 (3 failed) | 0/4 (+3 failed) | 11/21 | 12/20 |
| `exp3-c300-k16-holdout` | 6 | 300-token chunks, top 16 | 2/4 | 1/2 | 4/7 | 4/6 |
| `exp4-rerank16` | 23 | retrieve 16, rerank to 6 | 7/14 (+1 failed) | 1/6 (+1 failed) | 16/25 | 15/22 |
| `exp4-rerank16-holdout` | 6 | retrieve 16, rerank to 6 | 1/2 (+1 failed) | 1/1 (+1 failed) | 4/5 | 5/5 |
| `exp4-rerank24` | 23 | retrieve 24, rerank to 6 | 11/16 | 3/7 | 19/27 | 17/23 |
| `exp4-rerank24-holdout` | 6 | retrieve 24, rerank to 6 | 4/4 | 1/2 | 7/7 | 5/6 |
| `exp4-rerank32` | 23 | retrieve 32, rerank to 6 | 10/14 (+1 failed) | 3/6 (+1 failed) | 20/25 | 18/22 |
| `exp4-rerank32-holdout` | 6 | retrieve 32, rerank to 6 | 4/4 | 1/2 | 7/7 | 5/6 |
| `exp5-gpt55` | 23 | gpt-5.5 writes the answers (rerank 24) | 11/16 | 3/7 | 20/27 | 18/23 |
| `exp5-gpt55-holdout` | 6 | gpt-5.5 writes the answers (rerank 24) | 4/4 | 2/2 | 7/7 | 6/6 |
| `exp6-concise` | 23 | concise-answer prompt (rerank 24) | 11/16 | 2/7 | 20/27 | 16/23 |
| `exp6-concise-holdout` | 6 | concise-answer prompt (rerank 24) | 4/4 | 1/2 | 7/7 | 5/6 |
| `exp8-nothink24` | 23 | rerank 24 with thinking off | 9/13 (+1 failed) | 3/6 (+1 failed) | 18/24 | 17/22 |
| `exp8-nothink24-holdout` | 6 | rerank 24 with thinking off | 4/4 | 2/2 | 7/7 | 6/6 |

Retrieval and correct counts leave out cases whose answer failed, so a failure can make
a run look better or worse than it is. Like-for-like retrieval over the same 20
comparison quotes, recomputed from each report's retrieved chunks including the failed
cases: `baseline-v2` 6/20, `exp1` 7/20, `exp2` 8/20.
Over all 34 labeled quotes (dev plus holdout, failed cases included): `baseline-v2` 17/34,
`exp3-c300-k6` 13/34, `exp3-c300-k16` 17/34.
Quotes that reached the answer prompt over the same 34 (the figure to compare for
experiment 4): `exp4-rerank16` 21/34, `exp4-rerank24` 26/34, `exp4-rerank32` 29/34.
Same count for the earlier runs: `exp1-per-book-slots` 18/34, `exp2-split-queries` 19/34;
and for the concise-answer run on top of rerank 24, `exp6-concise` 27/34, and with the
rerank call's thinking off, `exp8-nothink24` 27/34.

## Method

1. Branch from `main`, and start from a clean tree so the run is tied to a commit.
2. Run `uv run python -m evals.chat`. Every report records the git commit, whether
   the tree was dirty, a hash of the case labels and the judge model.
3. Save a snapshot: `uv run python -m evals.chat.summary --save NAME --note "what changed"`.
   Full reports stay local (they contain book text); snapshots are committed.
4. Compare: `uv run python -m evals.chat.compare evals/history/baseline-v1.json evals/history/NAME.json`.
   It lists metric changes by case type and every case whose scores flipped, and warns
   if the labels changed or the run came from a dirty tree.
5. Add an entry below, whether the change worked or not, and commit the snapshot with
   the code change. Put the numbers in the commit message.

Rules: change one thing per experiment, do not edit case labels after seeing results
(if a label is wrong, say so in the entry and start a new baseline), and check the
direct and follow-up rows for regressions on every change.

## Entries

### Baseline v1 (superseded by v2)

- Date: 2026-11-25. Snapshot: `baseline-v1`.
- Code: `main` at 248c06f plus the then-uncommitted eval harness.
- Result: direct 3/3 correct, follow-up 2/3, comparison 0/3, unanswerable 3/3 (declined
  without inventing). Retrieval 7/14 overall; comparison 2/8.
- Diagnosis from the report's retrieved chunks, per comparison case:
  - chat-007: all 6 chunks came from *The Time Machine*; none from *The Invisible Man*.
  - chat-008: 1 and 5. The five from *The Invisible Man* were on the wrong pages, so
    the combined two-topic question also blurred the search.
  - chat-009: 5 and 1. The single *Invisible Man* chunk was page 77; the ending is page 86.
- Caveats: only 3 comparison cases. The judge is the same model that writes the answers.
  This report predates run stamping, so its snapshot carries a note instead of a commit.

### Baseline v2 (supersedes v1)

- Date: 2026-11-25. Snapshots: `baseline-v2` (23 cases) and `baseline-v2-holdout` (6 cases).
- Why: v1 had only 3 comparison cases. The labels changed (23 cases = the original 12
  plus 11 new; 6 more held out), so v1 is no longer comparable. One v1 label was
  corrected before any run: the `chat-020` quote had a typo (`oﬀmy`) and was shortened.
- Code: `main` at 8687c31. The new case files were still uncommitted when it ran, so the
  snapshots carry `git_dirty: true` for that reason only.
- Result (dev): direct 5/6 correct, follow-up 3/5, comparison 1/6 plus one failed case,
  unanswerable 5/5. Retrieval 12/25. Holdout: 5/6 correct, retrieval 5/7.
- The starved-book pattern from v1 repeats. Of the 8 cross-book comparison cases that
  completed, 5 had one book at 0 or 1 of the 6 retrieved chunks (007: 6/0, 008: 1/5,
  009: 5/1, 021: 6/0, holdout 023: 6/0). The *Invisible Man* side was missed in every
  one except holdout 024.
- Not a per-book problem, so per-book slots are not expected to fix these: `chat-015`
  and `chat-020` (single-book detail missed although the right book supplied all or
  most chunks), `chat-006` (follow-up), and `chat-025` (same-book control, 6 chunks
  from one book, one of two quotes found).
- A separate bug the eval exposed: `chat-026` failed with `answer_truncated`. The model
  hit the 2000 output-token cap (`finish_reason: length`) on a long comparison answer,
  and the pipeline publishes only on a clean stop. This is a generation limit, not
  retrieval; track it separately.
- Caveats: same-model judge; 23 + 6 cases is still small, so a one-case swing is about
  4 points (17 on holdout).

### Experiment 1: reserve retrieval slots per book (dropped)

- Hypothesis: comparison questions fail because one search over the whole project lets
  a single book fill all 6 slots. Guaranteeing each book its best 2 chunks, then filling
  the rest by overall rank, should raise comparison retrieval without changing the
  answer prompt.
- Change: `RetrievalService.retrieve` only. No extra model call.
- Success, measured against `baseline-v2`: comparison retrieval clearly above 4/14 and
  comparison correct above 1/6, with no drop in the direct and follow-up rows, then
  confirmed on `baseline-v2-holdout` (comparison retrieval above 2/4).
- Risk: a question about one book now carries 2 off-topic chunks.
- Implementation: `VectorStoreService.balanced_search` and the pure `merge_balanced`,
  controlled by `RAG_MIN_CHUNKS_PER_DOCUMENT` (default 2; 0 restores plain nearest-k).
  Commit `652f446`, run from a clean tree. 9 new tests; the retrieval test file passes
  against Postgres (16 tests).
- Result: the mechanism worked, the outcome did not. Success criteria were not met.
  - Distribution is fixed: every cross-book case now has at least 2 chunks from each
    book (007: 6/0 became 4/2, 021: 6/0 became 4/2, 009: 5/1 became 4/2; holdout 023:
    6/0 became 4/2).
  - Retrieval barely moved: comparison 4/14 to 5/16 (one more quote found, `chat-021`);
    holdout 2/4 unchanged. Comparison correct went 1/6 to 0/7 on dev and 1/2 to 0/2 on
    holdout. The dev denominators differ because `chat-026` completed this time.
  - Why: the reserved chunks from the other book are the wrong ones. For the combined
    two-topic question the other book's best 2 chunks are not the evidence: 007 got
    pages 73 and 77 of *The Invisible Man* but the evidence is page 20; 009 got 50 and
    77 but the ending is page 86; 026 got the right book but not pages 27 and 43.
    Coverage was necessary but not sufficient: the blurred combined query is the
    remaining problem.
  - Single-book cost: `chat-025` (same-book control) now carries 2 off-topic
    *Time Machine* chunks in place of 2 *Invisible Man* chunks; its retrieval was
    unchanged (1/2) but its answer flipped to wrong. One sample, so this is a risk
    signal, not proof.
- Noise to keep in mind: the query rewrite is not deterministic even at temperature 0.
  Rewrites differed between runs for `chat-005`, `-006`, `-020` and `-024`, so flips in
  cases with prior turns are not evidence for or against the change. Example: holdout
  `chat-024` went from 2/2 to 1/2 retrieval, but its books already met the minimum, so
  the merge changed nothing; only the rewrite wording changed. Cases without prior
  turns have deterministic retrieval, so `chat-021`'s +1 is real. Citation and
  support scores also moved on some cases between runs with no retrieval change.
- Decision: do not merge to main as an improvement. Keep the branch as the base for
  Experiment 2 (decomposing the question into one focused search per part, each with
  the per-book minimum), which targets the actual remaining cause.
- What this does not prove: that a larger minimum (3 or 4 per book) would not help;
  that is a cheap follow-up (`RAG_MIN_CHUNKS_PER_DOCUMENT=3`) but treat it as tuning,
  and confirm any gain on the holdout.

### Experiment 2: split the question into one search per part (dropped)

- Date: 2026-11-26. Snapshots: `exp2-split-queries`, `exp2-split-queries-holdout`.
- Hypothesis: experiment 1 left the other book's reserved chunks wrong because one
  blended two-topic query matches neither topic. A focused query per part should rank
  each part's passage higher.
- Change: `QueryPlanService` asks the model for up to 3 standalone queries; retrieval
  searches each and `merge_groups` gives each an equal share of the 6 chunks. A
  single-topic question keeps its original text. Setting `RAG_MAX_SUBQUERIES` (1 = off).
  Commit `d744471`, clean tree. 14 new tests; full suite 203 passed against Postgres.
- Mechanism: the plans are good and readable. For 007 the model produced "What did
  onlookers see when the Time Traveller demonstrated his small model in The Time
  Machine?" and "What did onlookers see when Griffin removed his disguise in The
  Invisible Man?". Every cross-book comparison got a 3 + 3 split. The one follow-up
  comparison (holdout 024) was left as a single query.
- Result: a small gain, not a fix. Like-for-like comparison quotes found over all 20
  anchors, failed cases included: baseline-v2 6/20, exp1 7/20, exp2 8/20. Comparison
  correct is 0/6 on dev (one more failed) and 1/1 on holdout (one failed); the
  holdout's apparent 100% retrieval is two of its four quotes, because the other case
  failed. Do not read it as a win.
- Why it is only a small gain: with focused queries the evidence is usually in the
  right book but not near the top. Within-book rank of each of the 20 comparison
  quotes under the sub-queries (measured offline over the top 60 results per query;
  ranks are approximate and a "miss" can be a cut-off artifact):
  top 3: 8/20, top 6: 9/20, top 10: 12/20, top 20: 16/20, top 60: 17/20.
  Examples: 008 gets *Time Machine* p51 at rank 13 and *Invisible Man* p29 at 17;
  026 gets 15 and 13; 009's p86 ending at 8. Giving each part 3 chunks cannot reach
  rank 13. The limit is how well embedding similarity ranks an exact detail inside an
  800-token chunk, not coverage or query wording.
- New cost and risk: one extra model call per turn, before retrieval. And two of nine
  comparison answers ended in `answer_truncated` (007 and holdout 023), against one in
  `baseline-v2` and none in exp1. The 2000-token output cap is hit on long two-part
  comparison answers, and when that happens the turn fails and its retrieval score is
  lost. This is now the most user-visible defect the eval has found.
- Decision: do not merge to main. The split is sound but costs a call per turn for +2
  of 20 quotes. Keep it on the branch as a component for the next experiment.
- Next, in order of expected value from the rank data: (1) smaller chunks (for example
  300 tokens; bump `rag_chunking_version`, re-index) because the evidence is rank 8 to
  17 inside big chunks; (2) retrieve about 15 per part and rerank down to 3; (3) hybrid
  keyword plus vector search for rare names such as Marvel or Iping. Separately, fix
  the truncation (raise or adapt the output cap, or ask for a shorter answer), and make
  the eval score retrieval even when the answer fails.
- What this does not prove: that splitting is useless once ranking improves. It may
  pay off combined with a better ranker, and that is how it should be tested.

### Simulation: three-turn chat (book A, book B, then both)

- Date: 2026-11-26. Question: in a realistic chat, where the user asks about each book
  first, do experiments 1 and 2 help on the final cross-book question?
- Setup: two scenarios, each three turns in one conversation. Scenario 1: who was Weena
  and how did she meet the Time Traveller; who was Marvel and how did he get involved
  with Griffin; how did Weena warn the Time Traveller about the dangers of the night and
  what practical help did Griffin insist Marvel give him. Scenario 2: what did the Time
  Traveller find in the Palace of Green Porcelain; who was Marvel and why did Griffin need
  him; what condition were the old books in at the palace and what did Marvel carry when
  he fled Iping. The final questions reuse the labels of `chat-026` and `chat-008`.
  Each ran twice under three settings: off (main's behaviour), per-book slots, and
  split queries.
- Result: all 12 runs found 0 of the labeled quotes and none was judged correct. Every
  answer honestly said the retrieved passages did not contain the detail. The chunk
  split on the final question was 4/2, 5/1 or 6/0 with the settings off (one run
  starved a book completely), 3/3 or 4/2 with slots, and 3/3 every time with splitting,
  so the mechanisms worked and made no difference to the quotes found.
- Observation: the history-aware rewrite already adds the book titles ("In The Time
  Machine, ... in The Invisible Man, ..."), so the chat flow gets focusing for free.
  One split run reached page 44 for a fact on page 43, a chunk-boundary near miss.
- Caveats: the labels come from the two cases that failed in every run, so this
  scenario could not separate the settings; 2 scenarios and 2 trials is indicative only.
- Decision (2026-11-26): drop experiments 1 and 2. Per-book slots do not scale past two
  books (a minimum of 2 per book fills all 6 slots with three books). Splitting costs a
  model call per turn for about two extra quotes of 20. The code stays on the pushed
  branch `feat/per-book-retrieval` (commits `652f446` and `d744471`) because the
  snapshots reference them. Next: smaller chunks (experiment 3), because the missing
  evidence ranks 8 to 17 inside 800-token chunks and that fix helps with any number
  of documents.

### Experiment 3: smaller chunks (dropped)

- Date: 2026-11-26. Snapshots: `exp3-c300-k6`, `exp3-c300-k16` and their `-holdout` pairs.
  Code: commit `842fc4e` on the pushed branch `feat/smaller-chunks` (it only makes the
  retrieval count a setting, `RAG_TOP_K`, default 6, and records chunking and top-k in
  run stamps). Chunk size was changed through environment variables.
- Hypothesis: the missing evidence ranks 8 to 17 because exact sentences are buried in
  800-token chunks, so 300-token chunks should rank them higher.
- End-to-end result: worse, or no better at the same context size. Like-for-like quotes
  found over all 34 (failed cases included): baseline-v2 (800 tokens, top 6) 17/34;
  300 tokens with top 6, 13/34; 300 tokens with top 16 (about the same context tokens),
  17/34. Overall retrieval counts 9/27 and 11/21 against 12/25. With top 16, three
  comparison answers ended in `answer_truncated`.
- Offline check on fixed queries, to remove generation noise: for each of the 34 quotes
  I ranked its own book's chunks using the baseline run's final query (rewrite included),
  on four indexes of the same two books. Quotes found within rank N (of 34):

  | Chunk tokens (overlap) | top 3 | top 6 | top 10 | top 16 |
  |---|---|---|---|---|
  | 300 (50) | 9 | 16 | 18 | 20 |
  | 500 (80) | 15 | 18 | 21 | 27 |
  | 800 (120), current | 19 | 21 | 26 | 29 |
  | 1200 (150) | 20 | 22 | 25 | 29 |

  Smaller is clearly worse; 800 to 1200 sit on a plateau. At about equal context
  (800 x 6, 500 x 10, 300 x 16) they find 21, 21 and 20, so there is no gain from
  re-chunking. The hypothesis is refuted: chunk size is not the lever.
- What the check does show: the current setup finds 21 of 34 quotes in its book's top
  6 but 29 of 34 in the top 16, so a good reranker over about 16 candidates has up to
  8 quotes (24 points) of headroom. It also says what picking the book would be worth:
  ranking inside the correct book finds 21/34 at top 6 against 17/34 end to end.
- Decision: keep 800/120; do not merge a chunk-size change. Next experiment:
  retrieve about 16 and rerank to 6.
- Caveats: two books and one chunking strategy (token splitter); a quote counts only if
  it sits wholly in one chunk, which can penalise small chunks slightly (the overlap of
  50 tokens exceeds a typical quote); the offline ranks assume the right book is known.
  Extra indexes for 300, 500 and 1200 tokens remain in the eval database.

### Experiment 4: retrieve more candidates and rerank (adopted behind a setting)

- Date: 2026-11-26. Snapshots: `exp4-rerank16`, `exp4-rerank24`, `exp4-rerank32` and their
  `-holdout` pairs. Code: commit `6dd9d38` on the pushed branch `feat/rerank`.
- Hypothesis: experiment 3's rank analysis showed the right chunk usually sits in the top
  16 to 32 but not the top 6, so retrieving more candidates and letting the model pick
  the best 6 should recover it.
- Change: `RAG_RERANK_CANDIDATES` (0 = off, the default) nearest chunks are retrieved; one
  model call after the database session closes returns the numbers of the best 6
  (`RerankService`, `RERANK_PROMPT`). The prompt names each passage's book and pages.
  Unusable output or a provider error falls back to the nearest 6. The run snapshot
  keeps every candidate with its selection flag. 11 new and updated tests; suite passes.
- Result, over all 34 labeled quotes (dev plus holdout, failed cases included), quotes
  that reached the answer prompt:

  | Setting | Quotes in prompt | Comparison (of 20) | Judged correct | Failed turns | Rerank input |
  |---|---|---|---|---|---|
  | baseline-v2, 6 nearest | 17/34 | 6 | 19/28 | 1 | none |
  | retrieve 16, keep 6 | 21/34 | 9 | 20/27 | 2 | about 9,300 tokens |
  | retrieve 24, keep 6 | 26/34 | 15 | 22/29 | 0 | about 13,800 tokens |
  | retrieve 32, keep 6 | 29/34 | 16 | 23/28 | 1 | about 18,700 tokens |

  Direct and follow-up quotes also rose or held (7/8 direct and 5/6 follow-up with 16).
  Holdout: 7/7 quotes in the prompt with both 24 and 32 candidates, against 5/7 for the
  baseline.
- The reranker is not the limit. At every pool size it kept every quote that was in the
  candidate pool (21, 26 and 29 in the pool, the same numbers in the prompt). For
  `chat-008` with 24 candidates it put the *Time Machine* page 51 chunk (ranked 19th by
  distance) and the *Invisible Man* page 29 chunk (ranked 10th) at S1 and S2, exactly
  the labeled evidence. Pool size was the limit, and it matched the offline curve
  (top 24: 27 of 34, top 32: 29 of 34).
- Cost and latency: the rerank call reads about 9,300, 13,800 or 18,700 input tokens on
  top of the usual answer prompt, so a turn costs roughly three to five times the input
  tokens of plain nearest-6. Token counts are measured from the chunk text; latency was
  not measured. This is the main reason it is not on by default.
- Noise: one run per setting; the query rewrite is not deterministic, so expect roughly
  plus or minus 2 to 3 quotes between identical runs. The jump from 17 to 26 and 29 is
  larger than that, and consistent across dev and holdout, but 34 quotes is still small.
  `answer_truncated` still hit `chat-023` and `chat-026` in one run each; it is not
  related to reranking.
- Not tested: a cheaper reranker (a small cross-encoder, or a shorter text per passage),
  reranking only when the first search looks uncertain, more than two books, and whether
  the model-based ranker matches a trained one.
- Decision: merged on 2026-11-26 with the setting off by default (no behaviour change).
  Experiments 7 and 8 later measured the cost this entry left open and cut most of it.

### Experiment 5: is the DeepSeek model the bottleneck? (no)

- Date: 2026-12-04. Snapshots: `exp5-gpt55`, `exp5-gpt55-gptjudge`, `exp5-dsanswers-gptjudge`
  and their `-holdout` pairs. Code: commit `47632b5` on the pushed branch
  `feat/answer-provider` (based on `feat/rerank`): `CONVERSATION_PROVIDER` (deepseek or
  openai), optional reasoning effort, the OpenAI call shape (`max_completion_tokens`, no
  temperature, no user id), run stamps for answer model and provider, and
  `evals.chat.rejudge`, which re-grades a saved report's answers with another judge.
- Question: comparison answers are only 4 of 9 correct even with 15 of 20 quotes in the
  prompt. Is the answer model (`deepseek-v4-flash`) or the judge the cause?
- Method: two tests on the same benchmark with rerank 24 to 6. (1) `gpt-5.5` (reasoning
  effort low) writes the answers; rewrite, rerank and judge stay on DeepSeek. (2) The
  saved answers of each run are re-judged by `gpt-5.5`, which gives a 2 by 2 of answer
  model and judge over all 29 cases (dev plus holdout).
- Result, judged correct:

  | Answers by | Judge | Direct (8) | Follow-up (6) | Comparison (9) | Unanswerable (6) | All (29) |
  |---|---|---|---|---|---|---|
  | DeepSeek | DeepSeek | 7 | 5 | 4 | 6 | 22 |
  | DeepSeek | gpt-5.5 | 7 | 5 | 5 | 6 | 23 |
  | gpt-5.5 | DeepSeek | 7 | 6 | 5 | 6 | 24 |
  | gpt-5.5 | gpt-5.5 | 7 | 6 | 6 | 6 | 25 |

- The judge is not the problem. On identical answers the two judges agree on 28 of 29
  cases in both comparisons. The gpt-5.5 judge is slightly more lenient, flipping one
  case from wrong to right each time (`chat-025`, `chat-022`).
- The answer model is not the main problem. A much stronger model adds 2 of 29 cases
  (one follow-up, one comparison), within run-to-run noise. When the labeled evidence is
  all in the prompt, DeepSeek answers 14 of 15 correctly and gpt-5.5 15 of 16 (16 of 16
  under its own judge). When some or all of it is missing, DeepSeek gets 2 of 8 and
  gpt-5.5 3 of 7. The remaining failures follow missing evidence, so retrieval
  completeness is still the limit (27 of 34 quotes in the prompt with either model).
- One real difference: output tokens. DeepSeek bills 645 output tokens on average per
  answer (longest 1,919, close to the 2,000 cap that causes `answer_truncated`) against
  178 for gpt-5.5 (longest 385). Correction added after experiment 6: the visible answers
  are similar (about 197 and 139 tokens); the gap is DeepSeek's hidden reasoning (449 on
  average, 1,506 at most), which counts toward the cap. This entry first called the
  DeepSeek answers longer, which was wrong.
- Decision: keep DeepSeek for answers and judging. The provider setting stays on its
  branch; merging it needs the rerank branch first.
- Caveats: one run per cell; reasoning effort was low; rewrite, rerank and judge stayed on
  DeepSeek in the answer test; cost and latency of gpt-5.5 were not compared.

### Experiment 6: concise-answer prompt (adopted)

- Date: 2026-12-04. Snapshots: `exp6-concise`, `exp6-concise-holdout`. Code: commit
  `2ae36c1` on the pushed branch `feat/answer-length`.
- Cause of `answer_truncated`: DeepSeek's billed output includes hidden reasoning, and
  the 2,000-token cap covers both. Over the 29 cases the visible answer averaged 197
  tokens (longest 571) but reasoning averaged 449 (longest 1,506), so a long reasoning
  pass on a two-part question could push a turn over the cap.
- Change: the answer prompt now asks for the direct answer first, about 150 to 250 words
  unless the user asks for more, and one short paragraph or a few bullets per part of a
  multi-book question. The cap itself is unchanged.
- Result, rerank 24 to 6, all DeepSeek, over the same 29 cases:

  | | Before (`exp4-rerank24`) | After (`exp6-concise`) |
  |---|---|---|
  | Output tokens per turn, average | 645 | 421 |
  | Output tokens, longest | 1,919 | 1,130 |
  | Visible answer tokens, average | 197 | 182 |
  | Hidden reasoning tokens, average (longest) | 449 (1,506) | 239 (968) |
  | Judged correct | 22/29 | 21/29 |
  | Quotes in the prompt | 26/34 | 27/34 |
  | Failed turns | 0 | 0 |

  The longest turn went from about 4% under the cap to more than 40% under it.
  Correctness moved by one comparison case, which is within noise.
- Stress check: the five comparison cases that had truncated in earlier runs (`chat-007`,
  `-022`, `-025`, `-026`, `-023`), three runs each, 15 turns: 0 failed, 748 output tokens
  on average, longest 1,212 of 2,000.
- Decision: adopted. Neither benchmark run before the change had a truncation, so the
  evidence is the token distribution and the stress check, not a before and after count of
  failures.
- Caveats: one run per cell; a 150 to 250 word target may under-serve a question that
  needs more (the prompt allows longer when asked); reasoning still counts toward the cap,
  so raising it (`answer_tokens`, default 2,000) remains the other lever.

### Experiment 7: what reranking costs in time and tokens

- Date: 2026-12-05. Snapshots: `exp7-rerank0`, `exp7-rerank16`, `exp7-rerank24`,
  `exp7-rerank32` (dev set, with a `cost` block). Code: commit `e1f31f1` on
  `feat/eval-latency`, now merged; `evals.chat.probe` wraps the model and retrieval calls
  while each turn runs, and `evals.chat.cost` compares reports.
- Question: experiment 4 left latency unmeasured and put the token cost at about four
  times the input. What does a turn really cost?
- Method: the 23 dev questions (28 completed turns), one run per setting, run one after
  another. Times are in-process wall clock, so they leave out the Redis queue and the
  network to the browser; read them as relative costs between settings.
- Result, thinking left at its default:

  | Setting | Wait before text, median / slowest 5% | Total per turn, median / slowest 5% | Rerank call, average | Input tokens per turn | Output tokens per turn |
  |---|---|---|---|---|---|
  | No rerank | 1.1 s / 3.4 s | 5.3 s / 7.9 s | none | 3,978 | 429 |
  | Rerank 16 | 14.8 s / 44.7 s | 18.2 s / 48.5 s | 17.7 s | 14,052 (3.5x) | not recorded here |
  | Rerank 24 | 15.2 s / 47.6 s | 19.8 s / 52.6 s | 17.9 s | 18,697 (4.7x) | 4,240 (9.9x) |
  | Rerank 32 | 18.0 s / 38.9 s | 24.3 s / 42.5 s | 18.0 s | 23,782 (6.0x) | not recorded here |

- Finding: the rerank call took about 18 s on average whether it read 16 or 32 passages,
  so input size was not the cause. It returned about 3,700 tokens on average (up to
  16,000), almost all of them hidden reasoning, to produce a 20-token ranking. That
  delays the first word of every answer by about 14 s at the median and 44 s in the worst
  5%, and it multiplies output tokens roughly tenfold on top of the larger input.
- Correction: experiment 4 and the pages built from it described the cost as roughly four
  times the input tokens and said latency was unmeasured. Both were incomplete; the
  reasoning output and the delay were the larger costs.

### Experiment 8: rerank without thinking (adopted as the default)

- Date: 2026-12-05. Snapshots: `exp8-nothink24`, `exp8-nothink24-holdout`. Code: commit
  `180bb29` (the setting) and the default flip; `RAG_RERANK_THINKING` defaults to false.
- Hypothesis: the rerank call does not need DeepSeek's reasoning pass; switching it off
  should remove most of the delay with the same picks.
- Quick probe first: on one question with 24 candidates, thinking on took 5.4 to 10.0 s
  and 900 to 1,700 reasoning tokens; thinking off took 0.9 to 1.2 s and 21 tokens.
- Result, rerank 24 to 6, concise-answer prompt, dev plus holdout (29 questions):

  | | Thinking on (`exp6-concise`) | Thinking off (`exp8-nothink24`) |
  |---|---|---|
  | Quotes in the prompt | 27/34 | 27/34 |
  | Cross-book quotes | 15/20 | 15/20 |
  | Judged correct | 21/29 | 23/28 (one answer truncated) |

  The picks are not identical, but they find the same number of labeled quotes. The one
  failed turn is `chat-008`, `answer_truncated` at the answer stage, unrelated to ranking:
  it still happens about once in 29 turns after the concise-answer prompt.
- Cost and time, dev set (compare the no-rerank and thinking-on rows in experiment 7):

  | Setting | Wait before text, median / slowest 5% | Total per turn, median | Rerank call | Input tokens per turn | Output tokens per turn |
  |---|---|---|---|---|---|
  | No rerank | 1.1 s / 3.4 s | 5.3 s | none | 3,978 | 429 |
  | Rerank 24, thinking on | 15.2 s / 47.6 s | 19.8 s | 17.9 s | 18,697 | 4,240 |
  | Rerank 24, thinking off | 1.8 s / 4.2 s | 6.1 s | 0.9 s | 18,845 | 525 |

- Reading: with thinking off, reranking adds about 0.8 s to the median wait and 0.8 s to
  the median turn, and output tokens stay close to the baseline (525 against 429). What
  is left of the cost is input: about 4.7 times the input tokens per turn (about 14,900
  more), at your DeepSeek input price. That is a budget question, not a latency one.
- Decision: thinking off is the default for the rerank call. Reranking itself stays off
  by default (`RAG_RERANK_CANDIDATES=0`) until the input-token cost is accepted; the
  recommended setting is 24 candidates.
- Caveats: one run per setting, taken at different times, so provider load can move the
  timings; times are in-process; the quality check is the same 34 quotes and 29 questions
  as before.

## Backlog

Ideas to build later, not yet scheduled.

- Let the user choose which book(s) a question is answered from. Retrieval already
  accepts `document_ids`; this needs a field on the message request, a picker in the UI,
  and eval cases that scope a question to one book. Exact, free, and independent of how
  many books a project holds.
- When the answer says it could not find the detail, offer a recheck: "Search in a
  specific book" with a picker, then rerun the turn scoped to the chosen document(s)
  (the existing run retry is the natural hook). It needs a reliable "not found" signal,
  better as a flag from the answer stage than parsed from prose; the eval can measure
  how often it fires and how often the scoped rerun finds the answer.
- `answer_truncated` is addressed by the concise-answer prompt (experiment 6). If it ever
  returns, raise the output cap (`answer_tokens`, default 2,000).
- Score retrieval even when generation fails, so a failed turn no longer drops out of
  the retrieval metrics.
- Cut the rerank input cost (experiment 8 removed the delay and the reasoning output; the
  remaining cost is about 14,900 extra input tokens a turn): a small cross-encoder,
  shorter passage text, or rerank only when the first search looks uncertain; hybrid
  keyword plus vector search for rare names such as Marvel and Iping.

## Template

```
### Experiment N: short name
- Date / snapshot / commit:
- Hypothesis:
- Change:
- Before -> after (paste the compare output for the rows that moved):
- Cases that flipped, either way:
- Decision (kept / reverted) and why:
- What this does not prove:
```
