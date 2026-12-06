# configs/final.yaml: cost and time (estimates; the budget stage prints the figure from pilot-measured tokens)

List prices per 1M tokens (verify before running): deepseek-v4-flash $0.14 in (cache miss) / $0.28 out; gpt-5.4-nano
$0.20 / $1.25; gpt-4o-mini $0.15 / $0.60. Reasoning tokens bill as output. Upper-bound call counts (synthetic-news check).

| agent | calls | est. cost |
|---|---|---|
| deepseek-v4-flash (3 seeds; 3 tracks; severity sweep) | ~303,000 | ~$18 |
| deepseek-v4-flash thinking (40 dates/split) | ~44,000 | ~$12 (range $7-25) |
| gpt-5.4-nano, reasoning none | ~76,000 | ~$10 |
| gpt-5.4-nano, reasoning low (40 dates/split) | ~44,000 | ~$25 (range $15-45) |
| gpt-4o-mini (1 seed) | ~76,000 | ~$6 |
| deepseek-v4-flash ablations (no-defence, robust, logprob, 5-sample) | ~184,000 | ~$10 |
| studies (memorisation probe, LLM judge, audit) | ~16,000 | ~$2 |
| **total** | **~743,000** | **~$83 (range ~$65-120)** |

`budget_usd: 120`; above that, the pre-registered `budget_trim` steps apply automatically and are recorded in FINAL_REPORT.md.
Time: DeepSeek (no fixed rate limit) and OpenAI run in parallel; expect ~5-10 h of model calls (longer on a low OpenAI tier;
the client adapts), plus ~0.5-1 h data download and ~45 min analysis.
