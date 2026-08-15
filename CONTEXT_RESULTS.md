# Context-window memory results

This rerun removes retrieval. Each episode presents Qwen with a sequential stream of labeled examples and evaluates future queries under fixed prompt budgets. The initial result file is superseded because its generation parser converted unrecognized output to the first label; the long-context experiment in `LONG_RESULTS.md` uses corrected parsing. The methods are:

- `window_context`: retain the most recent examples that fit the token budget.
- `compacted_context`: replace the stream with per-intent counts and representative examples.
- `ttt`: train a lightweight classifier on Qwen hidden states from the full stream; no query text is used for training.

Run: one 3-way episode, 6 stream examples per intent, 5 held-out queries, with budgets of 256, 1024, and 2048 tokens. This is a directional run with a small sample, not a statistically stable estimate.

| Budget | Window context | Compacted context | TTT |
|---:|---:|---:|---:|
| 256 | 100.0% | 66.7% | 33.3% |
| 1024 | 100.0% | 66.7% | 33.3% |
| 2048 | 100.0% | 66.7% | 33.3% |

The result is consistent with the hypothesis that the task stream is short and easy enough for Qwen to use directly. Compaction loses signal even when the nominal budget grows, while the lightweight TTT head does not benefit from the larger context budget because its learned state is already fixed after training on the stream.

The raw measurements are in `results/context_pressure_fixed.json`. The original larger invalid run is intentionally not used here; it was discarded after a left-padding output-decoding bug was found and corrected.
