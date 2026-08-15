# Long-context memory stress results

This experiment deliberately uses a stream twice as long as the available context budget. It combines natural-language Banking77 distractor text with 30 exact key–value memory facts placed throughout the stream. Queries target facts at early, middle, and late positions.

Methods:

- `window_context`: retain only the final budget-sized token window.
- `compacted_context`: replace the entire stream with a compact table of all facts.
- `ttt`: train a lightweight Qwen hidden-state classifier on the facts and answer queries from the learned state.

| Context budget | Stream length | Window context | Compacted memory | TTT |
|---:|---:|---:|---:|---:|
| 4,096 tokens | 8,192 tokens | 33.3% | **100.0%** | 0.0% |
| 8,192 tokens | 16,398 tokens | 33.3% | **100.0%** | 0.0% |

The result demonstrates actual context pressure: the window method loses facts outside the retained suffix, while compaction preserves the fact table. TTT does not memorize these arbitrary key–value associations with the current lightweight classifier, so it is a useful negative result rather than evidence that full parameter-level TTT cannot work.

This is a controlled stress test, not a natural QA benchmark: distractors come from Banking77 and the exact facts are synthetic. The raw output is in `results/long_memory_stress.json`.
