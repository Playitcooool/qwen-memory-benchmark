# Long-context memory stress results

This experiment deliberately uses a stream twice as long as the available context budget. It combines natural-language Banking77 distractor text with 30 exact key–value memory facts placed throughout the stream. Queries target facts at early, middle, and late positions.

Methods:

- `window_context`: retain only the final budget-sized token window.
- `compacted_context`: replace the entire stream with a compact table of all facts.
- `ttt_head`: train a lightweight Qwen hidden-state classifier on the facts and answer queries from the learned state.
- `ttt_lora`: update LoRA adapters with causal next-token loss on the memory stream, then answer without the original stream.

| Context budget | Stream length | Window context | Compacted memory | TTT head | TTT LoRA |
|---:|---:|---:|---:|---:|---:|
| 4,096 tokens | 8,192 tokens | 0.0% | **100.0%** | 0.0% | 33.3% |
| 8,192 tokens | 16,398 tokens | 0.0% | **100.0%** | 0.0% | 33.3% |

The result demonstrates actual context pressure: the window method loses facts outside the retained suffix, while compaction preserves the fact table. LoRA TTT remains at chance level here, even after 10 steps at 4k tokens, because next-token adaptation on raw records does not train the later lookup-question format; it adapts continuation behavior rather than an explicit associative query objective.

The 0.0% direct-window score is not a claim that Qwen cannot answer from a full context; its generated output was `assistant` for these prompts. It means the model did not follow the exact-value output format after the relevant facts were truncated.

The LoRA implementation is in `ttt_lora.py`; corrected results are in `results/ttt_lora_corrected.json`. Earlier result files used a fallback-to-first-label parser and are superseded.

This is a controlled stress test, not a natural QA benchmark: distractors come from Banking77 and the exact facts are synthetic. The raw output is in `results/long_memory_stress.json`.
