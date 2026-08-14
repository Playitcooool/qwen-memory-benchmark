# Benchmark results

Run date: 2026-08-14

Model: local Transformers checkpoint `/Volumes/Samsung/lmstudio/lmstudio-community/Qwen:Qwen3.5-0.8B`

Dataset: Banking77, using a deterministic per-intent 80/20 holdout from 9,400 downloaded training rows because the official test endpoint was rate-limited during the run.

Protocol: 3 episodes, 10 intents per episode, 4 labeled support examples per intent, 100 held-out queries per episode. Query labels were not used before prediction.

| Method | Accuracy | Macro-F1 | Mean method time/query |
|---|---:|---:|---:|
| Context retrieval | 68.9% | 68.6% | 0.13 ms |
| Test-time training | 65.1% | 64.1% | 0.35 ms |
| Combined | **69.5%** | **68.8%** | 0.32 ms |

The combined method improved accuracy by 0.6 percentage points over context retrieval and 4.4 points over test-time training. The result is an episodic holdout benchmark, not a claim on the official Banking77 test split.
