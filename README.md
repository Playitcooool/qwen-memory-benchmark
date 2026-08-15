# Qwen3.5 memory benchmark

This benchmark compares three episodic-memory strategies on [Banking77](https://huggingface.co/datasets/banking77):

- `context`: nearest labeled support example using TF–IDF retrieval.
- `ttt`: fit a lightweight multinomial classifier on Qwen hidden states using only the episode support set.
- `combined`: interpolate Qwen test-time classifier probabilities with lexical memory scores.

The query labels are held out until after prediction. The default run uses 10-way episodes, 4 labeled shots per intent, 100 queries, and 3 episodes. If the official test split cannot be downloaded, the runner creates a deterministic per-intent 80/20 holdout from the downloaded training rows and records the same protocol in the output metadata.

## Run

```bash
uv sync
uv run python benchmark.py
```

For a smoke run:

```bash
uv run python benchmark.py --episodes 1 --queries 20 --n-way 5 --shots 2
```

Results are written to `results/benchmark.json`. The default model path is the local Transformers-format copy at `/Volumes/Samsung/lmstudio/lmstudio-community/Qwen:Qwen3.5-0.8B`; override it with `--model` if needed. The first run retrieves Banking77 rows through the Hugging Face dataset viewer API.

See [RESULTS.md](RESULTS.md) for the original retrieval benchmark and [CONTEXT_RESULTS.md](CONTEXT_RESULTS.md) for the context-window experiment.

Run the no-retrieval experiment with:

```bash
.venv/bin/python context_pressure.py --episodes 1 --queries 5 --n-way 3 --stream-per-label 6 --budgets 256 1024 2048
```

For long-context pressure, run `long_memory_stress.py` with 4k–32k budgets. See [LONG_RESULTS.md](LONG_RESULTS.md).

The standard causal-LM LoRA TTT implementation is in `ttt_lora.py` and requires `peft`.
