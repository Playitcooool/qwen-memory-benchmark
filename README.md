# Qwen3.5 memory benchmark

This benchmark compares three episodic-memory strategies on [Banking77](https://huggingface.co/datasets/banking77):

- `context`: nearest labeled support example using TF–IDF retrieval.
- `ttt`: fit a lightweight multinomial classifier on Qwen hidden states using only the episode support set.
- `combined`: interpolate Qwen test-time classifier probabilities with lexical memory scores.

The query labels are held out until after prediction. The default run uses 10-way episodes, 4 labeled shots per intent, 100 queries, and 3 episodes.

## Run

```bash
uv sync
uv run python benchmark.py
```

For a smoke run:

```bash
uv run python benchmark.py --episodes 1 --queries 20 --n-way 5 --shots 2
```

Results are written to `results/benchmark.json`. The default model path is the local Transformers-format copy at `/Volumes/Samsung/lmstudio/lmstudio-community/Qwen:Qwen3.5-0.8B`; override it with `--model` if needed. The first run downloads Banking77 from Hugging Face.
