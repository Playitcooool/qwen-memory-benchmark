# Real long-context result: QASPER

This is the real-document run requested after the synthetic stress test. It uses the official [QASPER dataset](https://huggingface.co/datasets/allenai/qasper), specifically the dev split in `qasper-train-dev-v0.3.tgz`, with local `Qwen/Qwen3.5-0.8B`.

## Protocol

- 3 papers and 2 answered questions per paper: 6 questions total.
- Document lengths: 8,665, 8,854, and 9,443 model tokens. Every paper is longer than the 8,192-token budget.
- `window_context`: retain the final `W` document tokens, then append the question.
- `compacted_context`: query-independent extractive memory; retain the first and last sentence of each paragraph, then clip to `W` tokens.
- `ttt_lora`: causal next-token LoRA adaptation on one 1,024-token paper chunk per paper, one pass, `q_proj`/`v_proj`, rank 4, alpha 8, learning rate `1e-5`; the paper is removed before answering the question.
- TTT training uses float32 on Apple MPS because half-precision gradients produced NaNs. Frozen inference uses float16. No retrieval or synthetic facts are used.
- Scores are token-level F1 and exact match against all non-unanswerable human answer variants.

## Results

| Budget | Method | Questions | F1 | Exact match |
|---:|---|---:|---:|---:|
| 4,096 | Last-window context | 6 | 0.263 | 0.167 |
| 4,096 | Compacted context | 6 | 0.259 | 0.167 |
| 4,096 | LoRA TTT, 1 × 1,024-token update | 6 | 0.088 | 0.000 |
| 8,192 | Last-window context | 6 | 0.161 | 0.000 |
| 8,192 | Compacted context | 6 | 0.162 | 0.000 |
| 8,192 | LoRA TTT, 1 × 1,024-token update | 6 | 0.088 | 0.000 |

The complete per-question generations and gold answers are in [`results/qasper_real.json`](results/qasper_real.json).

## Interpretation

On this small real sample, compaction and a fixed last window are effectively tied. Increasing the available window from 4k to 8k does not improve Qwen's answer quality here. The bounded TTT configuration is lower than both context methods, but this is not yet a full-stream TTT result: it adapts on only one 1,024-token chunk, so its equal 4k/8k score is expected. A full-paper TTT run is implemented with `--ttt-max-chunks 0`, but it is substantially slower on the local MPS backend and should be treated as a separate, longer experiment.

## Reproduce

```bash
uv run python qasper_benchmark.py \
  --archive real-data/qasper-train-dev.tgz \
  --model "/Volumes/Samsung/lmstudio/lmstudio-community/Qwen:Qwen3.5-0.8B" \
  --papers 3 --questions-per-paper 2 \
  --budgets 4096 8192 --steps 1 --ttt-max-chunks 1 \
  --ttt-lr 1e-5 --max-new-tokens 32 \
  --output results/qasper_real.json
```
