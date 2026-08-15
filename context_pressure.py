"""Compare fixed-window context, compacted context, and test-time training."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark import load_banking77


@dataclass
class Result:
    method: str
    budget_tokens: int
    episode: int
    queries: int
    accuracy: float
    macro_f1: float
    mean_query_ms: float
    stream_examples: int
    stream_tokens: int


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/Volumes/Samsung/lmstudio/lmstudio-community/Qwen:Qwen3.5-0.8B")
    p.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024, 2048])
    p.add_argument("--n-way", type=int, default=10)
    p.add_argument("--stream-per-label", type=int, default=8)
    p.add_argument("--queries", type=int, default=30)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--device", default="auto")
    p.add_argument("--output", default="results/context_pressure.json")
    return p.parse_args()


def make_episode(train, test, args, seed):
    rng = random.Random(seed)
    labels = rng.sample(sorted({x["label"] for x in train}), args.n_way)
    stream, queries = [], []
    for label in labels:
        tr = [x for x in train if x["label"] == label]
        te = [x for x in test if x["label"] == label]
        stream.extend(rng.sample(tr, args.stream_per_label))
        queries.extend(rng.sample(te, max(1, args.queries // args.n_way)))
    rng.shuffle(stream)
    rng.shuffle(queries)
    return stream, queries[: args.queries], labels


def token_count(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def example_line(row):
    return f"Example user: {row['text']}\nExample intent: {row['label']}"


def prompt_for(memory, query, labels):
    return (
        "Classify the user request into exactly one intent. Reply with only the intent name.\n"
        f"Allowed intents: {', '.join(labels)}\n\n"
        f"Memory:\n{memory}\n\nUser request: {query}\nIntent:"
    )


def window_memory(stream, query, labels, budget, tokenizer):
    chosen = []
    for row in reversed(stream):
        candidate = [example_line(row), *chosen]
        if token_count(tokenizer, prompt_for("\n".join(candidate), query, labels)) > budget:
            break
        chosen = candidate
    return "\n".join(chosen)


def compacted_memory(stream, query, labels, budget, tokenizer):
    grouped = {label: [] for label in labels}
    for row in stream:
        grouped[row["label"]].append(row["text"])
    lines = []
    for label in labels:
        examples = grouped[label]
        # This is extractive compaction: count all observations and retain two
        # short representatives, without retrieval or query-dependent selection.
        reps = examples[:1] + (examples[-1:] if len(examples) > 1 else [])
        line = f"Intent {label}: observed {len(examples)} examples; " + " | ".join(reps)
        candidate = lines + [line]
        if token_count(tokenizer, prompt_for("\n".join(candidate), query, labels)) > budget:
            break
        lines = candidate
    return "\n".join(lines)


@torch.inference_mode()
def embed(model, tokenizer, texts, device):
    vectors = []
    for start in range(0, len(texts), 8):
        batch = tokenizer(texts[start : start + 8], return_tensors="pt", padding=True,
                          truncation=True, max_length=256).to(device)
        output = model(**batch, output_hidden_states=True)
        hidden = output.hidden_states[-1]
        last = batch["attention_mask"].sum(dim=1).long() - 1
        vectors.append(hidden[torch.arange(hidden.shape[0], device=device), last].float().cpu().numpy())
    return np.concatenate(vectors)


@torch.inference_mode()
def generate_intents(model, tokenizer, prompts, labels, device, batch_size=4):
    predictions = []
    for start in range(0, len(prompts), batch_size):
        batch = tokenizer(prompts[start : start + batch_size], return_tensors="pt", padding=True,
                          truncation=True, max_length=4096).to(device)
        input_width = batch["input_ids"].shape[1]
        output = model.generate(**batch, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        for row in output:
            new_tokens = row[input_width:]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True).lower().strip()
            normalized = text.replace(" ", "_").replace("-", "_")
            predictions.append(next((label for label in labels if label.lower() in normalized or label.lower() in text), labels[0]))
    return predictions


def main():
    args = parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    train, test = load_banking77(Path("hf-cache") / "banking77")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device).eval()
    all_results = []
    for episode in range(args.episodes):
        stream, queries, labels = make_episode(train, test, args, args.seed + episode)
        stream_vec = embed(model, tokenizer, [x["text"] for x in stream], device)
        query_vec = embed(model, tokenizer, [x["text"] for x in queries], device)
        clf = LogisticRegression(max_iter=150, C=2.0, solver="lbfgs").fit(stream_vec, [x["label"] for x in stream])
        truth = [x["label"] for x in queries]
        stream_tokens = sum(token_count(tokenizer, x["text"]) for x in stream)
        for budget in args.budgets:
            for method in ("window_context", "compacted_context"):
                t0 = time.perf_counter()
                prompts = []
                for query in queries:
                    memory = window_memory(stream, query["text"], labels, budget, tokenizer) if method == "window_context" else compacted_memory(stream, query["text"], labels, budget, tokenizer)
                    prompts.append(prompt_for(memory, query["text"], labels))
                predictions = generate_intents(model, tokenizer, prompts, labels, device)
                elapsed = (time.perf_counter() - t0) * 1000 / len(queries)
                all_results.append(Result(method, budget, episode, len(queries), accuracy_score(truth, predictions), f1_score(truth, predictions, average="macro"), elapsed, len(stream), stream_tokens))
            t0 = time.perf_counter()
            ttt_pred = clf.predict(query_vec)
            elapsed = (time.perf_counter() - t0) * 1000 / len(queries)
            all_results.append(Result("ttt", budget, episode, len(queries), accuracy_score(truth, ttt_pred), f1_score(truth, ttt_pred, average="macro"), elapsed, len(stream), stream_tokens))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps([asdict(x) for x in all_results], indent=2))
    for budget in args.budgets:
        print(f"\nBudget {budget} tokens")
        for method in ("window_context", "compacted_context", "ttt"):
            rows = [x for x in all_results if x.budget_tokens == budget and x.method == method]
            print(f"{method:>20} accuracy={np.mean([x.accuracy for x in rows]):.3f} macro_f1={np.mean([x.macro_f1 for x in rows]):.3f} query_ms={np.mean([x.mean_query_ms for x in rows]):.2f}")


if __name__ == "__main__":
    main()
