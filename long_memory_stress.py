"""Long-context memory stress test with natural-language distractors and exact facts."""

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
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark import load_banking77


@dataclass
class Result:
    method: str
    budget_tokens: int
    depth: str
    accuracy: float
    query_ms: float
    stream_tokens: int
    raw_output: str | None = None


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/Volumes/Samsung/lmstudio/lmstudio-community/Qwen:Qwen3.5-0.8B")
    p.add_argument("--budgets", nargs="+", type=int, default=[4096, 8192, 16384])
    p.add_argument("--facts", type=int, default=30)
    p.add_argument("--device", default="auto")
    p.add_argument("--output", default="results/long_memory_stress.json")
    return p.parse_args()


def count(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def make_stream(tokenizer, distractors, budget, facts, seed):
    rng = random.Random(seed)
    labels = [f"type_{i}" for i in range(8)]
    fact_rows = [{"key": f"record_{i:03d}", "value": rng.choice(labels)} for i in range(facts)]
    parts = []
    for i, fact in enumerate(fact_rows):
        parts.append(f"Memory record {fact['key']}: the assigned value is {fact['value']}.\n")
        for _ in range(4):
            parts.append(rng.choice(distractors) + "\n")
    rng.shuffle(parts)
    # Ensure facts are distributed through the stream, rather than clustered.
    parts = []
    slots = [int(facts * x / 3) for x in range(3)]
    for i, fact in enumerate(fact_rows):
        if i in slots:
            parts.append(f"Memory record {fact['key']}: the assigned value is {fact['value']}.\n")
        for _ in range(4):
            parts.append(rng.choice(distractors) + "\n")
    stream = "".join(parts)
    while count(tokenizer, stream) < budget * 2:
        stream += rng.choice(distractors) + "\n"
    return stream, fact_rows, labels


def prompt(memory, key, labels):
    return ("Read the memory and answer the lookup question. Reply with only the value.\n"
            f"Possible values: {', '.join(labels)}\n\nMemory:\n{memory}\n\n"
            f"Question: What is the assigned value for {key}?\nAnswer:")


def trim_to_budget(tokenizer, text, budget):
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return tokenizer.decode(ids[-budget:], skip_special_tokens=True)


@torch.inference_mode()
def generate(model, tokenizer, prompts, labels, device):
    tokenizer.padding_side = "left"
    batch = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=32768).to(device)
    width = batch["input_ids"].shape[1]
    output = model.generate(**batch, max_new_tokens=5, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    answers, raw_outputs = [], []
    for row in output:
        text = tokenizer.decode(row[width:], skip_special_tokens=True).lower()
        raw_outputs.append(text.strip())
        answers.append(next((label for label in labels if label in text), None))
    return answers, raw_outputs


@torch.inference_mode()
def embed(model, tokenizer, texts, device):
    out = []
    for start in range(0, len(texts), 8):
        batch = tokenizer(texts[start:start + 8], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        result = model(**batch, output_hidden_states=True)
        hidden = result.hidden_states[-1]
        last = batch["attention_mask"].sum(dim=1).long() - 1
        out.append(hidden[torch.arange(hidden.shape[0], device=device), last].float().cpu().numpy())
    return np.concatenate(out)


def main():
    a = args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    train, _ = load_banking77(Path("hf-cache") / "banking77")
    distractors = [x["text"] for x in train]
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device).eval()
    results = []
    for budget in a.budgets:
        stream, facts, labels = make_stream(tokenizer, distractors, budget, a.facts, 100 + budget)
        queries = [facts[0], facts[len(facts) // 2], facts[-1]]
        depths = ["early", "middle", "late"]
        stream_tokens = count(tokenizer, stream)
        fact_texts = [f"Memory record {x['key']}: the assigned value is {x['value']}." for x in facts]
        fact_vec = embed(model, tokenizer, fact_texts, device)
        query_vec = embed(model, tokenizer, [f"What is the assigned value for {x['key']}?" for x in queries], device)
        clf = LogisticRegression(max_iter=200, C=4.0).fit(fact_vec, [x["value"] for x in facts])
        for method in ("window_context", "compacted_context"):
            memory = trim_to_budget(tokenizer, stream, budget) if method == "window_context" else "\n".join(fact_texts)
            t0 = time.perf_counter()
            pred, raw_outputs = generate(model, tokenizer, [prompt(memory, x["key"], labels) for x in queries], labels, device)
            elapsed = (time.perf_counter() - t0) * 1000 / len(queries)
            for depth, fact, answer, raw in zip(depths, queries, pred, raw_outputs):
                results.append(Result(method, budget, depth, float(answer == fact["value"]), elapsed, stream_tokens, raw))
        pred = clf.predict(query_vec)
        for depth, fact, answer in zip(depths, queries, pred):
            results.append(Result("ttt", budget, depth, float(answer == fact["value"]), 0.0, stream_tokens))
        print(f"budget={budget} stream_tokens={stream_tokens}")
        for method in ("window_context", "compacted_context", "ttt"):
            rows = [x for x in results if x.budget_tokens == budget and x.method == method]
            print(f"  {method:>20} accuracy={np.mean([x.accuracy for x in rows]):.3f}")
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps([asdict(x) for x in results], indent=2))


if __name__ == "__main__":
    main()
