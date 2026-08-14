"""Memory benchmark for Qwen3.5-0.8B on episodic Banking77 intent classification."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors
from transformers import AutoModel, AutoTokenizer


@dataclass
class Result:
    method: str
    n_way: int
    shots: int
    queries: int
    accuracy: float
    macro_f1: float
    mean_query_ms: float
    peak_gpu_mb: float | None
    support_examples: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/Volumes/Samsung/lmstudio/lmstudio-community/Qwen:Qwen3.5-0.8B")
    p.add_argument("--n-way", type=int, default=10)
    p.add_argument("--shots", type=int, default=4)
    p.add_argument("--queries", type=int, default=100)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="auto")
    p.add_argument("--output", default="results/benchmark.json")
    return p.parse_args()


def make_episode(train, test, n_way: int, shots: int, queries: int, rng: random.Random):
    labels = sorted(set(train["label"]))
    chosen = rng.sample(labels, n_way)
    support, query = [], []
    for label in chosen:
        tr = [x for x in train if x["label"] == label]
        te = [x for x in test if x["label"] == label]
        support.extend(rng.sample(tr, shots))
        query.extend(rng.sample(te, min(len(te), max(1, queries // n_way))))
    rng.shuffle(query)
    return support, query[:queries], chosen


@torch.inference_mode()
def embed(model, tokenizer, texts: list[str], device: torch.device) -> np.ndarray:
    out = []
    for start in range(0, len(texts), 16):
        batch = tokenizer(texts[start : start + 16], return_tensors="pt", padding=True,
                          truncation=True, max_length=256).to(device)
        hidden = model(**batch).last_hidden_state
        last = batch["attention_mask"].sum(dim=1).long() - 1
        out.append(hidden[torch.arange(hidden.shape[0], device=device), last].float().cpu().numpy())
    return np.concatenate(out)


def context_memory(support, query):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    x = vectorizer.fit_transform([x["text"] for x in support])
    q = vectorizer.transform([x["text"] for x in query])
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(x)
    _, ids = nn.kneighbors(q)
    return [support[i[0]]["label"] for i in ids]


def ttt_memory(support, query, support_vec, query_vec):
    clf = LogisticRegression(max_iter=100, C=2.0, solver="lbfgs")
    clf.fit(support_vec, [x["label"] for x in support])
    return clf.predict(query_vec), clf.predict_proba(query_vec), clf.classes_


def combined_memory(support, query, support_vec, query_vec):
    pred, probs, classes = ttt_memory(support, query, support_vec, query_vec)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    sx = vec.fit_transform([x["text"] for x in support])
    qx = vec.transform([x["text"] for x in query])
    nn = NearestNeighbors(n_neighbors=min(3, len(support)), metric="cosine").fit(sx)
    distances, ids = nn.kneighbors(qx)
    scores = np.zeros_like(probs)
    for row, (ds, row_ids) in enumerate(zip(distances, ids)):
        for d, idx in zip(ds, row_ids):
            scores[row, list(classes).index(support[idx]["label"])] += 1.0 / (d + 1e-3)
    scores /= scores.sum(axis=1, keepdims=True)
    return classes[np.argmax(0.7 * probs + 0.3 * scores, axis=1)]


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    cache = os.environ.get("HF_HOME", str(Path("hf-cache").resolve()))
    ds = load_dataset("banking77", cache_dir=cache)
    train = [{"text": x["text"], "label": ds["train"].features["label"].int2str(x["label"])} for x in ds["train"]]
    test = [{"text": x["text"], "label": ds["test"].features["label"].int2str(x["label"])} for x in ds["test"]]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device).eval()
    results = []
    for episode in range(args.episodes):
        support, query, _ = make_episode(train, test, args.n_way, args.shots, args.queries, random.Random(args.seed + episode))
        sv = embed(model, tokenizer, [x["text"] for x in support], device)
        qv = embed(model, tokenizer, [x["text"] for x in query], device)
        truth = [x["label"] for x in query]
        for method in ("context", "ttt", "combined"):
            t0 = time.perf_counter()
            if method == "context": pred = context_memory(support, query)
            elif method == "ttt": pred, _, _ = ttt_memory(support, query, sv, qv)
            else: pred = combined_memory(support, query, sv, qv)
            ms = (time.perf_counter() - t0) * 1000 / len(query)
            results.append(Result(method, args.n_way, args.shots, len(query), accuracy_score(truth, pred), f1_score(truth, pred, average="macro"), ms, torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None, len(support)))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps([asdict(r) for r in results], indent=2))
    for method in ("context", "ttt", "combined"):
        rows = [r for r in results if r.method == method]
        print(f"{method:>9}  accuracy={np.mean([r.accuracy for r in rows]):.3f}  macro_f1={np.mean([r.macro_f1 for r in rows]):.3f}  query_ms={np.mean([r.mean_query_ms for r in rows]):.2f}")


if __name__ == "__main__":
    main()
