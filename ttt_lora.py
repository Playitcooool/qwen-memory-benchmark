"""Causal-LM test-time training using a LoRA adapter on the long memory stream."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from long_memory_stress import count, make_stream, prompt
from benchmark import load_banking77


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/Volumes/Samsung/lmstudio/lmstudio-community/Qwen:Qwen3.5-0.8B")
    p.add_argument("--budgets", nargs="+", type=int, default=[4096, 8192])
    p.add_argument("--facts", type=int, default=30)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="auto")
    p.add_argument("--output", default="results/ttt_lora.json")
    return p.parse_args()


def generate(model, tokenizer, prompts, labels, device):
    tokenizer.padding_side = "left"
    batch = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(device)
    width = batch["input_ids"].shape[1]
    with torch.inference_mode():
        output = model.generate(**batch, max_new_tokens=5, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    answers, raw_outputs = [], []
    for row in output:
        text = tokenizer.decode(row[width:], skip_special_tokens=True).lower()
        raw_outputs.append(text.strip())
        answers.append(next((label for label in labels if label in text), None))
    return answers, raw_outputs


def main():
    a = parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    train, _ = load_banking77(Path("hf-cache") / "banking77")
    distractors = [x["text"] for x in train]
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    results = []
    for budget in a.budgets:
        stream, facts, labels = make_stream(tokenizer, distractors, budget, a.facts, 100 + budget)
        queries = [facts[0], facts[len(facts) // 2], facts[-1]]
        model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, trust_remote_code=True,
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device)
        model.config.use_cache = False
        peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, lora_dropout=0.0,
                                 target_modules=["q_proj", "v_proj"])
        model = get_peft_model(model, peft_config)
        model.train()
        optimizer = torch.optim.AdamW((x for x in model.parameters() if x.requires_grad), lr=a.lr)
        ids = tokenizer(stream, add_special_tokens=False)["input_ids"]
        chunk_len = min(1024, budget)
        chunks = [ids[i:i + chunk_len] for i in range(0, len(ids), chunk_len) if len(ids[i:i + chunk_len]) > 16]
        t0 = time.perf_counter()
        for step in range(a.steps):
            chunk = chunks[(step * max(1, len(chunks) // a.steps)) % len(chunks)]
            batch = {"input_ids": torch.tensor([chunk], device=device), "attention_mask": torch.ones((1, len(chunk)), device=device)}
            output = model(**batch, labels=batch["input_ids"])
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        train_ms = (time.perf_counter() - t0) * 1000
        model.eval()
        # The original memory stream is removed. Only the adapted weights remain.
        pred, raw_outputs = generate(model, tokenizer, [prompt("", x["key"], labels) for x in queries], labels, device)
        results.append({"method": "ttt_lora", "budget_tokens": budget, "steps": a.steps,
                        "accuracy": sum(x == y["value"] for x, y in zip(pred, queries)) / len(queries),
                        "predictions": pred, "raw_outputs": raw_outputs, "answers": [x["value"] for x in queries],
                        "adaptation_ms": train_ms, "stream_tokens": len(ids)})
        print(f"budget={budget} steps={a.steps} accuracy={results[-1]['accuracy']:.3f} adaptation_ms={train_ms:.0f}")
        del model, optimizer
        if device.type == "mps": torch.mps.empty_cache()
        if device.type == "cuda": torch.cuda.empty_cache()
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
