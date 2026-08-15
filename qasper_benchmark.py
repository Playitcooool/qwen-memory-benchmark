"""Real QASPER long-document benchmark for context compaction versus LoRA TTT."""

from __future__ import annotations

import argparse
import json
import re
import tarfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Result:
    method: str
    budget_tokens: int
    paper_id: str
    question_id: str
    answer_f1: float
    exact_match: float
    raw_output: str
    answer_text: str
    document_tokens: int
    gold_answers: list[str]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", default="real-data/qasper-train-dev.tgz")
    p.add_argument("--model", default="/Volumes/Samsung/lmstudio/lmstudio-community/Qwen:Qwen3.5-0.8B")
    p.add_argument("--budgets", nargs="+", type=int, default=[4096, 8192])
    p.add_argument("--papers", type=int, default=3)
    p.add_argument("--questions-per-paper", type=int, default=2)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--ttt-max-chunks", type=int, default=0)
    p.add_argument("--ttt-lr", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--skip-ttt", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--output", default="results/qasper_real.json")
    return p.parse_args()


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def f1_score(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    overlap = sum(min(p.count(x), g.count(x)) for x in set(g))
    if not overlap:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def answer_variants(qa):
    """Return all non-abstaining human answers for one QASPER question."""
    variants = []
    for annotation in qa.get("answers", []):
        answer = annotation.get("answer", {})
        if answer.get("unanswerable"):
            continue
        spans = answer.get("extractive_spans") or []
        if spans:
            variants.append(" ".join(spans))
        elif answer.get("free_form_answer"):
            variants.append(answer["free_form_answer"])
        elif answer.get("yes_no") is not None:
            variants.append("yes" if answer["yes_no"] else "no")
    return list(dict.fromkeys(variants))


def score_prediction(prediction, gold_answers):
    if not gold_answers:
        return 0.0, 0.0
    f1 = max(f1_score(prediction, gold) for gold in gold_answers)
    em = float(any(normalize(prediction) == normalize(gold) for gold in gold_answers))
    return f1, em


def answer_text(raw_output):
    """Remove Qwen's optional hidden-reasoning wrapper before scoring."""
    if "</think>" in raw_output:
        raw_output = raw_output.split("</think>", 1)[1]
    raw_output = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL)
    return raw_output.strip()


def read_qasper(path):
    with tarfile.open(path, "r:gz") as archive:
        member = next(x for x in archive.getmembers() if x.name.endswith("qasper-dev-v0.3.json"))
        return json.loads(archive.extractfile(member).read())


def flatten_paper(paper):
    pieces = [paper["title"], paper.get("abstract", "")]
    for section in paper.get("full_text", []):
        pieces.append(section.get("section_name", ""))
        pieces.extend(section.get("paragraphs", []))
    return "\n\n".join(x for x in pieces if x)


def select_examples(raw, tokenizer, papers, questions_per_paper, min_document_tokens):
    selected = []
    for paper_id, paper in raw.items():
        document = flatten_paper(paper)
        document_tokens = len(tokenizer(document, add_special_tokens=False)["input_ids"])
        if document_tokens < min_document_tokens:
            continue
        kept = []
        for qa in paper.get("qas", []):
            gold_answers = answer_variants(qa)
            if gold_answers:
                kept.append({"paper_id": paper_id, "question_id": qa["question_id"], "question": qa["question"], "gold_answers": gold_answers, "document": document, "document_tokens": document_tokens})
            if len(kept) == questions_per_paper:
                break
        if kept:
            selected.extend(kept)
        if len({x["paper_id"] for x in selected}) >= papers:
            break
    return selected


def prompt(document, question):
    return f"Answer the question using the paper. Do not show reasoning; give a concise answer only.\n\nPaper:\n{document}\n\nQuestion: {question}\nAnswer:"


def compact(document, tokenizer, budget):
    # Query-independent extractive compaction: keep section headers plus the
    # first and last sentence of each paragraph, in original order.
    pieces = []
    for paragraph in document.split("\n\n"):
        sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
        if sentences:
            pieces.append(sentences[0])
        if len(sentences) > 1:
            pieces.append(sentences[-1])
    ids = tokenizer("\n".join(pieces), add_special_tokens=False)["input_ids"]
    return tokenizer.decode(ids[:budget], skip_special_tokens=True)


def load_model(model_path, device, for_training=False):
    if for_training and device.type == "mps":
        dtype = torch.float32
    elif device.type in ("cuda", "mps"):
        dtype = torch.float16
    else:
        dtype = torch.float32
    return AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=True,
        # Float32 is required for stable gradients on Apple's MPS backend;
        # frozen inference can use the faster half-precision path.
        torch_dtype=dtype,
    ).to(device)


def train_on_document(model, tokenizer, document, device, steps, learning_rate, grad_clip, max_chunks):
    """Causal-LM TTT over the whole paper, streamed in 1024-token chunks."""
    ids = tokenizer(document, add_special_tokens=False)["input_ids"]
    if len(ids) < 32:
        return
    optimizer = torch.optim.AdamW(
        (x for x in model.parameters() if x.requires_grad),
        lr=learning_rate,
        weight_decay=0.0,
    )
    chunk_size = 1024
    losses = []
    model.train()
    for _ in range(steps):
        for chunk_index, start in enumerate(range(0, len(ids), chunk_size)):
            if max_chunks and chunk_index >= max_chunks:
                break
            chunk = ids[start : start + chunk_size]
            if len(chunk) < 32:
                continue
            batch = {
                "input_ids": torch.tensor([chunk], device=device),
                "attention_mask": torch.ones((1, len(chunk)), device=device),
            }
            loss = model(**batch, labels=batch["input_ids"]).loss
            loss.backward()
            # clip_grad_norm_ performs a host synchronization on MPS. The
            # conservative 1e-5 rate is stable in float32, so keep clipping
            # for CUDA/CPU and skip that synchronization on MPS.
            if device.type != "mps":
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            # Do not synchronize MPS to CPU after every chunk. A single
            # reduction at the end is enough for the diagnostic train loss.
            losses.append(loss.detach())
    del optimizer
    if not losses:
        return float("nan")
    return float(torch.stack(losses).mean().cpu())


def reset_adapter(model, initial_state):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.copy_(initial_state[name])


@torch.inference_mode()
def generate(model, tokenizer, prompts, device, max_new_tokens):
    tokenizer.padding_side = "left"
    batch = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=32768).to(device)
    width = batch["input_ids"].shape[1]
    output = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return [tokenizer.decode(row[width:], skip_special_tokens=True).strip() for row in output]


def main():
    a = parse_args()
    if a.device == "auto":
        if torch.cuda.is_available():
            device_name = "cuda"
        elif torch.backends.mps.is_available():
            device_name = "mps"
        else:
            device_name = "cpu"
    else:
        device_name = a.device
    device = torch.device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    raw = read_qasper(a.archive)
    min_document_tokens = max(a.budgets)
    examples = select_examples(raw, tokenizer, a.papers, a.questions_per_paper, min_document_tokens)
    if not examples:
        raise RuntimeError(f"No answered QASPER examples with at least {min_document_tokens} tokens found")
    print(f"selected {len(examples)} questions from {len({x['paper_id'] for x in examples})} papers; document_tokens={[x['document_tokens'] for x in examples]}")
    results = []
    for budget in a.budgets:
        base = load_model(a.model, device, for_training=False).eval()
        for method in ("window_context", "compacted_context"):
            prompts = []
            for x in examples:
                doc = x["document"]
                if method == "window_context":
                    ids = tokenizer(doc, add_special_tokens=False)["input_ids"]
                    doc = tokenizer.decode(ids[-budget:], skip_special_tokens=True)
                else:
                    doc = compact(doc, tokenizer, budget)
                prompts.append(prompt(doc, x["question"]))
            t0 = time.perf_counter()
            outputs = generate(base, tokenizer, prompts, device, a.max_new_tokens)
            print(f"budget={budget} method={method} query_ms={(time.perf_counter()-t0)*1000/len(outputs):.0f}")
            for x, output in zip(examples, outputs):
                answer = answer_text(output)
                f1, em = score_prediction(answer, x["gold_answers"])
                results.append(Result(method, budget, x["paper_id"], x["question_id"], f1, em, output, answer, x["document_tokens"], x["gold_answers"]))
        del base
        if a.skip_ttt:
            continue
        # Fresh model for each budget ensures the TTT state cannot leak across
        # context budgets. The adapter is reset for each paper so papers do not
        # leak into one another either.
        model = load_model(a.model, device, for_training=True)
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj"]))
        initial_state = {name: parameter.detach().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
        for paper_id in dict.fromkeys(x["paper_id"] for x in examples):
            paper_examples = [x for x in examples if x["paper_id"] == paper_id]
            reset_adapter(model, initial_state)
            train_loss = train_on_document(
                model,
                tokenizer,
                paper_examples[0]["document"],
                device,
                a.steps,
                a.ttt_lr,
                a.grad_clip,
                a.ttt_max_chunks,
            )
            print(f"budget={budget} paper={paper_id} ttt_train_loss={train_loss:.3f}")
            model.config.use_cache = True
            model.eval()
            outputs = generate(model, tokenizer, [prompt("", x["question"]) for x in paper_examples], device, a.max_new_tokens)
            for x, output in zip(paper_examples, outputs):
                answer = answer_text(output)
                f1, em = score_prediction(answer, x["gold_answers"])
                results.append(Result("ttt_lora", budget, x["paper_id"], x["question_id"], f1, em, output, answer, x["document_tokens"], x["gold_answers"]))
        del model, initial_state
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps([asdict(x) for x in results], indent=2))
    for budget in a.budgets:
        for method in ("window_context", "compacted_context", "ttt_lora"):
            rows = [x for x in results if x.budget_tokens == budget and x.method == method]
            print(f"budget={budget:>5} method={method:>20} f1={np.mean([x.answer_f1 for x in rows]):.3f} em={np.mean([x.exact_match for x in rows]):.3f}")


if __name__ == "__main__":
    main()
