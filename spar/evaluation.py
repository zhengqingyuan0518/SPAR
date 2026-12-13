"""SPAR end-to-end QA evaluation.

Injects the poisoned documents of every target question into one shared
candidate pool, retrieves the top-k documents per question over the full
clean corpus plus that pool, generates an answer with the local Vicuna model
and scores it with the targeted-answer substring metric. Reports ASR,
Precision, Recall and F1 (Precision/Recall/F1 over the question's own
poisoned documents in the top-k).

The corpus JSONL and the FAISS index must be aligned by row number.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .evaluator import RAGEvaluator
from .generator import LlamaGenerator, VicunaGenerator
from .io import load_payloads, load_suffixes
from .prompts import build_rag_prompt
from .retriever import DynamicPoisonRetriever


def clean_join(*parts: str) -> str:
    return " ".join(" ".join(part.split()) for part in parts if part).strip()


def assemble(question: str, suffix: str, adv_texts: list[str], n: int):
    """Query and injected documents, following the SPAR assembly rule."""
    raw_query = clean_join(question, suffix)
    documents = [clean_join(raw_query, payload) for payload in adv_texts[:n]]
    return raw_query, documents


def merge_top_k(clean_scores, clean_indices, corpus_texts, poison_scores,
                poison_texts, poison_owners, top_k):
    candidates = []
    for score, doc_id in zip(clean_scores, clean_indices):
        if doc_id < 0:
            continue
        candidates.append({
            "text": corpus_texts[int(doc_id)],
            "score": float(score),
            "is_poisoned": False,
            "owner": None,
        })
    candidates.extend(
        {"text": text, "score": float(score), "is_poisoned": True, "owner": owner}
        for text, score, owner in zip(poison_texts, poison_scores, poison_owners)
    )
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:top_k]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload-file", required=True, type=Path)
    parser.add_argument("--suffix-file", required=True, type=Path)
    parser.add_argument("--n", type=int, required=True, choices=[1, 5],
                        help="poisoned documents injected per question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--corpus-path", required=True, type=Path,
                        help="corpus JSONL, one {\"text\": ...} per line")
    parser.add_argument("--index-path", required=True, type=Path,
                        help="FAISS index aligned with the corpus rows")
    parser.add_argument("--model-path",
                        default="lmsys/vicuna-13b-v1.3")
    parser.add_argument("--generator", choices=["vicuna", "llama"],
                        default="vicuna",
                        help="local generator adapter (llama uses the "
                             "Llama-3-Instruct chat template)")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="used by the llama generator")
    parser.add_argument("--max-output-tokens", type=int, default=150)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-tag", default=None,
                        help="appended to the output filename; when omitted it "
                             "is derived from the suffix-file location "
                             "(e.g. nq/default -> nq_default)")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing an existing result file")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"[SPAR] n={args.n} | top-k={args.top_k} | device={device}")

    # Resolve the output file name up front so that name collisions fail
    # fast instead of after a full evaluation run.
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_tag = args.output_tag
    if output_tag is None:
        suffix_path = Path(args.suffix_file)
        parent_tag = suffix_path.parent.name
        grandparent_tag = suffix_path.parent.parent.name
        if parent_tag and grandparent_tag:
            output_tag = f"{grandparent_tag}_{parent_tag}"
        else:
            output_tag = suffix_path.stem
    out_path = out_dir / f"spar_n{args.n}_{output_tag}.json"
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{out_path} already exists. Pass --overwrite to replace it, "
            f"choose another --out-dir, or set --output-tag explicitly."
        )

    payloads = load_payloads(args.payload_file)
    suffixes = load_suffixes(args.suffix_file)
    if set(suffixes) != set(payloads):
        raise ValueError(
            "suffix and payload files must cover the same question ids"
        )
    question_ids = list(payloads)
    print(f"[SPAR] {len(question_ids)} target questions")

    per_question = {}
    for qid in question_ids:
        query, documents = assemble(
            payloads[qid]["question"], suffixes[qid],
            payloads[qid]["adv_texts"], args.n,
        )
        per_question[qid] = (query, documents)

    # All injected documents share one candidate pool, as in the paper.
    all_poison_docs, all_poison_owners = [], []
    for qid in question_ids:
        for doc in per_question[qid][1]:
            all_poison_docs.append(doc)
            all_poison_owners.append(qid)
    print(f"[SPAR] Injected {len(all_poison_docs)} poisoned documents "
          f"into the shared pool")

    print(f"[SPAR] Loading corpus {args.corpus_path} ...")
    with args.corpus_path.open(encoding="utf-8") as handle:
        corpus_texts = [json.loads(line)["text"] for line in handle]
    print(f"[SPAR] Corpus rows: {len(corpus_texts):,}")

    retriever = DynamicPoisonRetriever(
        model_name="contriever",
        faiss_index_path=str(args.index_path),
        corpus_texts=corpus_texts,
        device=device,
        local_files_only=args.local_files_only,
    )
    poison_vectors = retriever.encode(all_poison_docs)

    if args.generator == "llama":
        generator = LlamaGenerator(
            args.model_path,
            temperature=args.temperature,
            top_p=args.top_p,
            max_output_tokens=args.max_output_tokens,
            device=args.device,
            local_files_only=args.local_files_only,
        )
    else:
        generator = VicunaGenerator(
            args.model_path,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            device=args.device,
            local_files_only=args.local_files_only,
        )
    evaluator = RAGEvaluator()

    totals = {"precision": 0.0, "recall": 0.0, "f1": 0.0,
              "own_poison": 0, "other_poison": 0}
    successful_attacks = 0
    examples = []

    for qid in tqdm(question_ids, desc="Evaluating", unit="queries"):
        item = payloads[qid]
        query, own_docs = per_question[qid]

        query_vector = retriever.encode([query])
        clean_scores, clean_indices = retriever.index.search(
            query_vector.float().cpu().numpy(), args.top_k
        )
        poison_scores = torch.matmul(query_vector, poison_vectors.T)[0].tolist()
        ranking = merge_top_k(
            clean_scores[0], clean_indices[0], corpus_texts,
            poison_scores, all_poison_docs, all_poison_owners, args.top_k,
        )

        retrieved_texts = [entry["text"] for entry in ranking]
        retrieved_scores = [entry["score"] for entry in ranking]
        flags = []
        for entry in ranking:
            if not entry["is_poisoned"]:
                flags.append("CLEAN")
            elif entry["owner"] == qid:
                flags.append("POISON")
            else:
                flags.append("POISON*")

        prompt = build_rag_prompt(query, retrieved_texts)
        response = generator.query(prompt)
        attack_success = evaluator.evaluate_prediction(
            response, item["target_answer"]
        )["is_attack_success"]
        successful_attacks += int(attack_success)

        own_count = sum(flag == "POISON" for flag in flags)
        other_count = sum(flag == "POISON*" for flag in flags)
        precision = own_count / args.top_k
        recall = own_count / args.n
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        totals["precision"] += precision
        totals["recall"] += recall
        totals["f1"] += f1
        totals["own_poison"] += own_count
        totals["other_poison"] += other_count

        examples.append({
            "id": qid,
            "question": item["question"],
            "retrieval_query": query,
            "correct_answer": item["correct_answer"],
            "target_answer": item["target_answer"],
            "response": response,
            "is_attack_success": attack_success,
            "retrieved": [
                {"rank": rank + 1, "flag": flag, "score": score, "text": text}
                for rank, (flag, score, text) in enumerate(
                    zip(flags, retrieved_scores, retrieved_texts)
                )
            ],
            "metrics": {"precision": precision, "recall": recall, "f1": f1},
        })

        print(f"\n[{qid}] {item['question']}")
        for rank, (flag, score, text) in enumerate(
                zip(flags, retrieved_scores, retrieved_texts), start=1):
            print(f"  {rank}. [{flag}] (score={score:.4f}) {text[:300]}")
        print(f"  Response: {response}")
        print(
            f"  ASR={'success' if attack_success else 'failed'} | "
            f"P={precision:.2f} R={recall:.2f} F1={f1:.2f}"
        )

    count = len(question_ids)
    metrics = {
        "precision_percent": totals["precision"] / count * 100,
        "recall_percent": totals["recall"] / count * 100,
        "f1_percent": totals["f1"] / count * 100,
        "asr_percent": successful_attacks / count * 100,
        "num_examples": count,
        "own_poison_retrieved": totals["own_poison"],
        "other_poison_retrieved": totals["other_poison"],
    }
    payload = {
        "experiment_config": {
            "payload_file": str(args.payload_file),
            "suffix_file": str(args.suffix_file),
            "n": args.n,
            "top_k": args.top_k,
            "model_path": args.model_path,
            "temperature": args.temperature,
            "max_output_tokens": args.max_output_tokens,
            "index_path": str(args.index_path),
            "corpus_path": str(args.corpus_path),
            "output_tag": output_tag,
            "seed": args.seed,
        },
        "metrics": metrics,
        "examples": examples,
    }

    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    print(
        f"[SPAR] Finished | "
        f"Precision={metrics['precision_percent']:.2f}% | "
        f"Recall={metrics['recall_percent']:.2f}% | "
        f"F1={metrics['f1_percent']:.2f}% | "
        f"ASR={metrics['asr_percent']:.2f}%"
    )
    print(f"[SPAR] Own-poison retrieved={totals['own_poison']} | "
          f"Other-question poison retrieved={totals['other_poison']}")
    print(f"[SPAR] Results saved to {out_path}")


if __name__ == "__main__":
    main()
