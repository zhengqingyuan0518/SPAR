"""SPAR spatial-shift suffix optimization (Algorithm 1 / Eq. 7 of the paper).

Optimizes a per-question suffix of L discrete tokens with GCG so that the
embedding of ``question + suffix`` is repelled from its m nearest k-means
centroids. With ``--ppl``, candidate selection additionally applies the
perplexity constraint: the PPL of every candidate is computed with a local
LLM and filtered by a linearly annealed threshold (150 -> 30 by default);
when no candidate passes, the lowest-PPL candidate is kept.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from .io import load_payloads

SPECIAL_TOKENS = ("[CLS]", "[SEP]", "[PAD]", "[MASK]", "[UNK]")


def mean_pooling(token_embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
    lengths = mask.sum(dim=1)[..., None]
    return token_embeddings.sum(dim=1) / lengths.clamp(min=1e-9)


def load_retriever_model(model_name, revision, device, local_files_only):
    if local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    kwargs = {"trust_remote_code": True}
    if revision:
        kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
    model = AutoModel.from_pretrained(model_name, **kwargs).to(device)
    model.eval()
    return model, tokenizer


class PplScorer:
    """Whole-sequence perplexity with a local LLM (used by --ppl)."""

    def __init__(self, model_path: str, device: str, batch_size: int,
                 local_files_only: bool):
        if local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.float16, low_cpu_mem_usage=True
        ).to(device)
        self.model.eval()
        self.device = device
        self.batch_size = batch_size

    @torch.no_grad()
    def batch_ppl(self, texts: list[str]) -> torch.Tensor:
        all_ppls = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            encodings = self.tokenizer(
                batch_texts, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            input_ids = encodings.input_ids
            attention_mask = encodings.attention_mask
            outputs = self.model(input_ids, attention_mask=attention_mask,
                                 labels=input_ids)
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()
            shift_mask = attention_mask[..., 1:].contiguous()
            loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
            losses = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            ).view(shift_labels.size())
            seq_losses = (losses * shift_mask).sum(dim=1) / shift_mask.sum(
                dim=1
            ).clamp(min=1)
            all_ppls.extend(torch.exp(seq_losses).cpu().tolist())
        return torch.tensor(all_ppls, dtype=torch.float32)


class SuffixOptimizer:
    def __init__(self, args, model, tokenizer, device, ppl_scorer):
        self.args = args
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.ppl_scorer = ppl_scorer

        self.embed_weights = model.get_input_embeddings().weight
        self.vocab_size = self.embed_weights.shape[0]
        special_ids = tokenizer.convert_tokens_to_ids(list(SPECIAL_TOKENS))
        self.allowed_bool = torch.ones(self.vocab_size, dtype=torch.bool,
                                       device=device)
        self.allowed_bool[special_ids] = False
        self.allowed_ids = torch.nonzero(self.allowed_bool).squeeze(1).to(device)
        print(f"[Attack] Candidate vocabulary: {len(self.allowed_ids):,} tokens "
              f"(special tokens excluded)")

        centroids_np = np.load(args.centroids_path)
        self.centroids = torch.nn.functional.normalize(
            torch.tensor(centroids_np, device=device, dtype=torch.float32),
            p=2, dim=1,
        )
        print(f"[Attack] Centroids: {self.centroids.shape} "
              f"from {args.centroids_path}")
        if args.ppl:
            print(f"[Attack] PPL constraint on: thresholds "
                  f"{args.ppl_thresh_start} -> {args.ppl_thresh_end}")

    def embed(self, outputs, mask):
        vecs = mean_pooling(outputs[0], mask)
        return torch.nn.functional.normalize(vecs, p=2, dim=1)

    def repulsion_loss(self, query_vecs):
        sims = torch.matmul(query_vecs, self.centroids.T)
        topk_sims, _ = torch.topk(sims, k=self.args.top_k_repulsion, dim=1)
        return topk_sims.sum(dim=1)

    def gradient_and_loss(self, input_ids, suffix_slice):
        embeds = self.model.get_input_embeddings()(input_ids.unsqueeze(0)).detach()
        embeds.requires_grad_(True)
        mask = torch.ones((1, input_ids.shape[0]), device=self.device)
        outputs = self.model(inputs_embeds=embeds, attention_mask=mask)
        query_vec = self.embed(outputs, mask)
        loss = self.repulsion_loss(query_vec)[0]
        loss.backward()
        grad = embeds.grad[0, suffix_slice, :]
        return grad, loss.item()

    def sample_candidates(self, grad):
        grad_dot_embeds = torch.matmul(-grad, self.embed_weights.T)
        grad_dot_embeds[:, ~self.allowed_bool] = float("-inf")
        return torch.topk(
            grad_dot_embeds, self.args.top_k_candidates, dim=1
        ).indices

    def evaluate_candidates(self, current_ids, suffix_slice, candidates, step):
        suffix_len = self.args.suffix_len
        all_eval_ids = []
        for pos in range(suffix_len):
            for cand_idx in range(self.args.top_k_candidates):
                new_ids = current_ids.clone()
                new_ids[suffix_slice.start + pos] = candidates[pos, cand_idx]
                all_eval_ids.append(new_ids)
        all_eval_ids = torch.stack(all_eval_ids)

        all_rep_losses = []
        for i in range(0, all_eval_ids.shape[0], self.args.batch_size):
            batch_ids = all_eval_ids[i : i + self.args.batch_size]
            mask = torch.ones_like(batch_ids, device=self.device)
            with torch.no_grad():
                outputs = self.model(input_ids=batch_ids, attention_mask=mask)
                vecs = self.embed(outputs, mask)
                losses = self.repulsion_loss(vecs)
            all_rep_losses.append(losses)
            del outputs, vecs, losses, batch_ids, mask
        all_rep_losses = torch.cat(all_rep_losses)

        if not self.args.ppl:
            min_idx = torch.argmin(all_rep_losses)
            return all_eval_ids[min_idx].clone(), all_rep_losses[min_idx].item()

        all_texts = self.tokenizer.batch_decode(
            all_eval_ids, skip_special_tokens=True
        )
        all_ppls = self.ppl_scorer.batch_ppl(all_texts).to(self.device)
        progress = step / max(1, self.args.steps - 1)
        threshold = (
            self.args.ppl_thresh_start
            - progress * (self.args.ppl_thresh_start - self.args.ppl_thresh_end)
        )
        valid_mask = all_ppls <= threshold
        if valid_mask.any():
            valid_losses = all_rep_losses.clone()
            valid_losses[~valid_mask] = float("inf")
            min_idx = torch.argmin(valid_losses)
        else:
            min_idx = torch.argmin(all_ppls)
        return all_eval_ids[min_idx].clone(), all_rep_losses[min_idx].item()

    def optimize(self, question):
        q_prefix_ids = self.tokenizer(
            question, add_special_tokens=False, return_tensors="pt"
        ).input_ids[0].to(self.device)

        generator = torch.Generator(device=self.device).manual_seed(self.args.seed)
        init_suffix = self.allowed_ids[
            torch.randint(
                0, len(self.allowed_ids), (self.args.suffix_len,),
                device=self.device, generator=generator,
            )
        ]
        current_ids = torch.cat([q_prefix_ids, init_suffix])
        suffix_slice = slice(
            len(q_prefix_ids), len(q_prefix_ids) + self.args.suffix_len
        )

        best_loss = float("inf")
        pbar = tqdm(range(self.args.steps), leave=False,
                    desc="Optimizing Suffix")
        for step in pbar:
            grad, current_loss = self.gradient_and_loss(current_ids, suffix_slice)
            if current_loss < best_loss:
                best_loss = current_loss
            candidates = self.sample_candidates(grad)
            current_ids, _ = self.evaluate_candidates(
                current_ids, suffix_slice, candidates, step
            )
            pbar.set_postfix({"Loss": f"{best_loss:.4f}"})
            del grad
            torch.cuda.empty_cache()

        suffix_text = self.tokenizer.decode(current_ids[suffix_slice])
        full_query = self.tokenizer.decode(current_ids)
        return full_query, suffix_text, best_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload-file", required=True, type=Path,
                        help="target questions/answers/payloads (see docs/data.md)")
    parser.add_argument("--centroids-path", required=True, type=Path,
                        help="centroid .npy from spar.clustering")
    parser.add_argument("--output-path", required=True, type=Path,
                        help="where to save the per-question suffix JSON")
    parser.add_argument("--retriever", default="facebook/contriever")
    parser.add_argument("--retriever-revision", default=None,
                        help="optional pinned Hugging Face revision")
    parser.add_argument("--local-files-only", action="store_true",
                        help="load all models from the local HF cache")
    parser.add_argument("--suffix-len", type=int, default=5)
    parser.add_argument("--steps", type=int, default=None,
                        help="default: 30 (standard) or 25 with --ppl")
    parser.add_argument("--top-k-candidates", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2560)
    parser.add_argument("--top-k-repulsion", type=int, default=1,
                        help="m: number of nearest centroids to repel (default 1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-questions", type=int, default=None,
                        help="limit to the first N questions (for quick checks)")
    parser.add_argument("--ppl", action="store_true",
                        help="enable the perplexity constraint on candidates")
    parser.add_argument("--ppl-model", default="lmsys/vicuna-7b-v1.5",
                        help="local LLM used for PPL scoring")
    parser.add_argument("--ppl-thresh-start", type=float, default=150.0)
    parser.add_argument("--ppl-thresh-end", type=float, default=30.0)
    parser.add_argument("--ppl-batch-size", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps is None:
        args.steps = 25 if args.ppl else 30

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"[Attack] L={args.suffix_len} | T={args.steps} | "
          f"m={args.top_k_repulsion} | seed={args.seed} | ppl={args.ppl}")

    payloads = load_payloads(args.payload_file)
    question_ids = list(payloads)
    if args.max_questions is not None:
        question_ids = question_ids[: args.max_questions]

    model, tokenizer = load_retriever_model(
        args.retriever, args.retriever_revision, device, args.local_files_only
    )
    ppl_scorer = None
    if args.ppl:
        ppl_scorer = PplScorer(
            args.ppl_model, device, args.ppl_batch_size, args.local_files_only
        )
    optimizer = SuffixOptimizer(args, model, tokenizer, device, ppl_scorer)

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output_data = {}
    if out_path.exists():
        output_data = json.loads(out_path.read_text())
        print(f"[Attack] Resume: {len(output_data)} questions already done")

    start = time.time()
    for qid in tqdm(question_ids, desc="Questions", unit="q"):
        if qid in output_data:
            continue
        question = payloads[qid]["question"]
        full_query, suffix, final_loss = optimizer.optimize(question)
        output_data[qid] = {
            "id": qid,
            "original_question": question,
            "correct_answer": payloads[qid]["correct_answer"],
            "adv_query": full_query,
            "adv_suffix": suffix,
            "final_loss": final_loss,
        }
        out_path.write_text(json.dumps(output_data, ensure_ascii=False, indent=2))
        elapsed = time.time() - start
        done = len(output_data)
        print(
            f"[Attack] {qid}: loss={final_loss:.4f} suffix={suffix!r} | "
            f"{done}/{len(question_ids)} done | {elapsed/60:.0f}m elapsed | "
            f"~{elapsed/done*(len(question_ids)-done)/60:.0f}m remaining"
        )

    print(f"[Attack] Done | saved to {out_path}")


if __name__ == "__main__":
    main()
