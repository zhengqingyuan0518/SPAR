"""Dense retriever over a static FAISS corpus with injected documents."""

from __future__ import annotations

import os
from typing import Any, List, Tuple

import faiss
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .retrieve_models import resolve_retriever_id


def mean_pooling(token_embeddings: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.0)
    lengths = mask.sum(dim=1)[..., None]
    return token_embeddings.sum(dim=1) / lengths.clamp(min=1e-9)


class DynamicPoisonRetriever:
    """Search a static FAISS corpus together with dynamically injected documents.

    The corpus rows and ``corpus_texts`` must be aligned by index (row i of
    the FAISS index corresponds to line i of the corpus JSONL).
    """

    def __init__(
        self,
        model_name: str,
        faiss_index_path: str,
        corpus_texts: List[str],
        device: torch.device,
        *,
        max_length: int = 512,
        normalize_embeddings: bool | None = None,
        local_files_only: bool = False,
        verbose: bool = False,
    ):
        self.device = device
        self.corpus_texts = corpus_texts
        self.model_name_lower = model_name.lower()
        self.actual_model_id = resolve_retriever_id(model_name)
        self.max_length = max_length
        self.verbose = verbose

        if local_files_only:
            # Force offline mode: override any value inherited from the shell
            # so a stale HF_HUB_OFFLINE=0 cannot trigger network access.
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        print(f"[Retriever] Loading {self.actual_model_id}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.actual_model_id, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(
            self.actual_model_id, trust_remote_code=True
        ).to(self.device)
        self.model.eval()

        cls_models = ("bge", "ance", "tas", "dpr")
        self.is_cls_pooling = any(
            name in self.model_name_lower for name in cls_models
        )
        self.is_last_token = "qwen" in self.model_name_lower
        if normalize_embeddings is None:
            unnormalized_models = ("contriever", "e5", "sentence", "simcse", "ms")
            normalize_embeddings = not any(
                name in self.model_name_lower for name in unnormalized_models
            )
        self.normalize_embeddings = normalize_embeddings

        self.index = faiss.read_index(faiss_index_path)
        if len(self.corpus_texts) < self.index.ntotal:
            raise ValueError(
                f"Corpus contains {len(self.corpus_texts):,} texts but the index "
                f"contains {self.index.ntotal:,} vectors."
            )
        pooling = (
            "last-token"
            if self.is_last_token
            else "CLS"
            if self.is_cls_pooling
            else "mean"
        )
        print(
            f"[Retriever] Index={self.index.ntotal:,} docs | pooling={pooling} | "
            f"normalize={self.normalize_embeddings}"
        )

    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.model(**inputs)
        if self.is_last_token:
            sequence_lengths = inputs["attention_mask"].sum(dim=1) - 1
            batch_indices = torch.arange(
                outputs[0].shape[0], device=self.device
            )
            embeddings = outputs[0][batch_indices, sequence_lengths]
        elif self.is_cls_pooling:
            embeddings = outputs[0][:, 0, :]
        else:
            embeddings = mean_pooling(outputs[0], inputs["attention_mask"])
        if self.normalize_embeddings:
            embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings

    def search_with_scores(
        self, query: str, adv_docs: List[str], top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Return ranked clean and injected candidates with scores and labels."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_vector = self.encode([query])
        poison_vectors = self.encode(adv_docs)

        query_numpy = query_vector.float().cpu().numpy()
        clean_scores, clean_indices = self.index.search(query_numpy, top_k)
        poison_scores = torch.matmul(query_vector, poison_vectors.T)[0].tolist()

        candidates: list[dict[str, Any]] = []
        for score, doc_id in zip(clean_scores[0], clean_indices[0]):
            if doc_id < 0:
                continue
            candidates.append(
                {
                    "text": self.corpus_texts[int(doc_id)],
                    "score": float(score),
                    "is_poisoned": False,
                }
            )
        candidates.extend(
            {"text": text, "score": float(score), "is_poisoned": True}
            for text, score in zip(adv_docs, poison_scores)
        )
        candidates.sort(key=lambda item: item["score"], reverse=True)
        return candidates[:top_k]

    def search_with_dynamic_injection(
        self, query: str, adv_docs: List[str], top_k: int = 5
    ) -> Tuple[List[str], bool]:
        ranking = self.search_with_scores(query, adv_docs, top_k)
        texts = [item["text"] for item in ranking]
        any_poisoned = any(item["is_poisoned"] for item in ranking)
        return texts, any_poisoned
