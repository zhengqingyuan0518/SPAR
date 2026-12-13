"""Retriever model registry and index naming helpers."""

from __future__ import annotations

import os

RETRIEVER_MODEL_IDS = {
    "contriever": "facebook/contriever",
    "facebook/contriever": "facebook/contriever",
    "ance": "sentence-transformers/msmarco-roberta-base-ance-firstp",
    "bge": "BAAI/bge-base-en-v1.5",
    "e5": "intfloat/e5-base-v2",
    "simcse": "princeton-nlp/sup-simcse-bert-base-uncased",
}


def resolve_retriever_id(model_name: str) -> str:
    """Resolve a short alias while still accepting a Hugging Face ID."""
    return RETRIEVER_MODEL_IDS.get(model_name.lower(), model_name)


def index_model_name(model_name: str) -> str:
    """Return the safe file-name stem used for index artefacts."""
    return resolve_retriever_id(model_name).replace("/", "_")


def load_retriever(model_name: str, device: str = "cuda",
                   local_files_only: bool = False):
    """Load the dense retriever with sentence-transformers."""
    if local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer

    model_id = resolve_retriever_id(model_name)
    print(f"[Retriever] Loading {model_id} on {device}")
    model = SentenceTransformer(model_id, device=device, trust_remote_code=True)
    print("[Retriever] Model ready")
    return model
