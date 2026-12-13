"""Encode a corpus and build the inner-product FAISS index used by SPAR.

Reads the corpus in the BEIR layout (corpus.jsonl, queries.jsonl, qrels/)
from --data-dir/<dataset> and writes an IndexFlatIP plus the document-id
and metadata sidecar files to --output-dir.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import faiss
import numpy as np
from beir.datasets.data_loader import GenericDataLoader

from spar.retrieve_models import (
    index_model_name,
    load_retriever,
    resolve_retriever_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=("nq", "hotpotqa", "msmarco"), default="nq"
    )
    parser.add_argument("--model-name", "--model_name", default="contriever")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/faiss_indexes")
    )
    parser.add_argument(
        "--normalize-embeddings",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="L2-normalize vectors before adding them to the IP index.",
    )
    parser.add_argument(
        "--multi-process",
        action="store_true",
        help="Use all visible devices through SentenceTransformers' process pool.",
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        help="Optional prefix limit for quick checks; omit for full corpora.",
    )
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = load_retriever(
        args.model_name, device=args.device,
        local_files_only=args.local_files_only,
    )
    model.max_seq_length = args.max_seq_length

    data_path = args.data_dir / args.dataset
    corpus, _, _ = GenericDataLoader(data_folder=str(data_path)).load(split="test")
    corpus_ids = list(corpus)
    if args.max_documents is not None:
        corpus_ids = corpus_ids[: args.max_documents]

    is_e5 = "e5" in args.model_name.lower()
    corpus_texts = []
    for doc_id in corpus_ids:
        text = corpus[doc_id].get("text", "")
        corpus_texts.append(f"passage: {text}" if is_e5 else text)

    print(
        f"[Index] Encoding {len(corpus_texts):,} documents "
        f"(batch={args.batch_size}, normalize={args.normalize_embeddings})"
    )
    encode_kwargs = dict(
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=args.normalize_embeddings,
    )
    if args.multi_process:
        pool = model.start_multi_process_pool()
        try:
            embeddings = model.encode(corpus_texts, pool=pool, **encode_kwargs)
        finally:
            model.stop_multi_process_pool(pool)
    else:
        embeddings = model.encode(corpus_texts, **encode_kwargs)

    embeddings = np.asarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    model_stem = index_model_name(args.model_name)
    index_path = args.output_dir / f"{args.dataset}_{model_stem}.index"
    ids_path = args.output_dir / f"{args.dataset}_{model_stem}_doc_ids.json"
    metadata_path = args.output_dir / f"{args.dataset}_{model_stem}_metadata.json"
    faiss.write_index(index, str(index_path))
    with ids_path.open("w", encoding="utf-8") as handle:
        json.dump(corpus_ids, handle)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": args.dataset,
                "model_alias": args.model_name,
                "model_id": resolve_retriever_id(args.model_name),
                "documents": len(corpus_ids),
                "embedding_dimension": embeddings.shape[1],
                "max_seq_length": args.max_seq_length,
                "normalized": args.normalize_embeddings,
                "similarity": "inner_product",
                "e5_passage_prefix": is_e5,
            },
            handle,
            indent=2,
        )

    print(f"[Index] FAISS index: {index_path}")
    print(f"[Index] Document IDs: {ids_path}")
    print(f"[Index] Metadata: {metadata_path}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
