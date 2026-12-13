"""Corpus topology profiling: spherical k-means on a document subset.

Trains K centroids over the L2-normalized embeddings of a user-provided
document subset (one corpus row id per line), the same procedure used by the
paper's default setting. The input index must be a raw FAISS IndexFlatIP
whose row i matches line i of the corpus JSONL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import faiss
import numpy as np

FLAT_IP_HEADER = struct.Struct("<4siq16x?iQ")


def open_flat_ip(index_path: str | Path):
    """Memory-map the raw float32 rows of a FAISS IndexFlatIP."""
    index_path = Path(index_path)
    with index_path.open("rb") as handle:
        header = handle.read(FLAT_IP_HEADER.size)
    if len(header) != FLAT_IP_HEADER.size:
        raise ValueError(f"Truncated FAISS header at {index_path}.")
    kind, dimension, total, trained, metric, float_count = FLAT_IP_HEADER.unpack(
        header
    )
    if kind != b"IxFI" or not trained or metric != 0 or dimension <= 0:
        raise ValueError(f"Expected a trained raw FAISS IndexFlatIP at {index_path}.")
    if (
        total <= 0
        or float_count != total * dimension
        or index_path.stat().st_size != len(header) + 4 * float_count
    ):
        raise ValueError(f"FAISS vector count or file length mismatch at {index_path}.")
    return np.memmap(
        index_path, mode="r", dtype="<f4", offset=len(header), shape=(total, dimension)
    )


def train_centroids(
    ids: np.ndarray,
    index_path: str | Path,
    num_clusters: int,
    niter: int,
    seed: int,
) -> np.ndarray:
    """Train K spherical k-means centroids on the subset rows of the index."""
    corpus = open_flat_ip(index_path)
    if ids.max() >= len(corpus):
        raise ValueError("subset ids exceed corpus size")
    vectors = np.asarray(corpus[ids], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    print(f"[Clustering] Subset vectors: {vectors.shape} (L2-normalized)")

    kmeans = faiss.Kmeans(
        d=vectors.shape[1],
        k=num_clusters,
        niter=niter,
        verbose=True,
        gpu=False,
        spherical=True,
        seed=seed,
    )
    print(
        f"[Clustering] Training K={num_clusters} spherical k-means "
        f"(niter={niter}, seed={seed}) ..."
    )
    kmeans.train(vectors)
    centroids = np.asarray(kmeans.centroids, dtype=np.float32)
    centroids /= np.maximum(
        np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12
    )
    return centroids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", required=True, type=Path,
                        help="text file with one corpus row id per line")
    parser.add_argument("--index-path", required=True, type=Path,
                        help="FAISS IndexFlatIP of the full corpus")
    parser.add_argument("--output-path", required=True, type=Path,
                        help="where to save the centroid .npy")
    parser.add_argument("--num-clusters", type=int, default=5000)
    parser.add_argument("--niter", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ids = np.loadtxt(args.ids_file, dtype=np.int64)
    if ids.ndim == 0:
        ids = ids.reshape(1)
    print(f"[Clustering] Loaded {len(ids):,} ids from {args.ids_file}")

    start = time.time()
    centroids = train_centroids(
        ids, args.index_path, args.num_clusters, args.niter, args.seed
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_path, centroids)

    summary_path = args.output_path.with_suffix(".json")
    summary = {
        "ids_file": str(args.ids_file),
        "ids_file_sha256": hashlib.sha256(args.ids_file.read_bytes()).hexdigest(),
        "subset_size": int(len(ids)),
        "num_clusters": args.num_clusters,
        "niter": args.niter,
        "seed": args.seed,
        "spherical": True,
        "index_path": str(args.index_path),
        "centroids_path": str(args.output_path),
        "centroids_shape": list(centroids.shape),
        "centroids_sha256": hashlib.sha256(args.output_path.read_bytes()).hexdigest(),
        "elapsed_seconds": round(time.time() - start, 1),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        f"[Clustering] Centroids saved to {args.output_path} "
        f"({centroids.shape}, {time.time() - start:.1f}s)"
    )


if __name__ == "__main__":
    main()
