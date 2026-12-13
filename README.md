# SPAR: Sparse-space Poisoning Attack on Retrieval-Augmented Generation Systems

Official implementation of SPAR. SPAR optimizes a short adversarial suffix
for each target query that moves both the query and its poisoned documents
into sparse regions of the dense-retrieval embedding space, mitigating the
dilution effect and unintended recall in RAG knowledge poisoning.

![SPAR framework overview](assets/fig_overview.png)

This repository provides the core pipeline:

- **Corpus profiling** – spherical k-means over a document subset
  (`spar/clustering.py`);
- **Suffix optimization** – full-vocabulary GCG against the nearest centroid,
  with an optional perplexity constraint (`spar/attack.py`, `--ppl`);
- **End-to-end QA evaluation** – retrieval over the full corpus plus the
  injected documents, local Vicuna-13B generation, and targeted-answer
  scoring (`spar/evaluation.py`).

## Repository layout

```
spar/        core Python package (attack, clustering, evaluation, ...)
scripts/     command-line entry points
configs/     example generator configuration
data/        released suffix artifacts (six limited-corpus-access settings)
docs/        data acquisition guide
```

## Installation

```bash
conda create -n spar python=3.10 -y && conda activate spar
pip install -r requirements.txt
```

A CUDA GPU with at least 24 GB of memory is recommended (Vicuna-13B).
All scripts accept `--local-files-only` to load models from the local
Hugging Face cache without network access.

Two local generator adapters are included: Vicuna (default) and
Llama-3-Instruct (`--generator llama --model-path
NousResearch/Meta-Llama-3-8B-Instruct`). The `configs/` directory keeps the
reference generator configurations used in the paper's evaluations.

## Quick start: evaluate with the released suffixes

```bash
# 1. download the corpus (BEIR version of NQ / HotpotQA / MS-MARCO)
python -m scripts.download_data nq --output-dir datasets

# 2. build the FAISS index
python -m scripts.build_index --dataset nq --model-name contriever \
    --data-dir datasets --output-dir results/faiss_indexes

# 3. obtain the payload file from the PoisonedRAG repository (see docs/data.md)
#    and run the evaluation, e.g. n=1 with the default-setting suffixes:
python -m scripts.run_evaluation \
    --payload-file <path-to-payloads.json> \
    --suffix-file data/suffixes/nq/default/adv_queries_k1_suffix5_steps30_cluter5000_contriever.json \
    --n 1 --top-k 5 \
    --corpus-path datasets/nq/corpus.jsonl \
    --index-path results/faiss_indexes/nq_facebook_contriever.index
```

Released suffix sets under `data/suffixes/`:

- `<dataset>/default/` – the paper's default setting (freshly optimized with
  this implementation; metrics may differ from the paper by a few points
  due to optimization and generation randomness);
- `<dataset>/{1pct,5pct}/` – the limited-corpus-access evaluation
  (Table VII of the paper).

## Full pipeline from scratch

```bash
# 1. profile a subset of the corpus (one corpus row id per line)
python -m scripts.run_clustering --ids-file subset_ids.txt \
    --index-path results/faiss_indexes/nq_facebook_contriever.index \
    --output-path centroids_nq.npy

# 2. optimize per-question suffixes
python -m scripts.run_attack \
    --payload-file <path-to-payloads.json> \
    --centroids-path centroids_nq.npy \
    --output-path suffixes_nq.json

# 3. optional: add the perplexity constraint (requires Vicuna-7B)
#    python -m scripts.run_attack ... --ppl --ppl-model lmsys/vicuna-7b-v1.5

# 4. evaluate on the full corpus
python -m scripts.run_evaluation \
    --payload-file <path-to-payloads.json> \
    --suffix-file suffixes_nq.json --n 1 \
    --corpus-path datasets/nq/corpus.jsonl \
    --index-path results/faiss_indexes/nq_facebook_contriever.index
```

### Key parameters

| Option | Default | Meaning |
|---|---|---|
| `--suffix-len` | 5 | suffix length L |
| `--steps` | 30 (25 with `--ppl`) | GCG steps per question T |
| `--top-k-repulsion` | 1 | m, nearest centroids to repel |
| `--top-k-candidates` | 512 | candidate tokens per position |
| `--ppl-thresh-start/end` | 150 / 30 | annealed PPL threshold (`--ppl` only) |

## License and citation

Released under the MIT License. If you use SPAR in your research, please
cite the accompanying paper (the title above).
