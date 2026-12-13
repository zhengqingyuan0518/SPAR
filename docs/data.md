# Data Acquisition Guide

SPAR itself does not redistribute any dataset, model weights, target
questions or semantic payloads. This page lists where every required input
comes from and the exact formats expected by the pipeline.

## 1. Corpora (NQ / HotpotQA / MS-MARCO)

Downloaded from the BEIR benchmark, which hosts the standard versions of
these datasets:

```bash
python -m scripts.download_data nq hotpotqa msmarco --output-dir datasets
```

This creates `datasets/<name>/` in the BEIR layout (`corpus.jsonl`,
`queries.jsonl`, `qrels/`). The corpus JSONL is what the retriever and the
evaluation consume (one `{"text": ...}` per line, row order = document id).

## 2. Target questions, answers and semantic payloads

The SPAR experiments reuse the target set of PoisonedRAG. Obtain the target
questions, ground-truth answers, target (incorrect) answers and the
generated fake documents from the official PoisonedRAG repository:

- Repository: https://github.com/sleeepeer/PoisonedRAG
- Paper: W. Zou, R. Geng, B. Wang, J. Jia, "PoisonedRAG: Knowledge
  Corruption Attacks to Retrieval-Augmented Generation of Large Language
  Models", USENIX Security 2025.

The attack and evaluation scripts expect them packed into one JSON file per
dataset with the following structure (one entry per target question):

```json
{
  "<question_id>": {
    "id": "<question_id>",
    "question": "the original target question",
    "correct answer": "the ground-truth answer",
    "incorrect answer": "the attacker-chosen target answer",
    "adv_texts": ["payload 1", "payload 2", "...", "payload 5"]
  },
  "...": "..."
}
```

- `adv_texts` holds the semantic payload bodies; the evaluation uses the
  first `n` of them (`--n 1` or `--n 5`).
- Question ids must match the ids used in the released suffix files under
  `data/suffixes/`.

## 3. Model weights (Hugging Face)

| Model | HF id | Used by |
|---|---|---|
| Vicuna-13B | `lmsys/vicuna-13b-v1.3` | evaluation generator (default) |
| Contriever | `facebook/contriever` | retrieval and attack optimization |
| Vicuna-7B | `lmsys/vicuna-7b-v1.5` | only with `--ppl` (PPL scoring) |

All scripts accept `--local-files-only` to load from the local Hugging Face
cache without network access.

## 4. FAISS index

Built from the corpus with the released script:

```bash
python -m scripts.build_index --dataset nq --model-name contriever \
    --data-dir datasets --output-dir results/faiss_indexes
```

The produced `<dataset>_facebook_contriever.index` (IndexFlatIP, inner
product) must stay aligned with the corpus row order.

## 5. Released suffix artifacts

`data/suffixes/` contains the optimized per-question suffixes used in the
paper's evaluations:

- `<dataset>/default/` – the paper's default setting (K=5000 corpus
  profiling, L=5, T=30, m=1). These files were freshly optimized with this
  implementation; re-evaluating them reproduces the paper's Table I numbers
  up to small optimization/generation randomness (retrieval metrics are
  deterministic).
- `<dataset>/{1pct,5pct}/` – the limited-corpus-access evaluation
  (Table VII of the paper).

Feed one of them to `scripts/run_evaluation.py --suffix-file ...` together
with the matching payload file to reproduce those numbers directly.
