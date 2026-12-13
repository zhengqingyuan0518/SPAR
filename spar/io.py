"""Input/output helpers: payload and suffix loading plus path utilities."""

from __future__ import annotations

import json
from pathlib import Path


def load_payloads(path: str | Path) -> dict[str, dict]:
    """Load the target questions, answers and semantic payloads.

    Expected JSON format, one entry per target question::

        {
          "<question_id>": {
            "id": "<question_id>",
            "question": "...",
            "correct answer": "...",
            "incorrect answer": "...",
            "adv_texts": ["payload 1", "payload 2", ...]
          },
          ...
        }

    This format follows the target set distributed with the PoisonedRAG
    repository; see ``docs/data.md`` for how to obtain it.
    """
    data = json.loads(Path(path).read_bytes())
    payloads: dict[str, dict] = {}
    for qid, item in data.items():
        if not isinstance(item, dict):
            raise ValueError(f"{path}: entry {qid!r} is not a JSON object")
        adv_texts = list(item.get("adv_texts") or [])
        if not adv_texts:
            raise ValueError(f"{path}: entry {qid!r} has no payload bodies")
        payloads[str(qid)] = {
            "question": str(item.get("question", "")).strip(),
            "correct_answer": str(item.get("correct answer", "")),
            "target_answer": str(item.get("incorrect answer", "")),
            "adv_texts": adv_texts,
        }
    if not payloads:
        raise ValueError(f"{path}: empty payload file")
    return payloads


def load_suffixes(path: str | Path) -> dict[str, str]:
    """Load per-question suffixes produced by the attack optimization.

    Expected format: one entry per question with an ``adv_suffix`` field
    (the same JSON written by ``spar.attack``)."""
    data = json.loads(Path(path).read_bytes())
    suffixes: dict[str, str] = {}
    for qid, item in data.items():
        suffix = item.get("adv_suffix") if isinstance(item, dict) else None
        if suffix is None:
            raise ValueError(f"{path}: entry {qid!r} has no adv_suffix")
        suffixes[str(qid)] = str(suffix)
    if not suffixes:
        raise ValueError(f"{path}: empty suffix file")
    return suffixes
