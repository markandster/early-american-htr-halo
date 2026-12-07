"""One-shot "best base" prompting: a single worked train-split example placed before each eval page.

A fine-tuned checkpoint should be compared against the strongest prompted base model, not only a
zero-shot one. This module picks one train page and its reference transcription as an in-context
example, refusing any page that shares a record, document, writer, or image with the panel being
scored, so the example can never leak an answer.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

ONESHOT_MIN_WORDS = 40
ONESHOT_MAX_WORDS = 250


def _word_count(text: str) -> int:
    return len(str(text or "").split())


def _key(row: Mapping[str, Any], field: str) -> str:
    return str(row.get(field) or "").strip()


def _overlap_reason(row: Mapping[str, Any], eval_rows: Sequence[Mapping[str, Any]]) -> str | None:
    """Return why ``row`` may not serve as the exemplar for ``eval_rows``, or None if it is disjoint."""
    for field in ("record_id", "document_id", "writer_key"):
        value = _key(row, field)
        if value and any(_key(ev, field) == value for ev in eval_rows):
            return f"shares {field}={value!r} with the eval panel"
    img = _key(row, "image_path")
    if img and any(_key(ev, "image_path") == img for ev in eval_rows):
        return f"shares image_path={img!r} with the eval panel"
    return None


def select_oneshot_exemplar(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    record_id: str | None = None,
    min_words: int = ONESHOT_MIN_WORDS,
    max_words: int = ONESHOT_MAX_WORDS,
) -> dict[str, Any]:
    """Pick one train-split exemplar disjoint from ``eval_rows``.

    With ``record_id`` the named row is used (and refused if it is not a usable train page).
    Otherwise the eligible page whose word count is closest to the eligible median is chosen,
    ties broken by ``record_id``, so the choice is deterministic for a given manifest.
    Raises ``ValueError`` when no usable exemplar exists.
    """
    if not train_rows:
        raise ValueError("One-shot exemplar manifest is empty")

    def refusal(row: Mapping[str, Any], *, check_length: bool) -> str | None:
        # Only rows labelled train have passed the train/eval split audit (image hashes, n-grams).
        split = _key(row, "split").lower()
        if split != "train":
            return f"split={split or None!r} is not 'train'"
        if not _key(row, "text"):
            return "has no reference text"
        if not _key(row, "image_path"):
            return "has no image_path"
        if check_length and not (min_words <= _word_count(str(row.get("text"))) <= max_words):
            return f"word count outside {min_words}-{max_words}"
        return _overlap_reason(row, eval_rows)

    if record_id is not None:
        wanted = str(record_id).strip()
        matches = [r for r in train_rows if _key(r, "record_id") == wanted]
        if not matches:
            raise ValueError(f"One-shot record_id {wanted!r} not found in the exemplar manifest")
        why = refusal(matches[0], check_length=False)
        if why:
            raise ValueError(f"One-shot record_id {wanted!r} refused: {why}")
        return dict(matches[0])

    eligible = [r for r in train_rows if refusal(r, check_length=True) is None]
    if not eligible:
        raise ValueError(
            f"No eligible one-shot exemplar: need a train page with {min_words}-{max_words} words "
            "that shares no record, document, writer or image with the eval panel"
        )
    median = statistics.median(_word_count(str(r["text"])) for r in eligible)
    best = min(eligible, key=lambda r: (abs(_word_count(str(r["text"])) - median), _key(r, "record_id")))
    return dict(best)


def build_transcription_messages(prompt: str, exemplar_text: str | None = None) -> list[dict[str, Any]]:
    """Chat messages for one page; with ``exemplar_text`` a worked image/answer turn comes first.

    The exemplar image is the first image placeholder and the page under evaluation the second,
    so the processor must receive images in that order.
    """
    page_turn = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
    if exemplar_text is None:
        return [page_turn]
    return [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
        {"role": "assistant", "content": [{"type": "text", "text": str(exemplar_text)}]},
        page_turn,
    ]


def exemplar_provenance(row: Mapping[str, Any]) -> dict[str, Any]:
    """Identify the exemplar shown, for the eval JSON.

    Returns its ids, word count, and SHA-256 of its reference text and image bytes.
    Raises ``FileNotFoundError`` when the exemplar image is missing, so an eval can never
    report a one-shot run whose example image was not actually available.
    """
    text = str(row.get("text") or "")
    img = Path(_key(row, "image_path"))
    if not img.is_file():
        raise FileNotFoundError(f"One-shot exemplar image not found: {img}")
    image_sha = hashlib.sha256(img.read_bytes()).hexdigest()
    return {
        "record_id": _key(row, "record_id"),
        "document_id": _key(row, "document_id") or None,
        "writer_key": _key(row, "writer_key") or None,
        "word_count": _word_count(text),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "image_sha256": image_sha,
    }


__all__ = [
    "ONESHOT_MAX_WORDS",
    "ONESHOT_MIN_WORDS",
    "build_transcription_messages",
    "exemplar_provenance",
    "select_oneshot_exemplar",
]
