"""Causal inference-time suffix-loop guard, cross-doc swap pairing, and edit breakdown."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rapidfuzz.distance import Levenshtein

from .metrics import normalize_strict

try:
    from transformers import StoppingCriteria as _HFStoppingCriteria
    from transformers import StoppingCriteriaList as _HFStoppingCriteriaList
except ImportError:  # pragma: no cover
    _HFStoppingCriteria = object
    _HFStoppingCriteriaList = list


def _required_repeats_for_period(period: int) -> int:
    """Return conservative causal repeat count K for suffix period length L."""
    if period <= 6:
        return 5
    if period <= 24:
        return 4
    return 3


def detect_suffix_token_loop(
    gen_tokens: Sequence[int],
    *,
    max_period: int = 256,
) -> tuple[int, int, int] | None:
    """Detect whether ``gen_tokens`` ends with K >= threshold contiguous identical blocks of length L.

    Purely causal (inspects only generated token IDs). Returns ``(keep_end, period_len, repeats)``
    where ``keep_end`` retains the first copy of the repeating block and strips ``repeats - 1``
    trailing copies, or ``None`` if no repeating suffix period matches.
    """
    n = len(gen_tokens)
    if n < 5 or max_period < 1:
        return None
    upper = min(int(max_period), n // 3)
    for period in range(1, upper + 1):
        req = _required_repeats_for_period(period)
        span = period * req
        if n < span:
            continue
        tail_start = n - span
        block = gen_tokens[tail_start : tail_start + period]
        if all(
            gen_tokens[tail_start + r * period : tail_start + (r + 1) * period] == block
            for r in range(1, req)
        ):
            keep_end = n - (req - 1) * period
            return keep_end, period, req
    return None


def resolve_stop_ids(model: Any, proc: Any) -> set[int]:
    """Collect valid EOS / EOT stop token IDs across model config and tokenizer."""
    stop_ids: set[int] = set()
    tok = getattr(proc, "tokenizer", proc)

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple, set)):
            for item in val:
                if item is not None and int(item) >= 0:
                    stop_ids.add(int(item))
        elif isinstance(val, int) and val >= 0:
            stop_ids.add(int(val))

    gen_cfg = getattr(model, "generation_config", None)
    _add(getattr(gen_cfg, "eos_token_id", None))
    _add(getattr(tok, "eos_token_id", None))
    _add(getattr(tok, "eot_token_id", None))
    unk_id = getattr(tok, "unk_token_id", None)
    if hasattr(tok, "convert_tokens_to_ids"):
        for tok_str in ("<turn|>", "<eos>", "<end_of_turn>"):
            tid = tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != int(unk_id)):
                stop_ids.add(int(tid))
    return stop_ids


def compute_edit_ops_breakdown(preds: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Decompose corpus strict char edits into substitutions, insertions, and deletions."""
    subs = ins = dels = ref_total = 0
    for row in preds:
        pred_norm = normalize_strict(str(row.get("prediction") or ""))
        ref_norm = normalize_strict(str(row.get("reference") or ""))
        ref_total += len(ref_norm)
        for op in Levenshtein.editops(ref_norm, pred_norm):
            if op.tag == "replace":
                subs += 1
            elif op.tag == "insert":
                ins += 1
            elif op.tag == "delete":
                dels += 1
    denom = max(1, ref_total)
    return {
        "char_substitutions": subs,
        "char_insertions": ins,
        "char_deletions": dels,
        "insertion_rate_pct": round(100.0 * ins / denom, 2),
        "deletion_rate_pct": round(100.0 * dels / denom, 2),
    }


def build_cross_doc_swap_indices(rows: Sequence[dict[str, Any]]) -> list[int]:
    """Pair each page deterministically with a balanced different-document page matched on ref length."""
    n = len(rows)
    if n <= 1:
        return list(range(n))
    docs = [str(r.get("document_id") or "") for r in rows]
    lengths = [len(str(r.get("text") or "")) for r in rows]
    used_counts = [0] * n
    mapping: list[int] = [0] * n

    doc_freq: dict[str, int] = {}
    for d in docs:
        doc_freq[d] = doc_freq.get(d, 0) + 1
    order = sorted(range(n), key=lambda i: (-doc_freq[docs[i]], lengths[i], str(rows[i].get("record_id") or "")))

    for i in order:
        cross = [j for j in range(n) if docs[j] != docs[i]]
        candidates = cross if cross else [j for j in range(n) if j != i]
        best_j = min(
            candidates,
            key=lambda j: (used_counts[j], abs(lengths[j] - lengths[i]), str(rows[j].get("record_id") or "")),
        )
        mapping[i] = best_j
        used_counts[best_j] += 1
    return mapping


class CausalSuffixLoopStoppingCriteria(_HFStoppingCriteria):
    """Causal Hugging Face StoppingCriteria halts generation on repeated token-suffix cycles."""

    def __init__(self, prompt_len: int, *, max_period: int = 256) -> None:
        self.prompt_len = int(prompt_len)
        self.max_period = int(max_period)
        self.triggered = False
        self.keep_end: int | None = None
        self.period_len: int | None = None
        self.repeats: int | None = None

    def __call__(self, input_ids: Any, scores: Any = None, **kwargs: Any) -> Any:
        row_ids = input_ids[0]
        seq_list = row_ids.tolist() if hasattr(row_ids, "tolist") else list(row_ids)
        gen_tokens = [int(t) for t in seq_list[self.prompt_len :]]
        match = detect_suffix_token_loop(gen_tokens, max_period=self.max_period)
        should_stop = match is not None
        if match is not None:
            self.triggered = True
            self.keep_end, self.period_len, self.repeats = match
        if hasattr(input_ids, "device"):
            import torch

            return torch.tensor([should_stop] * int(input_ids.shape[0]), dtype=torch.bool, device=input_ids.device)
        return should_stop


def _decode_row_slice(proc: Any, token_ids: Sequence[int] | Any) -> tuple[str, str]:
    """Decode generated token slice (or raw slice tensor) to clean and raw strings."""
    if isinstance(token_ids, Sequence) or hasattr(token_ids, "tolist"):
        ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
        if hasattr(proc, "decode"):
            raw = proc.decode(ids, skip_special_tokens=False)
            clean = proc.decode(ids, skip_special_tokens=True)
            return clean, raw
        tok = getattr(proc, "tokenizer", None)
        if tok is not None and hasattr(tok, "decode"):
            raw = tok.decode(ids, skip_special_tokens=False)
            clean = tok.decode(ids, skip_special_tokens=True)
            return clean, raw
        raw = proc.batch_decode([ids], skip_special_tokens=False)[0]
        clean = proc.batch_decode([ids], skip_special_tokens=True)[0]
        return clean, raw
    raw = proc.batch_decode(token_ids, skip_special_tokens=False)[0]
    clean = proc.batch_decode(token_ids, skip_special_tokens=True)[0]
    return clean, raw


def _extract_gen_tokens(row_out: Any) -> list[int] | None:
    if hasattr(row_out, "tolist"):
        return [int(t) for t in row_out.tolist()]
    if isinstance(row_out, Sequence):
        return [int(t) for t in row_out]
    return None


def _run_generate_pass(
    model: Any,
    inputs: dict[str, Any],
    *,
    cap: int,
    repetition_penalty: float,
    loop_guard: bool,
    max_period: int,
    stop_ids: set[int],
) -> tuple[list[int] | Any, str, bool, CausalSuffixLoopStoppingCriteria | None]:
    """Run one deterministic greedy decode pass with optional causal suffix loop guard."""
    import torch

    prompt_len = int(inputs["input_ids"].shape[1])
    stopper: CausalSuffixLoopStoppingCriteria | None = None
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": cap,
        "do_sample": False,
        "repetition_penalty": float(repetition_penalty),
    }
    if stop_ids:
        gen_kwargs["eos_token_id"] = sorted(stop_ids)
    if loop_guard:
        stopper = CausalSuffixLoopStoppingCriteria(prompt_len, max_period=max_period)
        gen_kwargs["stopping_criteria"] = _HFStoppingCriteriaList([stopper])

    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)

    gen_slice = out[:, prompt_len:]
    gen_tokens = _extract_gen_tokens(out[0, prompt_len:]) if not loop_guard and not hasattr(gen_slice, "tolist") else None
    if gen_tokens is None and hasattr(out, "__getitem__"):
        try:
            gen_tokens = _extract_gen_tokens(out[0, prompt_len:])
        except (TypeError, IndexError):
            gen_tokens = None

    if gen_tokens is None:
        if loop_guard:
            raise TypeError("Loop-guard decode requires iterable or .tolist()-capable generated token tensors")
        gen_len = int(gen_slice.shape[1])
        fr = "length" if gen_len >= cap else "stop"
        return gen_slice, fr, (fr == "stop" and not stop_ids), stopper

    ended_eos = bool(gen_tokens and (not stop_ids or gen_tokens[-1] in stop_ids))
    if stopper is not None and stopper.triggered:
        fr = "loop_guard_stopped"
    elif len(gen_tokens) >= cap:
        fr = "length"
    else:
        fr = "stop"
    return gen_tokens, fr, ended_eos, stopper


def decode_page_with_loop_guard(
    model: Any,
    proc: Any,
    inputs: dict[str, Any],
    *,
    cap: int,
    repetition_penalty: float,
    loop_guard: bool,
    retry_penalty: float,
    loop_guard_retry: bool = False,
    max_period: int = 256,
    stop_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Decode one page cleanly; stop on causal loop (and optionally run 1 deterministic retry)."""
    resolved_stops = stop_ids if stop_ids is not None else resolve_stop_ids(model, proc)
    gen_tokens, fr, ended_eos, stopper = _run_generate_pass(
        model,
        inputs,
        cap=cap,
        repetition_penalty=repetition_penalty,
        loop_guard=loop_guard,
        max_period=max_period,
        stop_ids=resolved_stops,
    )
    if not loop_guard:
        clean, raw = _decode_row_slice(proc, gen_tokens)
        return {
            "text": clean,
            "raw_text": raw,
            "finish_reason": fr,
            "terminated_with_eos": ended_eos,
            "loop_guard_triggered": False,
            "loop_guard_outcome": "off",
        }

    triggered = bool(stopper is not None and stopper.triggered) or fr == "length"
    if not triggered:
        clean, raw = _decode_row_slice(proc, gen_tokens)
        return {
            "text": clean,
            "raw_text": raw,
            "finish_reason": "stop",
            "terminated_with_eos": ended_eos,
            "loop_guard_triggered": False,
            "loop_guard_outcome": "clean_primary",
        }

    retry_tokens: list[int] = []
    retry_stopper: CausalSuffixLoopStoppingCriteria | None = None
    if loop_guard_retry:
        retry_tokens, retry_fr, retry_eos, retry_stopper = _run_generate_pass(
            model,
            inputs,
            cap=cap,
            repetition_penalty=retry_penalty,
            loop_guard=True,
            max_period=max_period,
            stop_ids=resolved_stops,
        )
        retry_triggered = bool(retry_stopper is not None and retry_stopper.triggered)
        if not retry_triggered and retry_fr == "stop":
            clean, raw = _decode_row_slice(proc, retry_tokens)
            return {
                "text": clean,
                "raw_text": raw,
                "finish_reason": "stop",
                "terminated_with_eos": retry_eos,
                "loop_guard_triggered": True,
                "loop_guard_outcome": "retried_clean",
            }

    if stopper is not None and stopper.keep_end is not None and stopper.keep_end > 0:
        trimmed = gen_tokens[: stopper.keep_end]
        out_fr = "loop_guard_trimmed"
    elif retry_stopper is not None and retry_stopper.keep_end is not None and retry_stopper.keep_end > 0:
        trimmed = retry_tokens[: retry_stopper.keep_end]
        out_fr = "loop_guard_trimmed"
    else:
        trimmed = retry_tokens if (retry_tokens and len(retry_tokens) <= len(gen_tokens)) else gen_tokens
        out_fr = "length" if len(trimmed) >= cap else "loop_guard_trimmed"

    clean, raw = _decode_row_slice(proc, trimmed)
    return {
        "text": clean,
        "raw_text": raw,
        "finish_reason": out_fr,
        "terminated_with_eos": False,
        "loop_guard_triggered": True,
        "loop_guard_outcome": "prefix_trimmed",
    }


__all__ = [
    "CausalSuffixLoopStoppingCriteria",
    "build_cross_doc_swap_indices",
    "compute_edit_ops_breakdown",
    "decode_page_with_loop_guard",
    "detect_suffix_token_loop",
    "resolve_stop_ids",
]
