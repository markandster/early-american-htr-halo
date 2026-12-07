#!/usr/bin/env python3
"""Merge a Halo PEFT adapter (optional) and evaluate a single checkpoint on val or frozen test_public.

Includes optional purely causal inference-time loop guard (`--loop-guard`), true EOS/EOT
termination tracking, char-level insertion/deletion decomposition, cross-document length-matched
swap control (`--swap-mode cross_doc`), and raw base-model flag (`--allow-raw-base-model`).

`--oneshot-exemplar-jsonl` (normally train.jsonl) adds one worked train page and its reference
transcription before every eval page. With `--allow-raw-base-model --loop-guard --loop-guard-retry`
this is the "best base" arm a fine-tuned checkpoint must beat, not just the zero-shot base.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from eahtr.candidates import DIPLOMATIC_PROMPT
from eahtr.eval_harness import (
    load_baseline_cer_map,
    load_eval_manifest,
    score_eval_predictions,
    write_json_atomic,
)
from eahtr.halo_export import verify_exported_vlm_dir
from eahtr.loop_guard import (
    CausalSuffixLoopStoppingCriteria,
    build_cross_doc_swap_indices,
    compute_edit_ops_breakdown,
    decode_page_with_loop_guard,
    detect_suffix_token_loop,
    resolve_stop_ids,
)
from eahtr.oneshot import build_transcription_messages, exemplar_provenance, select_oneshot_exemplar


def _apply_chat_prompt(proc: Any, *, model_family: str, exemplar_text: str | None = None) -> str:
    """Build the diplomatic transcription prompt (optionally one-shot), forcing thinking off on Gemma 4."""
    msgs = build_transcription_messages(DIPLOMATIC_PROMPT, exemplar_text)
    if model_family == "gemma4":
        try:
            return str(
                proc.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            pass
    return str(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge Halo adapter (optional) and evaluate VLM on JSONL panel.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Merged HF checkpoint directory (or raw model ID/dir with --allow-raw-base-model)",
    )
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Optional Halo PEFT adapter dir to merge into --model-dir first")
    parser.add_argument("--halo-repo", type=Path, default=Path("/tmp/halo"), help="Halo checkout containing merge_peft_adapters.py")
    parser.add_argument("--eval-jsonl", type=Path, required=True, help="Evaluation manifest JSONL (val.jsonl or frozen test_public.jsonl)")
    parser.add_argument("--image-root", type=Path, default=None, help="Optional directory overriding manifest image root")
    parser.add_argument("--allow-frozen-test", action="store_true", help="Required guard to evaluate test_public manifests")
    parser.add_argument("--allow-raw-base-model", action="store_true", help="Bypass verify_exported_vlm_dir when scoring un-staged base model")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--baseline-predictions", type=Path, default=None, help="Optional baseline JSON for paired cluster bootstrap CIs")
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Fixed inference-time decode token cap")
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--loop-guard", action="store_true", help="Enable causal suffix-period loop guard (stop-only by default)")
    parser.add_argument("--loop-guard-retry", action="store_true", help="Run one deterministic single-page retry when --loop-guard triggers")
    parser.add_argument("--loop-guard-retry-penalty", type=float, default=1.08, help="Repetition penalty used on deterministic retry when --loop-guard-retry is set")
    parser.add_argument("--loop-guard-max-period", type=int, default=256, help="Maximum suffix token period length L inspected by --loop-guard")
    parser.add_argument("--swap-images", action="store_true", help="Permute image paths across pages to verify vision grounding")
    parser.add_argument("--swap-mode", choices=("cyclic", "cross_doc"), default="cyclic", help="Swap pairing strategy when --swap-images is set")
    parser.add_argument("--dual-convention", action="store_true", help="Also report raw_strict_cer_pct against row['raw_text']")
    parser.add_argument("--model-family", choices=("gemma4", "inkling2"), default="gemma4")
    parser.add_argument(
        "--oneshot-exemplar-jsonl",
        type=Path,
        default=None,
        help="Train manifest supplying one worked example shown before every eval page (best-base arm)",
    )
    parser.add_argument(
        "--oneshot-record-id",
        default=None,
        help="Exemplar record_id; default picks the median-length eligible train page deterministically",
    )
    args = parser.parse_args()
    if args.oneshot_record_id is not None and args.oneshot_exemplar_jsonl is None:
        print("--oneshot-record-id requires --oneshot-exemplar-jsonl", file=sys.stderr)
        return 2
    if args.oneshot_exemplar_jsonl is not None and args.model_family != "gemma4":
        # Two-image prompt layout is verified only against the Gemma 4 chat template and processor.
        print("--oneshot-exemplar-jsonl is supported only with --model-family gemma4", file=sys.stderr)
        return 2

    try:
        rows = load_eval_manifest(
            args.eval_jsonl,
            allow_frozen_test=args.allow_frozen_test,
            max_pages=args.max_pages,
            image_root=args.image_root,
        )
        base_map = None
        if args.baseline_predictions is not None:
            eval_ids = [str(r["record_id"]).strip() for r in rows]
            base_map = load_baseline_cer_map(args.baseline_predictions, eval_ids)
        exemplar = None
        exemplar_prov = None
        if args.oneshot_exemplar_jsonl is not None:
            exemplar_rows = load_eval_manifest(args.oneshot_exemplar_jsonl, image_root=args.image_root)
            exemplar = select_oneshot_exemplar(exemplar_rows, rows, record_id=args.oneshot_record_id)
            exemplar_prov = exemplar_provenance(exemplar)  # fails here, before the model loads
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.adapter_dir is not None:
        merge_script = args.halo_repo / "scripts" / "after_training" / "merge_peft_adapters.py"
        subprocess.run(
            [sys.executable, str(merge_script), "--adapter_dir", str(args.adapter_dir), "--output_dir", str(args.model_dir)],
            check=True,
        )

    if not args.allow_raw_base_model:
        verify_exported_vlm_dir(args.model_dir, model_family=args.model_family, reference_dir=args.adapter_dir)

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_ref = str(args.model_dir)
    proc = AutoProcessor.from_pretrained(model_ref)
    model = AutoModelForImageTextToText.from_pretrained(
        model_ref,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa" if args.model_family == "gemma4" else "eager",
    )
    model.eval()
    stop_ids = resolve_stop_ids(model, proc)

    swap_map = (
        build_cross_doc_swap_indices(rows)
        if (args.swap_images and args.swap_mode == "cross_doc")
        else [(idx + 1) % max(1, len(rows)) for idx in range(len(rows))]
    )

    exemplar_text: str | None = None
    exemplar_im = None
    if exemplar is not None:
        exemplar_text = str(exemplar["text"])
        with Image.open(exemplar["image_path"]) as ex_raw:
            exemplar_im = ex_raw.convert("RGB")  # PIL returns a loaded copy, safe after close

    raw_predictions: list[dict[str, Any]] = []
    cap = int(args.max_new_tokens)
    for idx, row in enumerate(rows):
        img_path = rows[swap_map[idx]]["image_path"] if (args.swap_images and len(rows) > 1) else row["image_path"]
        raw_im = Image.open(img_path)
        rgb_im = None
        try:
            rgb_im = raw_im.convert("RGB")
            prompt = _apply_chat_prompt(proc, model_family=args.model_family, exemplar_text=exemplar_text)
            # One sample per call: the exemplar image fills the first placeholder, the eval page the second.
            images: list[Any] = [[exemplar_im, rgb_im]] if exemplar_im is not None else [rgb_im]
            inputs = proc(text=[prompt], images=images, return_tensors="pt").to(model.device)
        finally:
            if rgb_im is not None and rgb_im is not raw_im and hasattr(rgb_im, "close"):
                rgb_im.close()
            if hasattr(raw_im, "close"):
                raw_im.close()

        raw_predictions.append(
            decode_page_with_loop_guard(
                model,
                proc,
                inputs,
                cap=cap,
                repetition_penalty=args.repetition_penalty,
                loop_guard=args.loop_guard,
                retry_penalty=args.loop_guard_retry_penalty,
                loop_guard_retry=args.loop_guard_retry,
                max_period=args.loop_guard_max_period,
                stop_ids=stop_ids,
            )
        )

    scores, preds = score_eval_predictions(
        rows,
        raw_predictions,
        swap_images=args.swap_images,
        dual_convention=args.dual_convention,
        baseline_cer_map=base_map,
    )
    scores.update(compute_edit_ops_breakdown(preds))
    scores["eos_terminated_pages"] = sum(1 for r in raw_predictions if r.get("terminated_with_eos"))
    scores["loop_guard_enabled"] = bool(args.loop_guard)
    scores["loop_guard_retry"] = bool(args.loop_guard and args.loop_guard_retry)
    scores["loop_guard_retry_penalty"] = (
        float(args.loop_guard_retry_penalty) if (args.loop_guard and args.loop_guard_retry) else None
    )
    scores["loop_guard_triggered_pages"] = sum(1 for r in raw_predictions if r.get("loop_guard_triggered"))
    scores["loop_guard_retried_clean_pages"] = sum(
        1 for r in raw_predictions if r.get("loop_guard_outcome") == "retried_clean"
    )
    scores["loop_guard_trimmed_pages"] = sum(
        1 for r in raw_predictions if r.get("loop_guard_outcome") == "prefix_trimmed"
    )
    rec_digest = hashlib.sha256("\n".join(str(r["record_id"]) for r in rows).encode("utf-8")).hexdigest()
    scores["eval_provenance"] = {
        "model_dir": model_ref,
        "eval_jsonl": str(args.eval_jsonl),
        "n_rows": len(rows),
        "repetition_penalty": float(args.repetition_penalty),
        "loop_guard": bool(args.loop_guard),
        "loop_guard_retry": bool(args.loop_guard and args.loop_guard_retry),
        "swap_mode": args.swap_mode if args.swap_images else None,
        "record_ids_sha256": rec_digest,
        "oneshot_exemplar_jsonl": str(args.oneshot_exemplar_jsonl) if exemplar is not None else None,
    }
    scores["prompt_mode"] = "one_shot" if exemplar is not None else "zero_shot"
    scores["oneshot_exemplar"] = exemplar_prov
    for pred, raw_pred in zip(preds, raw_predictions):
        pred["loop_guard_outcome"] = raw_pred.get("loop_guard_outcome")
        pred["terminated_with_eos"] = raw_pred.get("terminated_with_eos")

    write_json_atomic(args.out_json, {"scores": scores, "predictions": preds})
    print(json.dumps(scores, indent=2))
    return 0


__all__ = [
    "CausalSuffixLoopStoppingCriteria",
    "build_cross_doc_swap_indices",
    "compute_edit_ops_breakdown",
    "decode_page_with_loop_guard",
    "detect_suffix_token_loop",
    "main",
    "resolve_stop_ids",
]


if __name__ == "__main__":
    raise SystemExit(main())
