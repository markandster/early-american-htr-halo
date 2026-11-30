#!/usr/bin/env python3
"""End-to-end 1-command GPU plumbing dry run across data, preflight, eval, rollouts, OOF, and HF dry-run."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HALO_URL = "https://github.com/whitecircle/halo.git"
HALO_COMMIT = "997dac3cc99640e6c445fae631d1f864a74b6a01"
GEMMA_REV = "43c9d014b231"
_PREP_CODE = """
import json
from pathlib import Path
from eahtr.candidates import REVCITY_ZENODO_URL
from eahtr.halo_smoke import fetch_revcity_smoke_sample
pages_dir = Path({pages_dir!r})
rows = sorted(fetch_revcity_smoke_sample(REVCITY_ZENODO_URL, pages_dir, max_pages=16), key=lambda r: len(r["text"]))
assert len(rows) >= 16, f"Expected >=16 pages, got {{len(rows)}}"
mk = lambda r, sp, gid: {{**r, "split": sp, "document_id": f"g_{{gid}}", "writer_key": f"g_{{gid}}", "writer_attributed": False, "image_path": "../pages/" + Path(r["image_path"]).name, "raw_text": r["text"]}}
mdir = Path({mdir!r})
(mdir / "val.jsonl").write_text("\\n".join(json.dumps(mk(r, "val", 90 + i)) for i, r in enumerate(rows[:4])) + "\\n", encoding="utf-8")
(mdir / "train.jsonl").write_text("\\n".join(json.dumps(mk(r, "train", i % 4)) for i, r in enumerate(rows[4:16])) + "\\n", encoding="utf-8")
print(f"Prepared train=12, val=4; shortest val chars={{[len(r['text']) for r in rows[:4]]}}")
"""


def _sh(cmd: str, *, cwd: Path | None = None, env: dict[str, str] | None = None, check: bool = True) -> int:
    print(f"\n>>> {cmd}", flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=cwd, env=env, check=False).returncode
    if check and rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {cmd}")
    return rc


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Run live GPU plumbing verification across all competition CLIs.")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/plumb"))
    ap.add_argument("--halo-dir", type=Path, default=Path("/tmp/halo"))
    ap.add_argument("--venv-dir", type=Path, default=Path("/tmp/plumb-venv"))
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--force-generation", action="store_true")
    ap.add_argument("--min-vram-gb", type=float, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    args = ap.parse_args()

    _sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && free -h && df -h /")
    drv = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).splitlines()[0].strip()
    mib = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True).splitlines()[0].strip())
    vram_gb = round(mib / 1024.0, 2)
    skip_gen = args.skip_generation or ((vram_gb < 20.0) and not args.force_generation)
    min_vram = args.min_vram_gb if args.min_vram_gb is not None else (12.0 if vram_gb < 20.0 else 20.0)
    print(f"Detected GPU VRAM={vram_gb} GiB, driver={drv}, skip_generation={skip_gen}, force_generation={args.force_generation}, min_vram={min_vram}", flush=True)

    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    if not (args.halo_dir / ".git").is_dir():
        _sh(f"git clone --filter=blob:none --no-checkout {HALO_URL} {args.halo_dir}")
    _sh(f"git -C {args.halo_dir} fetch --depth 1 origin {HALO_COMMIT} && git -C {args.halo_dir} checkout {HALO_COMMIT}")

    _sh("command -v uv >/dev/null 2>&1 || pip install -q uv")
    _sh(f"uv venv --clear --python 3.12 {args.venv_dir}")
    py = f"{args.venv_dir}/bin/python"
    _sh(f"uv pip install --python {py} -e {repo}", cwd=repo)
    idx = subprocess.check_output([py, "-c", f"from eahtr.halo_smoke import select_pytorch_cuda_index; print(select_pytorch_cuda_index('{drv}'))"], text=True, cwd=repo).strip()
    _sh(f'uv pip install --python {py} --index-url {idx} "torch==2.11.0" "torchvision==0.26.0"')
    _sh(
        f'uv pip install --python {py} --extra-index-url {idx} --index-strategy unsafe-best-match '
        '"transformers==5.24.1" "trl==1.14.2" "peft==0.22.0" "accelerate>=1.11.0,<1.12.0" '
        '"datasets>=5.0.1,<6.0.0" "ruamel.yaml>=0.19.1,<0.20.0" "pydantic>=2.6.4,<3.0.0" '
        '"huggingface-hub>=1.0.0,<2.0.0" "pyarrow>=24.0.0,<25.0.0" "tokenizers>=0.23.1,<0.24.0" '
        '"bitsandbytes>=0.49.2,<0.50.0" "liger-kernel>=0.8.4,<0.9.0" "flash-linear-attention>=0.6.0,<0.7.0" '
        '"multiprocess>=0.70.19,<0.71.0" "pandas>=2.2.1,<3.0.0" "pillow>=13.0,<14.0" einops wandb clearml tabulate boto3 s3fs openai backoff typer click'
    )
    _sh(f"uv pip install --python {py} --no-deps -e {args.halo_dir}")

    env = {**os.environ, "PYTHONPATH": f"{repo / 'src'}"}
    staged = args.work_dir / "gemma4_12b_highres"
    _sh(f"{py} scripts/stage_gemma4_highres.py --model google/gemma-4-12B-it --revision {GEMMA_REV} --out-dir {staged} --max-soft-tokens 1120 --chat-template configs/halo/templates/gemma4_htr_nothink.jinja", cwd=repo, env=env)

    mdir = args.work_dir / "revcity" / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "_prep.py").write_text(_PREP_CODE.format(pages_dir=str(args.work_dir / "revcity" / "pages"), mdir=str(mdir)), encoding="utf-8")
    _sh(f"{py} {args.work_dir / '_prep.py'}", cwd=repo, env=env)

    steps = [
        ("1_oof_folds", f"{py} scripts/build_oof_folds.py --train-jsonl {mdir}/train.jsonl --out-dir {mdir}/oof --num-folds 2"),
        ("2_sft_ds", f"{py} scripts/export_halo_datasets.py --mode sft --train-jsonl {mdir}/train.jsonl --val-jsonl {mdir}/val.jsonl --out-dir {args.work_dir}/sft --tokenizer {staged} --max-length 4096 --vision-tokens 1120"),
        ("3_sham_ds", f"{py} scripts/export_halo_datasets.py --mode sft --sham --train-jsonl {mdir}/train.jsonl --val-jsonl {mdir}/val.jsonl --out-dir {args.work_dir}/sham --tokenizer {staged} --max-length 4096 --vision-tokens 1120"),
        ("4_preflight", f"{py} scripts/preflight_pod.py --work-dir {args.work_dir} --min-disk-gb 10 --min-vram-gb {min_vram} --halo-repo {args.halo_dir} --dataset-dir {args.work_dir}/sft --dataset-dir {args.work_dir}/sham --manifest {mdir}/val.jsonl --out-json {args.work_dir}/pre.json"),
    ]
    if not skip_gen:
        steps.extend([
            ("5_eval_base", f"{py} scripts/merge_and_eval_halo.py --model-dir {staged} --eval-jsonl {mdir}/val.jsonl --max-pages 2 --max-new-tokens {args.max_new_tokens} --dual-convention --out-json {args.work_dir}/base.json"),
            ("6_eval_swap", f"{py} scripts/merge_and_eval_halo.py --model-dir {staged} --eval-jsonl {mdir}/val.jsonl --max-pages 2 --max-new-tokens {args.max_new_tokens} --swap-images --repetition-penalty 1.1 --baseline-predictions {args.work_dir}/base.json --out-json {args.work_dir}/swap.json"),
            ("7_analyze", f"{py} scripts/analyze_eval_predictions.py --predictions {args.work_dir}/swap.json --baseline {args.work_dir}/base.json --manifest {mdir}/val.jsonl --out-json {args.work_dir}/ana.json"),
            ("8_rollouts", f"{py} scripts/generate_halo_rollouts.py --model-dir {staged} --train-jsonl {mdir}/oof/oof_fold0_holdout.jsonl --max-prompts 1 --k 2 --max-new-tokens-cap {args.max_new_tokens} --min-reward-margin 0.0 --source-fold fold0 --out-pref-jsonl {args.work_dir}/pf0.jsonl --out-rollouts-jsonl {args.work_dir}/rr.jsonl"),
        ])

    res = {k: ("PASS" if _sh(c, cwd=repo, env=env, check=False) == 0 else "FAIL") for k, c in steps}
    if not skip_gen:
        pf0 = args.work_dir / "pf0.jsonl"
        pf_val = args.work_dir / "pf_val.jsonl"
        r9_val = _sh(
            f"{py} scripts/generate_halo_rollouts.py --model-dir {staged} --train-jsonl {mdir}/val.jsonl --allow-eval-split --max-prompts 1 --k 2 --max-new-tokens-cap {args.max_new_tokens} --min-reward-margin 0.0 --source-fold val --out-pref-jsonl {pf_val}",
            cwd=repo, env=env, check=False,
        )
        if pf0.exists() and pf0.read_text(encoding="utf-8").strip() and r9_val == 0 and pf_val.exists() and pf_val.read_text(encoding="utf-8").strip():
            r9a = _sh(f"{py} scripts/merge_oof_preferences.py --inputs {pf0} --out-jsonl {args.work_dir}/pt.jsonl --eval-manifests {mdir}/val.jsonl --min-reward-margin 0.0 --out-summary {args.work_dir}/pa.json", cwd=repo, env=env, check=False)
            r9b = _sh(f"{py} scripts/export_halo_datasets.py --mode preference --train-jsonl {args.work_dir}/pt.jsonl --val-jsonl {pf_val} --out-dir {args.work_dir}/smpo --tokenizer {staged} --max-length 4096 --max-prompt-length 1600 --vision-tokens 1120", cwd=repo, env=env, check=False)
            res["9_merge_oof_smpo"] = "PASS" if (r9a == 0 and r9b == 0) else f"FAIL({r9a},{r9b})"
        else:
            res["9_merge_oof_smpo"] = f"FAIL_VAL({r9_val})" if r9_val != 0 else "SKIP_EMPTY_PREF"
    res["10_backup_hf"] = "PASS" if _sh(f"{py} scripts/backup_checkpoint_hf.py --checkpoint-dir {staged} --repo-id dryrun-owner/eahtr-test --dry-run", cwd=repo, env=env, check=False) == 0 else "FAIL"

    print("\n=== PLUMBING SUMMARY ===", json.dumps(res, indent=2), flush=True)
    for label, fname in (("PREFLIGHT", "pre.json"), ("VAL_BASE_SCORES", "base.json"), ("ANALYSIS", "ana.json"), ("PREF_AUDIT", "pa.json")):
        fpath = args.work_dir / fname
        if fpath.is_file():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            payload = data.get("scores", data) if fname == "base.json" else data
            print(f"\n=== {label} ===", json.dumps(payload, indent=2)[:1500], flush=True)
    oof0 = json.loads((mdir / "oof" / "oof_fold0_train.jsonl").read_text(encoding="utf-8").splitlines()[0])["image_path"]
    print(f"OOF0_IMG={oof0}", flush=True)
    failed = [k for k, v in res.items() if v.startswith("FAIL")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
