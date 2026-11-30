# Public Competition Benchmark Results

Development tuning, ablations, and checkpoint selection run exclusively on **`val`** (`CC-BY-4.0` Revolutionary City in-collection balanced split across all four institutions: `train=2,897` pages / `92.1%` across `17` large volumes [`1,424` APS / `1,303` HSP / `124` LCP / `46` MSS], `val=124` pages / `3.9%` across `21` groups [`83` APS / `31` HSP / `4` LCP / `6` MSS], and frozen `test_public=124` pages / `3.9%` across `21` groups [`94` APS / `10` HSP / `16` LCP / `4` MSS]; hard-disjoint by item/collection group `max_id_gap=30` + `REVCITY_COLLECTION_OVERRIDES`, `writer_key`, image SHA-256, `>= 8`-word exact text, and 32-word n-grams, with advisory perceptual `dHash` review). Split shape & reporting limits: all `42` small groups (`<= 40` pages, `248` pages total) go to eval (`val=3.9%`, `test_public=3.9%`, falling short of `5%` because small groups are exhausted) while `train` consists of `17` large volumes; default RevCity metadata has `attributed_hands = 0` unless `PORTAL_CREATOR_MAP_PATH` is supplied (so splits are **document-group disjoint** rather than writer-attributed or collection-verified across all collections); per-institution numbers outside APS (`HSP test=10`, `LCP val=4`, `MSS val=6 / test=4`) are **not reportable** as standalone per-institution benchmarks; and `hard_case_held_out.jsonl` contains `8` sparse (`<= 7`-word) diagnostic pages. Frozen **`test_public`** numbers below are populated only by a single post-freeze evaluation command after checkpoint, decoding settings, and metrics are locked. **LOC *By the People*** (`LCCN 2020446971`, Public Domain) is reported separately as an out-of-collection genre-shift challenge panel.

Every reported evaluation records:
- **Strict & Lenient WER / CER:** Strict preserves case, punctuation, period spelling, and line breaks (`Unicode NFC`); lenient strips punctuation and lowercases; zero-shot baselines also report dual-convention `raw_strict_cer_pct` against uncleaned XML.
- **Line-Break & Order Metrics:** `newline_cer_pct`, `line_boundary_f1_pct`, and `order_tolerant_cer_pct` (`eahtr.metrics.score_line_breaks`).
- **Causal & Statistical Controls:** Planned matched-compute Halo sham control (full-mode Colab `sham_short`, capped at `<= 512` pages, is a short unmatched control; smoke mode matches `real` at `128`), same-checkpoint **image-swap delta** (`swap_cer_degradation` via `merge_and_eval_halo.py --swap-images`), and clustered 95% **paired bootstrap CIs** (`paired_bootstrap_ci` by `document_id`, weighted by normalized `ref_chars` with pre-inference unique 1-to-1 baseline `record_id` matching).
- **Decoding Health Denominators:** Separately reports `loop_pages`, `budget_capped_pages`, `non_terminated_pages`, `editorial_leaks`, `modernizations`, `thinking_leak_pages`, and mean `eahtr.rewards`.

## Leaderboard & Ablation Tracker

| Model | Stage / Arm | Split Scope | Strict WER / CER | Newline F1 / Order-Tol CER | Swap Δ / 95% CI | Loop / Cap Pages | Mean Reward | Local MLX (`<= 24 GB`) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| `google/gemma-4-12B-it` | Zero-shot baseline (cleaned + raw) | `revcity-val` / frozen `test_public` | _pending_ | _pending_ | — | _pending_ | _pending_ | — | Primary track; 1120 soft tokens, `sdpa`, dual-convention |
| `google/gemma-4-12B-it` | Planned matched-compute sham (Halo) / short unmatched control (`sham_short` in full Colab) | `revcity-val` / frozen `test_public` | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | — | Proves image-conditioned learning; full Colab `sham_short` capped `<= 512` pages |
| `google/gemma-4-12B-it` | Stage 1 VLM SFT (Halo Primary) | `revcity-val` / frozen `test_public` | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ (8-bit <= 12.5 GiB) | Non-thinking parity template, trainable vision |
| `google/gemma-4-12B-it` | Stage 2 VLM SMPO (Conditional) | `revcity-val` / frozen `test_public` | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | Merged Stage 1 start + `chosen_sft_ratio: 1.0`; promoted only if `val` improves |
| `google/gemma-4-12B-it` | LOC Genre-Shift Challenge | `challenge_loc` | _pending_ | _pending_ | — | _pending_ | _pending_ | — | Out-of-distribution Public Domain panel |
| `thinkingmachines/Inkling-2-Small` | Conditional Image Pilot | `revcity-val` | _conditional_ | _conditional_ | _conditional_ | _conditional_ | _conditional_ | Excluded (>24 GB MLX) | Frozen-vision Stage 1 SFT (Stage 2 SMPO only if expert-shard reload is proven) pending Dec 1 EP=8 memory & serving check |

## Pre-Competition Colab Smoke Pilot (24 GB L4, 124 Train / 24 Val Pages)

| Model | Stage / Arm | Strict WER / CER | Lenient / Raw Strict CER | Newline CER / Line-Boundary F1 / Order-Tol CER | Image-Swap Δ (16 pages) | Loop / Cap / Non-Term | Editorial / Mod / Thinking Leaks | Mean Reward | Notes |
|---|---|---|---|---|---|---|---|---|---|
| `google/gemma-4-12B-it` | `baseline_zeroshot` | `159.99%` / `151.79%` | `103.03%` / `149.43%` | — | — | `7/24` / `8/24` / — | — / — / `0/24` | `-0.1715` | 24 stratified `val` pages; `1,120` soft tokens |
| `google/gemma-4-12B-it` | `ARM=real` QLoRA smoke (`main@89af415`) | `57.35%` / `38.12%` | `33.98%` / `37.80%` | `38.69%` / `14.84%` / `35.89%` | `+79.75 pp` (`swap CER 117.01%`) | `2/24` / `2/24` / `2/24` | `0` / `0` / `0` | `0.5595` | `124/124` pages, `0` OOMs (`10m55s`), `1,066` image tokens, trainable `model.embed_vision` |

Diagnostic note: `line_boundary_f1_pct=14.84%` and `2/24` loop/capped pages on this 124-page smoke are primary targets for pre-competition error analysis, full-corpus (`2,897`-page) training, and Stage 2 SMPO / repetition-penalty gating.

## Pre-Competition 80 GB A100 BF16 Smoke Record (`main@a67c784`)

Environment: `NVIDIA A100-SXM4-80GB` (`driver=580.82.07`), Halo `53fe34adcc4ef4bef9979ffaa1d50b5b5d4948b2`, `torch 2.11.0+cu130`, `transformers 5.23.0`, `peft 0.18.1`, `trl 1.14.2`, native BF16 LoRA (`load_in_4bit: false`, no 4-bit quantization), `1,092` image tokens, `<turn|>` label ID `106`.

| Run Variant | Exit | SFT Losses (5 steps) | SFT Adapter vs. Unmodified | Merge/Export & Natural Stop | Stage 1 → Stage 2 Continuity (`tol=0.15`) | Live PEFT vs. Merged Warning | SMPO Losses (5 steps) | Artifact / Publication Status |
|---|---|---|---|---|---|---|---|---|
| **Unmodified `main@a67c784`** | **`1` (FAIL)** | `[1.699, 1.351, 1.580, 1.214, 1.225]` | Reference (`checkpoint-5`) | Pass | **FAIL** (`diff=0.671921 > 0.15`; reference used stock `sdpa` vs. trainer `sdpa_flex_sliding`) | Warn `1.094727` (`base→SFT shift=4.736654`; passed abort guard) | `[2.478, 1.886, 2.576, 2.123, 2.584]` (continued after fail marker) | Published baseline code (`main@a67c784`) |
| **Temporary-checkout patched rerun** (`scripts/run_halo_smoke.sh` only) | **`0` (PASS)** | `[1.699, 1.351, 1.58, 1.214, 1.225]` | **Byte-for-byte identical** | Pass | **PASS** (**`0.0`** across all `32/32` comparisons under unchanged `0.15` limit) | Warn `0.691659` (passed separate abort guard) | `[2.478, 1.886, 2.576, 2.123, 2.584]` | [Fix published in `72390f8`](https://github.com/markandster/early-american-htr-halo/blob/72390f83068a46c335a72425a73bf631c38c99fe/scripts/run_halo_smoke.sh). Colab run log: `/tmp/halo_smoke_a100_fixed.log` |

The tested and committed script has Git blob ID `246bf0ac281898351f34f9051ac5280f274a014a`. The landing commit is [`72390f83068a46c335a72425a73bf631c38c99fe`](https://github.com/markandster/early-american-htr-halo/commit/72390f83068a46c335a72425a73bf631c38c99fe).

- **Resolved Continuity Failure vs. Remaining Merge Warning:** Reproducing the unmodified failure on identical frozen input tensors—both before adapters were created and with adapters disabled, under BF16 on both loads—showed the `0.671921` discrepancy came solely from the reference loader using stock `sdpa` while Halo's `SMPOTrainer` applied `apply_family_patches` (`sdpa_flex_sliding`). Resolving the reference backend through Halo's `apply_family_patches` (reading the requested backend from the generated SMPO YAML with training backend, thresholds, and assertions unchanged) reduced Stage 1 → Stage 2 continuity discrepancy to exact `0.0` across all `32` comparisons.
- **Separate Merge Warning Scope:** The live-PEFT-vs-merged advisory warning (`1.094727` unmodified / `0.691659` patched) compares unmerged BF16 LoRA (`W x + s B(Ax)`) against merged BF16 linear weights (`(W + s BA) x`) on Gemma 4; it passed its separate abort guard and remains distinct from the resolved Stage 1 → Stage 2 continuity check.
