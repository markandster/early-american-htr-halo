#!/usr/bin/env bash
# Continued gold SFT ("cont15") from the merged ARM=real Stage 1 parent, then merge, verify and persist.
# Launch: nohup bash scripts/colab/run_cont15_sft.sh > /content/cont15_pipeline.log 2>&1 &
set -euo pipefail
trap 'echo FAILED > /content/CONT15_FAILED' ERR
export HF_HOME=/content/hf_cache
export PATH="/content/halo-venv/bin:${PATH}"
export PYTHON_BIN=/content/halo-venv/bin/python
export WANDB_MODE=disabled
export HALO_DATASET_NUM_PROC=1
export TOKENIZERS_PARALLELISM=false
export HALO_FLEX_SLIDING="${HALO_FLEX_SLIDING:-1}"

REPO=/content/early-american-htr-halo
CFG_DIR="${REPO}/configs/halo_colab"
CFG="${CFG_DIR}/gemma4_12b_sft_cont15.yaml"
OUT=/content/drive/MyDrive/eahtr_gemma4_12b_sham_20261203T034945Z_sham_a100/cont15
MERGED=/content/cont15_merged

rm -f /content/CONT15_DONE /content/CONT15_FAILED
if pgrep -f merge_and_eval_halo.py >/dev/null; then echo "ERROR: an eval still holds the GPU" >&2; exit 1; fi
test -f /content/stage1_parent_merged/config.json
test -f "${REPO}/data/halo_vlm_sft/dataset_dict.json"
if [[ -d "${OUT}/adapter" && -n "$(ls -A "${OUT}/adapter" 2>/dev/null)" ]]; then echo "ERROR: ${OUT}/adapter not empty" >&2; exit 1; fi
mkdir -p "${OUT}/adapter"

cd "${REPO}"
echo "COMMIT=$(git rev-parse HEAD)" | tee "${OUT}/provenance.txt"
"${PYTHON_BIN}" scripts/validate_halo_configs.py --config-dir "${CFG_DIR}" --halo-repo /content/halo
cp -a "${CFG}" "${OUT}/"
date -u +"TRAIN_START=%Y-%m-%dT%H:%M:%SZ" | tee -a "${OUT}/provenance.txt"

"${PYTHON_BIN}" /content/halo/scripts/training/sft.py "${CFG}" 2>&1 | tee /content/cont15_train.log
date -u +"TRAIN_END=%Y-%m-%dT%H:%M:%SZ" | tee -a "${OUT}/provenance.txt"
cp -a /content/cont15_train.log "${OUT}/"
"${PYTHON_BIN}" -c "from pathlib import Path; from eahtr.halo_smoke import verify_halo_run_log_finite_loss; print('Losses verified:', verify_halo_run_log_finite_loss(Path('/content/cont15_train.log'), min_steps=5))"

RESOLVED_ADAPTER="$("${PYTHON_BIN}" -c "from pathlib import Path; d=Path('${OUT}/adapter'); c=[d]+sorted([p for p in d.glob('checkpoint-*') if p.is_dir()], key=lambda p: int(p.name.split('-')[-1]), reverse=True); print(next(str(p) for p in c if (p/'adapter_model.safetensors').is_file()))")"
echo "RESOLVED_ADAPTER=${RESOLVED_ADAPTER}" | tee -a "${OUT}/provenance.txt"
rm -rf "${MERGED}"
"${PYTHON_BIN}" /content/halo/scripts/after_training/merge_peft_adapters.py --adapter_dir "${RESOLVED_ADAPTER}" --output_dir "${MERGED}"
"${PYTHON_BIN}" scripts/verify_mlx_export.py "${MERGED}" --reference-dir "${RESOLVED_ADAPTER}" | tee "${OUT}/verify_export.json"

cp -a "${MERGED}" "${OUT}/merged_bf16"
cp -a /content/cont15_pipeline.log "${OUT}/" 2>/dev/null || true
(cd "${OUT}" && find . -type f ! -name sha256sums.txt -print0 | sort -z | xargs -0 sha256sum > sha256sums.txt)
sync && sleep 15
echo DONE > /content/CONT15_DONE
