#!/usr/bin/env bash
# Rebuild the merged ARM=real Stage 1 parent on the Colab VM from its LoRA adapter (checkpoint-545)
# and the staged 1120-token base, then check it against the canonical merged_bf16 hashes.
set -euo pipefail
DR="/content/drive/MyDrive/eahtr_gemma4_12b_sham_20261203T034945Z_sham_a100"
SRC="${DR}/cont15_stage1_parent_adapter"
ADAPTER="/content/stage1_parent_adapter"
MERGED="/content/stage1_parent_merged"
BASE="/content/early-american-htr-halo/checkpoints/halo_runs/gemma4-12b-highres-1120"
PY=/content/halo-venv/bin/python
export HF_HOME=/content/hf_cache

test -f "${BASE}/config.json"
rm -rf "${ADAPTER}" && mkdir -p "${ADAPTER}" && cp -a "${SRC}/." "${ADAPTER}/"
(cd "${ADAPTER}" && sha256sum -c - <<'EOF'
fa49ddf36dded00d02ddd73134f9c5d4739f10e119108949520e8a6a564c073a  adapter_config.json
debec45bc3fa1589a6a9676a5a00e9b78aee063965fae97f9022f793487c82c3  adapter_model.safetensors
bd8fe1963f1ecad209c4ec6d94bdc035cabafabdcf63030b0415695b2ab3cc98  chat_template.jinja
c518540ccad8db89cdac6b2b290c1635c4b8eadc1b3558015a734c53764c2683  processor_config.json
9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb  tokenizer.json
437a59ae3f93ae415eed009fabba9a8bf7c2024ff359a712e766ee7f09809a5a  tokenizer_config.json
EOF
)
echo ADAPTER_SHA_OK

rm -rf "${MERGED}"
"${PY}" /content/halo/scripts/after_training/merge_peft_adapters.py --adapter_dir "${ADAPTER}" --output_dir "${MERGED}"

# Bit-identity against the canonical Stage 1 merged_bf16 (informational; export parity below is the gate).
(cd "${MERGED}" && sha256sum -c - <<'EOF' && echo PARENT_BIT_IDENTICAL || echo PARENT_HASH_MISMATCH_INFO
5c6d3ab449af59f1b9c551e94da2d30eae60660a36ffa98c6b7c1a12e03ddb83  model-00001-of-00005.safetensors
6e22a228a6ae32a11da6eb4752bb5021ce9fd75b7b1671de8a3ad4604c6af0cd  model-00002-of-00005.safetensors
1bf5a792486d774768732f9adaacbb61d230212af4f80666c5fd29f6b7278122  model-00003-of-00005.safetensors
53742acdc14ad58ba489f28c81efe658696824fa4ed556f9b7b535689ce0b192  model-00004-of-00005.safetensors
8a1182ff900151b5ea85e3d47dc029426a7c7e9a380f14d667dbd6c5ac960968  model-00005-of-00005.safetensors
4f17e017d5f0059a68ab38ee17f31d06e890aa6c87434fe635262b3a21459be7  model.safetensors.index.json
EOF
)
"${PY}" /content/early-american-htr-halo/scripts/verify_mlx_export.py "${MERGED}" --reference-dir "${ADAPTER}"
echo PARENT_OK
