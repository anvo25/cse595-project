#!/bin/bash
# LLaVA-1.5-7B (original LLaVA format, as PAI and OPERA use) and its CLIP vision tower into $HF_HOME.
# Large (~14 GB): run it as a CPU job (sbatch --account=cse595f26_class --partition=standard --mem=16G --time=1:00:00 download_models.sh)
set -euo pipefail
PY=${PY:-$HOME/mamba_envs/pai/bin/python}
for repo in liuhaotian/llava-v1.5-7b openai/clip-vit-large-patch14-336; do
  "$PY" -c "import sys; from huggingface_hub import snapshot_download as d; print(d(sys.argv[1], allow_patterns=['*.json','*.bin','*.safetensors','*.model','*.txt']))" "$repo"
done
