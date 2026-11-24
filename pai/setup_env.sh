#!/bin/bash
# One-time setup on a Great Lakes login node: the official PAI code (pinned) + a mamba env with PAI's versions.
#   bash setup_env.sh            # env at ~/mamba_envs/pai (override with ENV=/path)
set -euo pipefail
cd "$(dirname "$0")"
[ -d PAI ] || git clone -q https://github.com/LALBJ/PAI.git PAI
git -C PAI checkout -q 9bbd8bd57a0b0923f996197e4bd3e02cc10b8d58
module load mamba/py3.12
ENV=${ENV:-$HOME/mamba_envs/pai}
[ -x "$ENV/bin/python" ] || mamba create -y -q -p "$ENV" python=3.10
PIP="$ENV/bin/python -m pip install --no-cache-dir -q"
$PIP torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
$PIP transformers==4.37.0 tokenizers==0.15.2 accelerate==0.31.0 sentencepiece==0.2.0 protobuf==5.27.2 \
     einops==0.8.0 timm==1.0.7 peft==0.11.1 nltk==3.8.1 numpy==1.26.0 pycocotools pillow tqdm pyyaml shortuuid \
     matplotlib "setuptools<70"
"$ENV/bin/python" -c "import nltk; [nltk.download(p, quiet=True) for p in ['punkt','averaged_perceptron_tagger','wordnet','omw-1.4']]"
"$ENV/bin/python" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
