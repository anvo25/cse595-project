#!/bin/bash
#SBATCH --job-name=vcd-all
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=vcd-all-%j.log
#SBATCH --mail-type=END,FAIL

set -euo pipefail
project="$HOME/VCD"
cd "$project"
die() { echo "$*" >&2; exit 1; }
[[ -s evaluate.py && -s requirements.txt && -s data/subset_manifest.json ]] ||
    die "Place the project files directly in $project."

py="$project/.gl-venv/bin/python"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE
export HF_HOME="$project/.hf-cache" HF_HUB_CACHE="$project/.hf-cache/hub"
export NLTK_DATA="$project/.nltk-data"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [[ ${1:-} == setup ]]; then
    [[ $# -eq 1 ]] || die "Usage: bash run_vcd_all.sh setup"
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    if [[ ! -x "$py" ]]; then
        base_py=""
        for candidate in "${VCD_PYTHON:-}" python3.11 python3.10 python3 python; do
            if [[ -n "$candidate" ]] && command -v "$candidate" >/dev/null &&
                "$candidate" -c 'import sys, venv; sys.exit(sys.version_info[:2] not in {(3, 10), (3, 11)})'; then
                base_py="$candidate"
                break
            fi
        done
        [[ -n "$base_py" ]] || die 'Load Python 3.11 or 3.10 on Great Lakes and rerun setup.'
        "$base_py" -m venv --without-pip "$project/.gl-venv"
    fi

    stage=$(mktemp -d "$project/.gl-setup.XXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    if ! "$py" -m pip --version >/dev/null 2>&1 && ! "$py" -m ensurepip --upgrade; then
        curl --fail --location --retry 3 https://bootstrap.pypa.io/get-pip.py -o "$stage/get-pip.py"
        "$py" "$stage/get-pip.py"
    fi
    # ensurepip can supply an old resolver. Use PyPI for build dependencies
    # and make the CUDA wheel available for the exact PyTorch version we need.
    pypi=https://pypi.org/simple
    "$py" -m pip install --no-cache-dir --index-url "$pypi" --upgrade pip
    "$py" -m pip install --no-cache-dir --index-url "$pypi" \
        --extra-index-url https://download.pytorch.org/whl/cu121 'torch==2.2.2+cu121'
    "$py" -m pip install --no-cache-dir --index-url "$pypi" -r requirements.txt 'accelerate==0.29.3'
    "$py" -c 'import torch; assert torch.version.cuda, "This environment needs the CUDA build of PyTorch"'

    "$py" fetch_images.py --dest "$project/val2014"
    mkdir -p annotations vendor/Hallucination/{utils,data} "$NLTK_DATA"
    if [[ ! -s annotations/instances_val2014.json || ! -s annotations/captions_val2014.json ]]; then
        archive="$project/annotations_trainval2014.zip"
        if [[ ! -s "$archive" ]]; then
            archive="$stage/annotations.zip"
            curl --fail --location --retry 3 \
                https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip -o "$archive"
        fi
        for name in instances_val2014 captions_val2014; do
            dest="annotations/$name.json"
            if [[ ! -s "$dest" ]]; then
                unzip -p "$archive" "$dest" > "$stage/$name.json"
                [[ -s "$stage/$name.json" ]] || die "Missing $dest in the COCO archive."
                mv "$stage/$name.json" "$dest"
            fi
        done
    fi

    revision=a967f2fc37cb8ae7d1de47243d37f51475a0ddef
    for file in utils/chair.py data/synonyms.txt; do
        if [[ ! -s "vendor/Hallucination/$file" ]]; then
            curl --fail --location --retry 3 \
                "https://raw.githubusercontent.com/LisaAnne/Hallucination/$revision/$file" -o "$stage/scorer-file"
            mv "$stage/scorer-file" "vendor/Hallucination/$file"
        fi
    done
    (cd vendor/Hallucination && sha256sum -c - <<'SUMS'
b05f701ce6ec0125dd700ffb80ed58bfcf2686df8c9bd62f70169cb928de4627  utils/chair.py
b685537b36fe21b791c87151b96a991ceb582edff19f3da204dcc7a7905502f2  data/synonyms.txt
SUMS
    )
    "$py" - <<'PY'
import os
import nltk
from huggingface_hub import snapshot_download
from llava import MODEL_ID, MODEL_REVISION

nltk.data.path[:] = [os.environ["NLTK_DATA"]]
try:
    nltk.word_tokenize("Check the tokenizer.")
except LookupError:
    nltk.download("punkt_tab", download_dir=nltk.data.path[0], raise_on_error=True)
    nltk.word_tokenize("Check the tokenizer.")

print(f"Staging {MODEL_ID} in {os.environ['HF_HUB_CACHE']}", flush=True)
snapshot_download(MODEL_ID, revision=MODEL_REVISION, cache_dir=os.environ["HF_HUB_CACHE"],
                  allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"])
PY
    echo 'Setup complete. Submit with sbatch run_vcd_all.sh'
    exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" ]] || die 'Use bash run_vcd_all.sh setup on the login node, then sbatch run_vcd_all.sh.'
[[ -x "$py" ]] || die 'Run cd ~/VCD && bash run_vcd_all.sh setup first.'
run_id=${1:-$SLURM_JOB_ID}
[[ $# -le 1 && "$run_id" =~ ^[0-9]+$ ]] || die "Usage: sbatch run_vcd_all.sh [previous-job-id]"
output="$project/runs/vcd-all-$run_id"
if [[ $# -eq 1 && ! -d "$output" ]]; then die "Cannot resume: $output does not exist."; fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
printf 'Evaluator: %s/evaluate.py\nPython: %s\nOutput: %s\n' "$project" "$py" "$output"
sha256sum ./*.py data/*.jsonl data/*.csv data/subset_manifest.json
"$py" -c 'import torch; assert torch.cuda.is_available(), "No assigned CUDA GPU visible"; print(torch.cuda.get_device_name(0))'
"$py" "$project/evaluate.py" \
    --images "$project/val2014" --annotations "$project/annotations" \
    --chair-repo "$project/vendor/Hallucination" --device cuda \
    --tasks pope chair --method all --decodings beam5 --schedule released --blur-sigma 5 --output "$output"

report="$output/report-pope-chair-beam5"
[[ -s "$report/comparison.html" && -s "$report/comparison.json" ]] || die "Expected reports in $report."
printf 'Open this report: %s/comparison.html\n' "$report"
