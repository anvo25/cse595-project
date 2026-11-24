#!/bin/bash
# The whole evaluation on the course account (one A40, 4 h per job). Every run resumes where the last stopped; if work
# is left when this job starts, it queues one follow-up job (afterany) and cancels it again if everything finishes.
#
#   sbatch run_all.sbatch                              # PAI (paifix) + plain LLaVA, 5 beams then greedy
#   METHODS="pai" sbatch run_all.sbatch                # PAI's official code as is
#   PILOT=1 sbatch --time=1:00:00 run_all.sbatch       # pilot: 4 POPE questions per variant + 1 CHAIR image
#
#SBATCH --job-name=pai-eval
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
PY=${PY:-$HOME/mamba_envs/pai/bin/python}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PILOT=${PILOT:-0}; CHAIN=${CHAIN:-0}
LIMIT_POPE=""; LIMIT_CHAIR=""
[ "$PILOT" = 1 ] && { LIMIT_POPE="--limit 4 --cfg-check"; LIMIT_CHAIR="--limit 1 --cfg-check"; }

runs() {
  for b in 5 1; do
    for m in ${METHODS:-paifix baseline}; do
      for t in random popular adversarial; do echo "$m pope --beams $b --pope-type $t $LIMIT_POPE"; done
      echo "$m chair --beams $b $LIMIT_CHAIR"
    done
  done
}

FOLLOW=""
if [ "$PILOT" != 1 ] && [ "$CHAIN" -lt 4 ]; then
  FOLLOW=$(sbatch --parsable --dependency=afterany:$SLURM_JOB_ID --export=ALL,CHAIN=$((CHAIN+1)) run_all.sbatch)
fi
fail=0
while read -r m task rest; do
  echo "== $(date +%H:%M) $m $task $rest"
  $PY -u run_pai.py --method "$m" --task "$task" $rest || { fail=1; echo "!! failed: $m $task $rest"; }
done < <(runs)
$PY -u score.py || fail=1
[ -n "$FOLLOW" ] && scancel "$FOLLOW"   # finished (or crashed): no follow-up needed
exit $fail
