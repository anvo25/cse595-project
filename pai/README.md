# PAI on LLaVA-1.5-7B

PAI ("Paying More Attention to Image", Liu et al., ECCV 2024) is a training-free fix for hallucination. At every
generated token it (1) boosts the attention the current token pays to the 576 image tokens (layers 2-31, alpha 0.2)
and (2) subtracts the logits of the same prompt without the image (gamma 1.1).

Evaluated on the team subset (Om's bundle, manifest `subset50_500_v1`, in `subset/`): POPE question_id 1-500 of each
COCO variant (max 10 new tokens) and CHAIR on the first 50 val2014 images by id (max 512 new tokens).

![results](results/pai_results_table.png)

## What "PAI" means here

We use the official code ([LALBJ/PAI](https://github.com/LALBJ/PAI) @ 9bbd8bd) with two fixes, both in `run_pai.py`:

1. **First token.** In the official code the attention boost is skipped on the first generated token (`llama_modify`
   leaves `use_cfg=True`, which turns the boost off until the logits processor runs once). For POPE that token is the
   Yes/No answer. `--method paifix` turns the flag off before generation; this is what we report as PAI.
   `--method pai` is the official code as is.
2. **Beam search.** The official logits processor keeps a KV cache for the no-image pass but never reorders it when
   beam search reorders beams. `BeamSafeCFG` reorders it (checked against a full recompute: max log-prob difference
   0.003-0.025, fp16 noise). With greedy decoding it is the same as the official code.

Decoding: 5-beam (same as Om's runs) and greedy (PAI's default). Prompt template, model and settings follow PAI's
eval scripts: `liuhaotian/llava-v1.5-7b`, fp16, eager attention.

## Run it (Great Lakes)

```bash
bash setup_env.sh                       # PAI code + env (~/mamba_envs/pai)
bash get_data.sh                        # 134 COCO images + CHAIR annotations into ./data
sbatch --account=cse595f26_class --partition=standard --mem=16G --time=1:00:00 download_models.sh
PILOT=1 sbatch --time=1:00:00 run_all.sbatch   # a few items, checks everything runs
sbatch run_all.sbatch                   # full run, ~2.5 h on one A40
```

`run_pai.py --method {baseline,pai,paifix} --task {pope,chair} --beams {1,5}` runs one setting and resumes if stopped.
`score.py` writes `results/summary.{json,md}`; `make_table_png.py` draws `results/pai_results_table.png`.
Set `PAI_DATA` / `PAI_RESULTS` to keep data or predictions elsewhere (e.g. scratch).

## Files

| | |
|---|---|
| `results/predictions/` | one JSON line per item: `<method>_beam<B>_<task>_tok<N>.jsonl` (`paifix` = PAI, `pai` = official code, `baseline` = LLaVA) |
| `results/summary.md` | every metric for every run (POPE acc/prec/rec/F1/FPR/yes ratio, CHAIR_s/CHAIR_i/recall/words) |
| `subset/` | Om's shared subset files, unchanged |
