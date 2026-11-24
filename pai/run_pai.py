"""PAI (Paying More Attention to Image, ECCV 2024) on LLaVA-1.5-7B: POPE and CHAIR on the team's subset.

Team subset and settings: Om's bundle (data/team/TEAM_README.md, manifest subset50_500_v1): POPE question_id 1-500 of
each variant, max_new_tokens 10; CHAIR the first 50 val2014 images by id, "Please describe this image in detail.",
max_new_tokens 512. Om decodes with 5 beams; PAI's own scripts decode greedily, so both are supported (--beams).

Uses the official PAI code (PAI/attention.py: image-attention amplification; PAI/CFG.py: subtract text-only logits)
and PAI's bundled LLaVA code and prompt template. One fix for beam search: PAI's CFG keeps its own text-only KV cache
and never reorders it when beams are reordered, so with beams > 1 each beam would subtract another beam's text-only
logits. BeamSafeCFG reorders that cache to follow the beams (identical to PAI's code for 1 beam); --cfg-check compares
it against a full recompute without cache. Writes one JSON line per item and resumes where it stopped.

    python run_pai.py --method pai      --task pope  --pope-type random --beams 5
    python run_pai.py --method baseline --task chair --beams 1
    add --limit N for a pilot.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "PAI"))

from attention import llama_modify  # noqa: E402  (official PAI)
from CFG import CFGLogits  # noqa: E402  (official PAI)
from constants import IMAGE_TOKEN_INDEX, IMAGE_TOKEN_LENGTH, INSTRUCTION_TEMPLATE, SYSTEM_MESSAGE  # noqa: E402
from llava.model.builder import load_pretrained_model  # noqa: E402
from llava.utils import disable_torch_init  # noqa: E402
from PIL import Image  # noqa: E402
from transformers.generation.logits_process import LogitsProcessorList  # noqa: E402

DATA = Path(os.environ.get("PAI_DATA", HERE / "data"))  # val2014/ images (get_data.sh)
RESULTS = Path(os.environ.get("PAI_RESULTS", HERE / "results" / "predictions"))
MODEL = "liuhaotian/llava-v1.5-7b"
CHAIR_QUERY = "Please describe this image in detail."  # team agreement (PAI's own: "Please help me describe the image in detail.")


def seed_all(seed: int = 927) -> None:  # PAI's seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_items(args) -> list[dict]:
    team = HERE / "subset"  # Om's shared subset (manifest subset50_500_v1)
    if args.task == "pope":
        rows = [json.loads(l) for l in open(team / f"pope_{args.pope_type}_500.jsonl")]
        items = [{"id": r["question_id"], "image": r["image"], "query": r["text"], "label": r["label"]} for r in rows]
    else:
        lines = [l.strip() for l in open(team / "chair_50_ids.csv")][1:]
        items = [{"id": int(i), "image": n, "query": CHAIR_QUERY} for i, n in (l.split(",") for l in lines if l)]
    return items[: args.limit] if args.limit else items


def out_path(args) -> Path:
    tag = "pope_" + args.pope_type if args.task == "pope" else "chair"
    name = f"{args.method}_beam{args.beams}_{tag}_tok{args.max_tokens}" + (f"_limit{args.limit}" if args.limit else "")
    return RESULTS / (name + ("_cfgcheck" if args.cfg_check else "") + ".jsonl")


class BeamSafeCFG(CFGLogits):
    """PAI's CFGLogits, with its text-only KV cache reordered to follow beam search (same as PAI for 1 beam)."""

    def __init__(self, *a, check: bool = False, **kw):
        super().__init__(*a, **kw)
        self.prev = None
        self.prompt_len = None
        self.check = check
        self.max_diff = 0.0

    def _set_cfg(self, on: bool) -> None:
        for i in range(self.start_layer, self.end_layer):
            self.model.model.layers[i].self_attn.use_cfg = on

    def __call__(self, input_ids, scores):
        scores = F.log_softmax(scores, dim=-1)
        if self.guidance_scale == 1:
            return scores
        self._set_cfg(True)  # text-only pass: PAI's attention boost is off (use_attn and not use_cfg)
        if self.out is None:
            self.prompt_len = input_ids.shape[1]
            self.out = self.model(self.uncond, use_cache=True)
        else:
            pkv = self.out.past_key_values
            if input_ids.shape[0] > 1:  # find which previous beam each current beam extends
                match = (input_ids[:, None, :-1] == self.prev[None, :, :]).all(-1)
                assert bool(match.any(1).all()), "beam history not found"
                idx = match.float().argmax(1)
                pkv = tuple((k.index_select(0, idx), v.index_select(0, idx)) for k, v in pkv)
            self.out = self.model(input_ids[:, -1:], use_cache=True, past_key_values=pkv)
        uncond = F.log_softmax(self.out.logits[:, -1, :], dim=-1)
        if self.check:  # reference: text-only prompt + this beam's tokens, no cache
            full = torch.cat([self.uncond, input_ids[:, self.prompt_len:]], 1)
            ref = F.log_softmax(self.model(full, use_cache=False).logits[:, -1, :], dim=-1)
            top = scores.argmax(-1, keepdim=True)
            self.max_diff = max(self.max_diff, (ref.gather(1, top) - uncond.gather(1, top)).abs().max().item())
        self._set_cfg(False)
        self.prev = input_ids.clone()
        cutoff = torch.log(torch.tensor(0.1)) + scores.max(dim=-1, keepdim=True).values
        out = self.guidance_scale * (scores - uncond) + uncond
        return out.masked_fill(scores < cutoff, -float("inf"))


def build_inputs(tokenizer, template: str, query: str):
    """PAI's prepare_llava_inputs for one item: [bos] + text before image + IMAGE token + text after."""
    prompt = template.replace("<question>", query)
    before, after = prompt.split("<ImageHere>")
    tb = tokenizer([before], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    ta = tokenizer([after], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    bos = torch.full((1, 1), tokenizer.bos_token_id, dtype=torch.long, device="cuda")
    img_start = tb.shape[1] + 1
    input_ids = torch.cat([bos, tb, torch.full((1, 1), IMAGE_TOKEN_INDEX, dtype=torch.long, device="cuda"), ta], 1)
    neg_prompt = torch.cat([bos, tb, ta], 1)  # same prompt without the image, for PAI's logits refinement
    return prompt, input_ids, neg_prompt, img_start, img_start + IMAGE_TOKEN_LENGTH


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["baseline", "pai", "paifix"], required=True,
                    help="paifix = what we report as PAI (official code + first-token fix); pai = official code as is")
    ap.add_argument("--task", choices=["pope", "chair"], required=True)
    ap.add_argument("--pope-type", choices=["random", "popular", "adversarial"], default="random")
    ap.add_argument("--max-tokens", type=int, default=None, help="default: 10 for POPE, 512 for CHAIR (team)")
    ap.add_argument("--beams", type=int, default=1, help="1 = greedy (PAI's scripts), 5 = Om's OPERA setup")
    ap.add_argument("--cfg-check", action="store_true", help="also recompute the text-only logits without cache")
    ap.add_argument("--alpha", type=float, default=0.2)  # PAI README settings for LLaVA-1.5
    ap.add_argument("--gamma", type=float, default=1.1)
    ap.add_argument("--start-layer", type=int, default=2)
    ap.add_argument("--end-layer", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.max_tokens is None:
        args.max_tokens = 10 if args.task == "pope" else 512

    seed_all()
    disable_torch_init()
    out = out_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    items = [it for it in load_items(args) if it["id"] not in done]
    print(f"{out.name}: {len(done)} done, {len(items)} to go", flush=True)
    if not items:
        return

    tokenizer, model, image_processor, _ = load_pretrained_model(MODEL, None, "llava-v1.5-7b")
    impl = getattr(model.config, "_attn_implementation", "eager")
    assert impl == "eager", f"PAI's attention patch needs eager attention, got {impl}"
    model.eval()
    template = SYSTEM_MESSAGE + INSTRUCTION_TEMPLATE["llava-1.5"]  # exactly as in PAI's eval scripts

    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(items, 1):
            img = Image.open(DATA / "val2014" / it["image"]).convert("RGB")
            pixels = image_processor(img, return_tensors="pt")["pixel_values"].half().cuda()
            prompt, input_ids, neg_prompt, img_start, img_end = build_inputs(tokenizer, template, it["query"])
            kwargs = {}
            if args.method in ("pai", "paifix"):
                llama_modify(model, args.start_layer, args.end_layer, True, args.alpha, True, img_start, img_end)
                if args.method == "paifix":
                    # PAI's llama_modify leaves use_cfg=True, which turns the boost OFF ("use_attn and not use_cfg"),
                    # and only CFGLogits resets it to False after its first call, i.e. after the first forward pass.
                    # So in the official code the first generated token (POPE's Yes/No) never gets the boost.
                    for i in range(args.start_layer, args.end_layer):
                        model.model.layers[i].self_attn.use_cfg = False
                cfg = BeamSafeCFG(args.gamma, neg_prompt.repeat(args.beams, 1), model, start_layer=args.start_layer,
                                  end_layer=args.end_layer, check=args.cfg_check)
                kwargs["logits_processor"] = LogitsProcessorList([cfg])
            with torch.inference_mode():
                ids = model.generate(input_ids=input_ids, images=pixels, do_sample=False, num_beams=args.beams,
                                     max_new_tokens=args.max_tokens, use_cache=True, **kwargs)
            ids = ids.clone()
            ids[ids == IMAGE_TOKEN_INDEX] = 0
            text = tokenizer.batch_decode(ids, skip_special_tokens=True)[0].split("ASSISTANT:")[-1].strip()
            row = {"id": it["id"], "image": it["image"], "query": it["query"], "ans": text, "method": args.method,
                   "beams": args.beams, "max_tokens": args.max_tokens, "prompt": prompt}
            if args.cfg_check and args.method != "baseline":
                row["cfg_cache_max_diff"] = cfg.max_diff
            if args.task == "pope":
                row["label"] = it["label"]
            else:
                row.update(image_id=it["id"], caption=text)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(items):
                print(f"{n}/{len(items)}  {(time.time() - t0) / n:.2f} s/item", flush=True)


if __name__ == "__main__":
    main()
