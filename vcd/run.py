import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import torch
import transformers
from benchmarks import CAPTION_PROMPT, VARIANTS, examples, pope_metrics, write_file
from llava import MODEL_ID, MODEL_REVISION, SYSTEM, encode, load_llava
from vcd import decode
def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["image", "pope", "chair"])
    p.add_argument("--image", type=Path, help="single image for the image task")
    p.add_argument("--prompt", help="custom question for the image task")
    p.add_argument("--images", type=Path, help="folder containing COCO val2014 JPEGs")
    p.add_argument("--variant", choices=VARIANTS, help="required for POPE")
    p.add_argument("--out", type=Path, help="one output directory per benchmark configuration")
    p.add_argument("--limit", type=int, help="run only the first N examples")
    p.add_argument("--method", choices=["vcd", "baseline", "vcd_blur"], default="vcd")
    p.add_argument("--selection", choices=["sample", "greedy", "beam5"], default="sample")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--noise-step", type=int, choices=range(1000), metavar="0..999")
    p.add_argument("--schedule", choices=["paper", "released"], default="released")
    p.add_argument("--blur-sigma", type=float, default=5.0, help="Gaussian blur sigma in pixels for vcd_blur")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default=MODEL_ID, help="HF model ID or local HF-format folder")
    p.add_argument("--revision", help="HF model revision or commit hash")
    p.add_argument("--device", choices=["cuda", "cpu"],
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-tokens", type=int, help="override generation length for image mode")
    a = p.parse_args()
    if a.task == "image" and (not a.image or a.images or a.out or a.limit):
        p.error("image needs --image; --images, --limit and --out belong to benchmark tasks")
    if a.task != "image" and (not a.images or not a.out or a.prompt or a.image or a.max_tokens is not None):
        p.error("benchmark tasks require --images and --out and use fixed prompts and token limits")
    if (a.task == "pope") != bool(a.variant):
        p.error("specify --variant exactly when running pope")
    if any(v is not None and v < 1 for v in (a.limit, a.max_tokens)):
        p.error("token and example limits must be positive")
    if a.revision is None:
        a.revision = MODEL_REVISION if a.model == MODEL_ID else "main"
    if a.noise_step is None:
        a.noise_step = 999 if a.task == "pope" else 500
    if a.max_tokens is None:
        a.max_tokens = {"image": 64, "pope": 10, "chair": 512}[a.task]
    return a
def predict(model, tokenizer, processor, path, prompt, args, seed):
    ids, pixels = encode(tokenizer, processor, path, prompt)
    new_ids = decode(model, ids, pixels, eos_id=tokenizer.eos_token_id,
                     max_tokens=args.max_tokens, method=args.method, alpha=args.alpha,
                     beta=args.beta, noise_step=args.noise_step, schedule=args.schedule,
                     selection=args.selection, seed=seed, blur_sigma=args.blur_sigma)
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip(), len(new_ids)
def benchmark(model, tokenizer, processor, args, rows, *, quiet=False):
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in {"out", "limit"}}
    settings.update(images=str(args.images.resolve()), model_commit=getattr(model.config, "_commit_hash", None),
                    system_prompt=SYSTEM, template="USER: <image>\n{question} ASSISTANT:",
                    data_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                    torch=str(torch.__version__), transformers=transformers.__version__,
                    dtype=str(model.dtype))
    config = json.dumps(settings, indent=2, sort_keys=True)
    db = sqlite3.connect(args.out / "progress.sqlite")
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, value TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, value TEXT)")
            db.execute("INSERT OR IGNORE INTO config VALUES (1, ?)", (config,))
            stored = json.loads(db.execute("SELECT value FROM config WHERE id=1").fetchone()[0])
            ignore = {"baseline": {"alpha", "beta", "noise_step", "schedule", "blur_sigma"},
                      "vcd": {"blur_sigma"}, "vcd_blur": {"noise_step", "schedule"}}[args.method]
            if {k: v for k, v in stored.items() if k not in ignore} != {k: v for k, v in settings.items() if k not in ignore}:
                raise ValueError("This output directory belongs to different settings. Choose a fresh --out.")
        write_file(args.out / "settings.json", config + "\n")
        selected = rows[:args.limit]
        output = []
        for i, row in enumerate(selected, 1):
            saved = db.execute("SELECT value FROM predictions WHERE id=?", (i,)).fetchone()
            if saved:
                record = json.loads(saved[0])
            else:
                key = f"{args.seed}/{args.task}/{args.variant}/{i}".encode()
                seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 1
                answer, length = predict(model, tokenizer, processor, args.images / row["image"],
                                         row["text"], args, seed)
                record = dict(row, answer=answer, generated_tokens=length, seed=seed)
                with db:
                    db.execute("INSERT OR IGNORE INTO predictions VALUES (?, ?)", (i, json.dumps(record)))
            output.append(record)
            if i == 1 or i % 25 == 0 or i == len(selected):
                print(f"{i}/{len(selected)}", flush=True)
    finally:
        db.close()
    suffix = "" if len(output) == len(rows) else f".first-{len(output)}"
    write_file(args.out / f"predictions{suffix}.jsonl", "".join(json.dumps(r) + "\n" for r in output))
    if args.task == "pope":
        metrics = pope_metrics(output)
        write_file(args.out / f"metrics{suffix}.json", json.dumps(metrics, indent=2) + "\n")
        if not quiet:
            print(json.dumps(metrics, indent=2))
    else:
        caps = [dict(image_id=r["image_id"], caption=r["answer"]) for r in output]
        write_file(args.out / f"captions{suffix}.json", json.dumps(caps, indent=2) + "\n")
def main():
    args = arguments()
    if args.task == "image":
        rows = []
        paths = [args.image]
    else:
        rows = examples(args.task, args.variant)
        paths = [args.images / r["image"] for r in rows[:args.limit]]
    missing = next((p for p in paths if not p.is_file()), None)
    if missing:
        raise SystemExit(f"Missing image: {missing}")
    model, tokenizer, processor = load_llava(args.model, args.revision, args.device)
    if args.task == "image":
        answer, _ = predict(model, tokenizer, processor, args.image,
                            args.prompt or CAPTION_PROMPT, args, args.seed)
        print(answer)
    else:
        benchmark(model, tokenizer, processor, args, rows)
if __name__ == "__main__":
    main()
