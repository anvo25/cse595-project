import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from benchmarks import VARIANTS, examples, pope_metrics
from chair_eval import ChairReference
from llava import MODEL_ID, MODEL_REVISION, load_llava
from report_tables import DECODINGS, POPE, write_report
def _records(source):
    if not isinstance(source, (str, Path)):
        return list(source)
    path = Path(source)
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()] if path.suffix == ".jsonl" else json.load(f)
def _match(source, expected, key):
    indexed = {}
    for row in _records(source):
        ident = row[key]
        if ident in indexed:
            raise ValueError(f"Duplicate {key}: {ident}")
        indexed[ident] = row
    ids = {r[key] for r in expected}
    if set(indexed) != ids:
        raise ValueError(f"{key} mismatch: {len(ids - indexed.keys())} missing, {len(indexed.keys() - ids)} extra")
    matched = []
    for truth in expected:
        row = indexed[truth[key]]
        for name in ("image_id", "image", "variant", "label", "text"):
            if name in row and name in truth and row[name] != truth[name]:
                raise ValueError(f"Unexpected {name} for {key}={truth[key]}")
        answer = row.get("answer", row.get("caption"))
        if not isinstance(answer, str):
            raise ValueError(f"Missing answer/caption text for {key}={truth[key]}")
        matched.append(dict(truth, answer=answer))
    return matched
def evaluate_pope(predictions, variant):
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    raw = _records(predictions)
    if any(r.get("variant") != variant for r in raw):
        raise ValueError("POPE rows must carry the requested variant and question_id.")
    return pope_metrics(_match(raw, examples("pope", variant), "question_id"))
def evaluate_chair(predictions, annotations=None, *, chair_repo="vendor/Hallucination", reference=None):
    rows = _match(predictions, examples("chair"), "image_id")
    if reference is None:
        if annotations is None:
            raise ValueError("Pass the COCO annotations directory or a prepared ChairReference.")
        reference = ChairReference(annotations, [r["image_id"] for r in rows], chair_repo)
    return reference.score(rows)
def _mean_scores(blocks):
    values = {}
    for key in POPE:
        column = [block[key] for block in blocks]
        values[key] = mean(column) if None not in column else None
    return values
def _run_folder(root, selection, method, name, score_only):
    target = root / selection / f"{method}-{name}"
    old = root / f"{method}-{name}"
    if score_only and not target.exists() and old.is_dir():
        return old
    return target
def _run_settings(task, variant, method, selection, folder, images, model, revision, device, seed, schedule, alpha, beta,
                  blur_sigma=5.0):
    return argparse.Namespace(task=task, image=None, prompt=None, images=Path(images), variant=variant,
                              out=folder, limit=None, method=method, selection=selection, alpha=alpha,
                              beta=beta, noise_step=999 if task == "pope" else 500, schedule=schedule,
                              seed=seed, model=model, revision=revision, device=device,
                              max_tokens=10 if task == "pope" else 512, blur_sigma=blur_sigma)
def _load_settings(folder, expected, task, variant, method, selection):
    config = json.loads((folder / "settings.json").read_text())
    expected_config = dict(task=task, variant=variant, method=method, selection=selection,
                           max_tokens=10 if task == "pope" else 512,
                           data_sha256=hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest())
    for k, v in expected_config.items():
        if config.get(k) != v:
            raise ValueError(f"{folder}: expected {k}={v!r}; found {config.get(k)!r}")
    return config
def _control(config):
    keys = ("model", "revision", "model_commit", "dtype", "device", "torch", "transformers",
            "system_prompt", "template", "seed")
    return {k: config[k] for k in keys}
def evaluate_baseline(images=None, annotations=None, **options):
    return evaluate_all(images, annotations, method="baseline", **options)
def evaluate_vcd(images=None, annotations=None, **options):
    return evaluate_all(images, annotations, method="vcd", **options)
def evaluate_vcd_blur(images=None, annotations=None, **options):
    return evaluate_all(images, annotations, method="vcd_blur", **options)
METHOD_SETS = {"all": ("baseline", "vcd", "vcd_blur"), "both": ("baseline", "vcd")}
def evaluate_all(images=None, annotations=None, *, output="runs/evaluation", decodings=("beam5",),
                 tasks=("pope", "chair"), score_only=False, chair_repo="vendor/Hallucination",
                 model=MODEL_ID, revision=None, device=None, seed=42, schedule="released", alpha=1., beta=.1,
                 method="all", blur_sigma=5.0):
    if method not in ("all", "both", "baseline", "vcd", "vcd_blur"):
        raise ValueError("method must be 'all', 'both', 'baseline', 'vcd' or 'vcd_blur'")
    methods = METHOD_SETS.get(method, (method,))
    if not decodings or not tasks or set(tasks) - {"pope", "chair"} or set(decodings) - DECODINGS.keys():
        raise ValueError("Choose at least one valid task and decoding mode.")
    if len(set(decodings)) != len(decodings) or len(set(tasks)) != len(tasks):
        raise ValueError("Repeated tasks or decoding modes would duplicate results.")
    root = Path(output)
    groups = [(task, v, examples(task, v)) for task in tasks
              for v in (VARIANTS if task == "pope" else (None,))]
    reference = None
    if "chair" in tasks:
        if annotations is None:
            raise ValueError("CHAIR evaluation requires --annotations with COCO 2014 validation annotations.")
        reference = ChairReference(annotations, [r["image_id"] for r in examples("chair")], chair_repo)
    if not score_only:
        import torch
        from run import benchmark
        if images is None:
            raise ValueError("Pass --images for generating predictions.")
        for name in {r["image"] for _, _, rows in groups for r in rows}:
            if not (Path(images) / name).is_file():
                raise FileNotFoundError(Path(images) / name)
        revision = revision or (MODEL_REVISION if model == MODEL_ID else "main")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        engine = load_llava(model, revision, device)
    result = dict(schema=1, model_label="", methods=list(methods), settings={}, subset="subset50_500_v1")
    if reference is not None:
        result["chair_reference"] = reference.provenance
    common = None
    vcd_options = {}
    for selection in decodings:
        pope_blocks = []
        for task, variant, expected in groups:
            group = {"group": variant or "captions", "selection": selection, "n": len(expected)}
            for current_method in methods:
                folder_method = "vcd-released" if current_method == "vcd" and schedule == "released" else current_method
                if current_method == "vcd_blur":
                    folder_method = "vcd-blur"
                folder = _run_folder(root, selection, folder_method, variant or "chair", score_only)
                if not score_only:
                    args = _run_settings(task, variant, current_method, selection, folder, images, model, revision,
                                         device, seed, schedule, alpha, beta, blur_sigma)
                    print(f"\n{DECODINGS[selection]} · {variant or 'CHAIR'} · {current_method}", flush=True)
                    benchmark(*engine, args, expected, quiet=True)
                config = _load_settings(folder, expected, task, variant, current_method, selection)
                controls = _control(config)
                if common is None:
                    common = controls
                    result["model_label"] = "LLaVA-1.5-7B" if config["model"] == MODEL_ID else Path(config["model"]).name
                if controls != common:
                    raise ValueError(f"Incompatible comparison in {folder}: check model, template, precision and seed.")
                if current_method != "baseline":
                    keys = ("alpha", "beta", "schedule", "noise_step") if current_method == "vcd" else ("alpha", "beta", "blur_sigma")
                    options = {k: config[k] for k in keys}
                    if options != vcd_options.setdefault((task, current_method), options):
                        raise ValueError(f"Inconsistent VCD settings for {task} in {folder}.")
                result["settings"][f"{selection}/{variant or task}/{current_method}"] = config
                predictions = folder / "predictions.jsonl"
                group[current_method] = (evaluate_pope(predictions, variant) if task == "pope"
                                         else evaluate_chair(predictions, reference=reference))
            result.setdefault(task, []).append(group)
            if task == "pope":
                pope_blocks.append(group)
        if pope_blocks:
            avg = {m: _mean_scores([g[m] for g in pope_blocks]) for m in methods}
            result["pope"].append(dict(group="average", selection=selection, n=sum(g["n"] for g in pope_blocks), **avg))
    suffix = ("" if method == "all" else "-" + method) + ("-paper" if schedule == "paper" and "vcd" in methods else "")
    report = root / ("report-" + "-".join(tasks) + "-" + "-".join(decodings) + suffix)
    write_report(result, report)
    print(f"\nReport: {report / 'comparison.html'}")
    return result
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", help="directory containing the val2014 JPEGs")
    p.add_argument("--annotations", help="directory containing captions_val2014.json and instances_val2014.json")
    p.add_argument("--chair-repo", default="vendor/Hallucination", help="original LisaAnne/Hallucination checkout")
    p.add_argument("--output", default="runs/evaluation", help="predictions and comparison report directory")
    p.add_argument("--tasks", nargs="+", choices=["pope", "chair"], default=["pope", "chair"])
    p.add_argument("--decodings", nargs="+", choices=tuple(DECODINGS), default=["beam5"])
    p.add_argument("--score-only", action="store_true", help="score full saved predictions without loading LLaVA")
    p.add_argument("--method", choices=["all", "both", "baseline", "vcd", "vcd_blur"], default="all",
                   help="all = baseline, VCD and VCD + blur; both = baseline and VCD")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--revision")
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--schedule", choices=["paper", "released"], default="released")
    p.add_argument("--alpha", type=float, default=1.)
    p.add_argument("--beta", type=float, default=.1)
    p.add_argument("--blur-sigma", type=float, default=5.0, help="Gaussian blur sigma in pixels for VCD + blur")
    evaluate_all(**vars(p.parse_args()))
