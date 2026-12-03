import csv
import json
from pathlib import Path
import tempfile
DATA = Path(__file__).resolve().parent / "data"
VARIANTS = ("random", "popular", "adversarial")
CAPTION_PROMPT = "Please describe this image in detail."
def examples(task, variant=None):
    if task == "chair":
        with (DATA / "chair_50_ids.csv").open(newline="") as f:
            return [dict(image_id=int(r["image_id"]), image=r["image"], text=CAPTION_PROMPT)
                    for r in csv.DictReader(f)]
    with (DATA / f"pope_{variant}_500.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    for row in rows:
        row["variant"] = variant
        row["image_id"] = int(Path(row["image"]).stem.split("_")[-1])
    return rows
def pope_metrics(rows):
    pairs = []
    for row in rows:
        words = row["answer"].split(".", 1)[0].replace(",", "").split(" ")
        predicted_yes = not any(w in {"No", "no", "not"} for w in words)
        pairs.append((row["label"] == "yes", predicted_yes))
    tp, tn = pairs.count((True, True)), pairs.count((False, False))
    fp, fn = pairs.count((False, True)), pairs.count((True, False))
    def ratio(a, b):
        return a / b if b else None
    return dict(n=len(rows), tp=tp, tn=tn, fp=fp, fn=fn,
                accuracy=ratio(tp + tn, len(rows)), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                fpr=ratio(fp, fp + tn), yes_ratio=ratio(tp + fp, len(rows)))
def write_file(path, text):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent,
                                     delete=False) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)
