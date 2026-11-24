"""Score every results file: POPE accuracy/precision/recall/F1/yes-ratio and CHAIR_s/CHAIR_i/recall/length.

    python score.py            # prints a table and writes results/summary.json + summary.md

POPE answers are parsed with the same rule as PAI's pope_ans.py (a negation word -> "no", else "yes").
CHAIR uses PAI's chair.py (official CHAIR code from OPERA), with its evaluator cached in data/chair.pkl.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "PAI"))
DATA = Path(os.environ.get("PAI_DATA", HERE / "data"))  # chair_ann/ + chair.pkl cache (get_data.sh)
RESULTS = Path(os.environ.get("PAI_RESULTS", HERE / "results" / "predictions"))
NEG_WORDS = ["No", "not", "no", "NO"]


def is_yes(text: str) -> int:
    words = text.replace(".", "").replace(",", "").split(" ")
    return 0 if any(w in NEG_WORDS for w in words) or any(w.endswith("n't") for w in words) else 1


def pope_metrics(rows):
    tp = fp = tn = fn = 0
    for r in rows:
        p, l = is_yes(r["ans"]), int(r["label"] == "yes")
        tp += p and l
        fp += p and not l
        tn += (not p) and (not l)
        fn += (not p) and l
    n = len(rows)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": n, "accuracy": (tp + tn) / n, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "yes_ratio": (tp + fp) / n}


def chair_metrics(path: Path, rows):
    import chair as chair_mod  # PAI/chair.py (needs nltk data)
    cache = DATA / "chair.pkl"
    if cache.exists():
        evaluator = pickle.load(open(cache, "rb"))
    else:
        evaluator = chair_mod.CHAIR(str(DATA / "chair_ann"))
        pickle.dump(evaluator, open(cache, "wb"))
    out = evaluator.compute_chair(str(path), "image_id", "caption")
    m = out["overall_metrics"]
    words = [len(r["caption"].split()) for r in rows]
    return {"n": len(rows), "CHAIRs": m["CHAIRs"], "CHAIRi": m["CHAIRi"], "recall": m["Recall"],
            "avg_words": sum(words) / len(words)}


def main() -> None:
    summary = {}
    for path in sorted(RESULTS.glob("*_beam*.jsonl")):  # current runs (older, pre-team files are in old_*/)
        rows = [json.loads(l) for l in open(path) if l.strip()]
        if not rows:
            continue
        summary[path.stem] = pope_metrics(rows) if "_pope_" in path.stem else chair_metrics(path, rows)
    out_dir = HERE / "results"
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["| run | n | metrics |", "|---|---|---|"]
    for k, v in summary.items():
        if "accuracy" in v:
            s = f"acc {v['accuracy']*100:.1f}, prec {v['precision']*100:.1f}, rec {v['recall']*100:.1f}, F1 {v['f1']*100:.1f}, FPR {v['fpr']*100:.1f}, yes {v['yes_ratio']*100:.1f}%"
        else:
            s = f"CHAIR_s {v['CHAIRs']*100:.1f}, CHAIR_i {v['CHAIRi']*100:.1f}, recall {v['recall']*100:.1f}, words {v['avg_words']:.0f}"
        lines.append(f"| {k} | {v['n']} | {s} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
