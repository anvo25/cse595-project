import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
def _original_class(repo):
    from lib2to3.refactor import RefactoringTool
    import nltk
    nltk.word_tokenize("Check the tokenizer.")
    source_path = repo / "utils/chair.py"
    synonyms = repo / "data/synonyms.txt"
    if not source_path.is_file() or not synonyms.is_file():
        raise FileNotFoundError(f"Expected utils/chair.py and data/synonyms.txt in {repo}. See README setup.")
    source = source_path.read_text().expandtabs()
    source = source.replace("from misc import *", "import os")
    source = source.replace("from pattern.en import singularize", "from textblob.en.inflect import singularize")
    source = source.replace("nltk.wordnet.WordNetLemmatizer()", "None")
    source = source.replace("open('data/synonyms.txt').readlines()", "SYNONYM_LINES")
    source = source.replace("json.load(open(cap_file))", "json.loads(Path(cap_file).read_text())")
    tool = RefactoringTool(["lib2to3.fixes.fix_print", "lib2to3.fixes.fix_dict",
                            "lib2to3.fixes.fix_xrange"])
    module = {"__name__": "original_chair", "SYNONYM_LINES": synonyms.read_text().splitlines(), "Path": Path}
    code = str(tool.refactor_string(source + "\n", str(source_path)))
    exec(compile(code, str(source_path), "exec"), module)
    provenance = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source_path, synonyms)}
    provenance.update(tokenizer=f"nltk {nltk.__version__}", singularizer=f"textblob {version('textblob')}")
    return module["CHAIR"], provenance
class ChairReference:
    def __init__(self, annotations, image_ids, repo="vendor/Hallucination"):
        root = Path(annotations)
        instance_path = root / "instances_val2014.json"
        caption_path = root / "captions_val2014.json"
        for path in (instance_path, caption_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing COCO 2014 annotation file: {path}")
        chair_class, self.provenance = _original_class(Path(repo))
        ids = set(image_ids)
        self.evaluator = chair_class(ids, str(root))
        truth = {i: set() for i in ids}
        instances = json.loads(instance_path.read_bytes())
        if not ids.issubset(i["id"] for i in instances["images"]):
            raise ValueError("Some selected image IDs are missing from the COCO instance file.")
        categories = {c["id"]: c["name"] for c in instances["categories"]}
        for ann in instances["annotations"]:
            if ann["image_id"] in ids:
                name = categories[ann["category_id"]]
                truth[ann["image_id"]].add(self.evaluator.inverse_synonym_dict[name])
        del instances
        references = json.loads(caption_path.read_bytes())
        found = set()
        for ann in references["annotations"]:
            image_id = ann["image_id"]
            if image_id in ids:
                found.add(image_id)
                _, nouns, _, _ = self.evaluator.caption_to_words(ann["caption"])
                truth[image_id].update(nouns)
        if found != ids:
            raise ValueError(f"Missing human reference captions for {sorted(ids - found)}")
        self.evaluator.imid_to_objects = truth
    def score(self, rows):
        other = dict.fromkeys(("Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "CIDEr", "SPICE", "ROUGE_L"))
        captions = {r["image_id"]: dict(other, image_id=r["image_id"], caption=r["answer"]) for r in rows}
        if len(captions) != len(rows) or set(captions) != set(self.evaluator.imid_to_objects):
            raise ValueError("Caption image IDs must match the reference set exactly, once each.")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "captions.json"
            path.write_text(json.dumps({"overall": other, "imgToEval": captions}))
            try:
                result = self.evaluator.compute_chair(str(path))
            except ZeroDivisionError:
                if any(self.evaluator.caption_to_words(r["answer"])[1] for r in rows):
                    raise
                result = {"overall_metrics": {"CHAIRs": 0.0, "CHAIRi": None}, "sentences": [
                    {"image_id": i, "mscoco_gt_words": sorted(gt), "mscoco_generated_words": []}
                    for i, gt in self.evaluator.imid_to_objects.items()]}
        recovered = total = 0
        for sentence in result["sentences"]:
            truth = set(sentence["mscoco_gt_words"])
            recovered += len(truth.intersection(sentence["mscoco_generated_words"]))
            total += len(truth)
        metrics = result["overall_metrics"]
        return {"chair_s": metrics["CHAIRs"], "chair_i": metrics["CHAIRi"],
                "recall": recovered / total if total else None,
                "words": sum(len(r["answer"].split()) for r in rows) / len(rows)}
