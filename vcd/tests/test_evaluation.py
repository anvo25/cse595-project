import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from benchmarks import examples
from evaluate import evaluate_all, evaluate_baseline, evaluate_chair, evaluate_pope, evaluate_vcd, evaluate_vcd_blur
from report_tables import cell
CHAIR_REPO = Path(os.environ.get("CHAIR_REPO", "vendor/Hallucination"))
class EvaluationTests(unittest.TestCase):
    def test_pope_join_requires_full_matching_variant(self):
        rows = [dict(r, answer=r["label"]) for r in examples("pope", "random")]
        self.assertEqual(evaluate_pope(reversed(rows), "random")["f1"], 1.0)
        for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], variant="popular"), *rows[1:]],
                    [dict(rows[0], image_id=-1), *rows[1:]]):
            with self.assertRaises(ValueError):
                evaluate_pope(bad, "random")
    def test_deltas_use_metric_direction_and_units(self):
        self.assertEqual(cell("fpr", .086, .108, True, False), ("8.6", " (-2.2)", "improved"))
        self.assertEqual(cell("recall", .086, .108, True, False)[2], "worse")
        self.assertEqual(cell("words", 78, 80, True, False), ("78.0", " (-2.0)", ""))
        self.assertEqual(cell("precision", None, None, True, False)[0], "—")
    @unittest.skipUnless((CHAIR_REPO / "utils/chair.py").exists(), "stage the original CHAIR scorer to test it")
    def test_paired_report_on_fixed_ids_and_known_answers(self):
        import torch
        from types import SimpleNamespace
        images = examples("chair")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "evaluation"
            for r in images + examples("pope", "random"):
                (root / r["image"]).touch()
            instances = {"images": [{"id": r["image_id"]} for r in images],
                         "categories": [{"id": 18, "name": "dog"}],
                         "annotations": [dict(image_id=r["image_id"], category_id=18) for r in images]}
            references = {"annotations": [dict(image_id=r["image_id"], caption="A fire hydrant.") for r in images]}
            (root / "instances_val2014.json").write_text(json.dumps(instances))
            (root / "captions_val2014.json").write_text(json.dumps(references))
            def fixture_answer(model, tokenizer, processor, image, prompt, args, seed):
                if args.task == "pope":
                    return ("Yes." if args.method == "baseline" or args.variant == "random" else "No."), 1
                if args.method == "vcd_blur":
                    return "A puppy and a cat.", 5
                caption = "Puppies and cats and cats." if args.method == "baseline" else "A puppy and a fire hydrant."
                return caption, len(caption.split())
            engine = (SimpleNamespace(config=SimpleNamespace(), dtype=torch.float32), None, None)
            common = dict(output=output, chair_repo=CHAIR_REPO, device="cpu", model="fixture")
            with patch("evaluate.load_llava", return_value=engine), patch("run.predict", side_effect=fixture_answer), redirect_stdout(io.StringIO()):
                single = evaluate_baseline(root, root, **common)
                self.assertEqual(single["methods"], ["baseline"])
                single = evaluate_vcd(root, root, **common)
                self.assertEqual(single["methods"], ["vcd"])
                single = evaluate_vcd_blur(root, root, **common)
                self.assertEqual(single["methods"], ["vcd_blur"])
            with patch("evaluate.load_llava", side_effect=AssertionError("score-only loaded a model")), redirect_stdout(io.StringIO()):
                paired = evaluate_all(annotations=root, score_only=True, **common)
            self.assertEqual(len(paired["pope"]), 4)
            self.assertEqual(len(paired["chair"]), 1)
            for group in paired["chair"]:
                self.assertEqual(group["n"], 50)
                self.assertEqual(group["baseline"], dict(chair_s=1, chair_i=2/3, recall=.5, words=5))
                self.assertEqual(group["vcd"], dict(chair_s=0, chair_i=0, recall=1, words=6))
                self.assertEqual(group["vcd_blur"], dict(chair_s=1, chair_i=1/2, recall=1/2, words=5))
            for avg in (paired["pope"][3],):
                self.assertEqual((avg["group"], avg["n"]), ("average", 1500))
                self.assertAlmostEqual(avg["vcd"]["f1"], (2/3)/3)
            report = output / "report-pope-chair-beam5"
            self.assertEqual(json.loads((report / "comparison.json").read_text()), paired)
            html = (report / "comparison.html").read_text()
            self.assertEqual(html.count(" + VCD (Δ)"), 5)
            self.assertEqual(html.count(" + VCD + blur (Δ)"), 5)
            self.assertIn('class="improved"> (-66.7)', html)
            self.assertIn('class="improved"> (-16.7)', html)
            self.assertEqual(paired["methods"], ["baseline", "vcd", "vcd_blur"])
            with patch("evaluate.load_llava", side_effect=AssertionError), redirect_stdout(io.StringIO()):
                two = evaluate_all(annotations=root, score_only=True, method="both", **common)
            self.assertEqual(two["methods"], ["baseline", "vcd"])
            self.assertTrue((output / "report-pope-chair-beam5-both" / "comparison.html").exists())
            empty = [dict(image_id=r["image_id"], caption="") for r in images]
            self.assertEqual(evaluate_chair(empty, root, chair_repo=CHAIR_REPO),
                             dict(chair_s=0, chair_i=None, recall=0, words=0))
            with self.assertRaises(ValueError):
                evaluate_chair(empty[1:], root, chair_repo=CHAIR_REPO)
