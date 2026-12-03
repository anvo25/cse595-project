import hashlib
import json
import math
import unittest
from unittest.mock import patch
import torch
from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration
from benchmarks import DATA, VARIANTS, examples, pope_metrics
from vcd import blur_image, contrast_logits, decode, distort_image
def tiny_llava():
    vision = CLIPVisionConfig(image_size=8, patch_size=4, hidden_size=16,
                              intermediate_size=32, num_hidden_layers=2, num_attention_heads=2)
    text = LlamaConfig(vocab_size=48, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                       num_attention_heads=2, num_key_value_heads=2, pad_token_id=0)
    cfg = LlavaConfig(vision_config=vision.to_dict(), text_config=text.to_dict(),
                      image_token_index=47, pad_token_id=0)
    torch.manual_seed(17)
    return LlavaForConditionalGeneration(cfg).eval()
class MathTests(unittest.TestCase):
    def test_mask_uses_clean_probabilities(self):
        clean = torch.tensor([2., 1., -4.])
        noisy = torch.tensor([1., 3., -20.])
        result = contrast_logits(clean, noisy)
        torch.testing.assert_close(result, torch.tensor([3., -1., -torch.inf]))
        torch.testing.assert_close(contrast_logits(clean, noisy, 0, 0), clean)
        torch.testing.assert_close(contrast_logits(clean, clean, 4, 0), clean)
    def test_distortion_matches_closed_form(self):
        x = torch.ones(1, 3, 8, 8)
        for schedule, step in [("released", 999), ("paper", 0), ("paper", 500)]:
            retention = .9 ** step
            if schedule == "released":
                rates = [1e-5 + (.005 - 1e-5) / (1 + math.exp(-(-6 + 12*i/999))) for i in range(1000)]
                retention = math.prod(1-r for r in rates)
            def rng():
                return torch.Generator().manual_seed(28)
            expected = math.sqrt(retention)*x + math.sqrt(1-retention)*torch.randn(x.shape, generator=rng())
            torch.testing.assert_close(distort_image(x, step, rng(), schedule), expected)
class BlurTests(unittest.TestCase):
    def test_blur_is_deterministic_and_keeps_constant_images(self):
        x = torch.randn(1, 3, 16, 16)
        torch.testing.assert_close(blur_image(x, 1.5), blur_image(x, 1.5))
        flat = torch.full((1, 3, 16, 16), -0.7)
        torch.testing.assert_close(blur_image(flat, 2.0), flat)
        self.assertEqual(blur_image(x, 1.5).shape, x.shape)
    def test_blur_matches_explicit_2d_gaussian(self):
        x = torch.randn(1, 3, 12, 12)
        sigma, radius = 1.0, 3
        d = torch.arange(-radius, radius + 1, dtype=torch.float32)
        g = torch.exp(-d ** 2 / (2 * sigma ** 2))
        k2 = torch.outer(g, g) / g.sum() ** 2
        padded = torch.nn.functional.pad(x, (radius,) * 4, mode="reflect")
        expected = torch.nn.functional.conv2d(padded, k2.expand(3, 1, -1, -1), groups=3)
        torch.testing.assert_close(blur_image(x, sigma), expected)
    def test_blur_commutes_with_clip_normalization(self):
        raw = torch.rand(1, 3, 16, 16)
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        torch.testing.assert_close(blur_image((raw - mean) / std, 2.0), (blur_image(raw, 2.0) - mean) / std)
    def test_blur_removes_fine_detail(self):
        checker = (torch.arange(16).view(1, -1) + torch.arange(16).view(-1, 1)) % 2 * 2. - 1
        x = checker.expand(1, 3, 16, 16)
        self.assertLess(blur_image(x, 2.0).abs().max().item(), 0.01)
        with self.assertRaises(ValueError):
            blur_image(x, 0)
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = tiny_llava()
        cls.ids = torch.tensor([[1, 47, 3, 4]])
        cls.pixels = torch.randn(1, 3, 8, 8)
    @torch.inference_mode()
    def test_cached_vcd_matches_full_prefix(self):
        seed = 7
        noise_rng = torch.Generator().manual_seed(seed ^ 0x5DEECE66D)
        noisy = distort_image(self.pixels, 999, noise_rng)
        rng = torch.Generator().manual_seed(seed)
        expected = []
        distributions = []
        for _ in range(5):
            ids = torch.tensor([self.ids[0].tolist() + expected])
            prefill = dict(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            clean = self.model(pixel_values=self.pixels, **prefill).logits[0, -1]
            other = self.model(pixel_values=noisy, **prefill).logits[0, -1]
            scores = (2 * clean - other).masked_fill(clean.softmax(-1) < .1 * clean.softmax(-1).max(), -torch.inf)
            distributions.append((clean, other))
            expected.append(torch.multinomial(scores.softmax(-1), 1, generator=rng).item())
        with patch("vcd.contrast_logits", wraps=contrast_logits) as observed:
            actual = decode(self.model, self.ids, self.pixels, eos_id=-1, max_tokens=5,
                            seed=seed, noise_step=999)
        self.assertEqual(actual, expected)
        self.assertEqual(len(observed.call_args_list), len(distributions))
        for call, (clean, noisy) in zip(observed.call_args_list, distributions):
            torch.testing.assert_close(call.args[0], clean, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(call.args[1], noisy, atol=1e-6, rtol=1e-5)
        self.assertFalse(torch.allclose(*distributions[0]))
    @torch.inference_mode()
    def test_vcd_blur_contrasts_with_blurred_copy(self):
        blurred = blur_image(self.pixels, 1.0)
        expected = []
        for _ in range(5):
            ids = torch.tensor([self.ids[0].tolist() + expected])
            prefill = dict(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            clean = self.model(pixel_values=self.pixels, **prefill).logits[0, -1]
            other = self.model(pixel_values=blurred, **prefill).logits[0, -1]
            expected.append(contrast_logits(clean, other).argmax().item())
        actual = decode(self.model, self.ids, self.pixels, eos_id=-1, max_tokens=5, method="vcd_blur",
                        selection="greedy", blur_sigma=1.0)
        self.assertEqual(actual, expected)
        self.assertEqual(actual, decode(self.model, self.ids, self.pixels, eos_id=-1, max_tokens=5,
                                        method="vcd_blur", selection="greedy", blur_sigma=1.0, seed=99))
    def test_baseline_equivalence_and_stop(self):
        kwargs = dict(eos_id=-1, max_tokens=4, seed=35)
        base = decode(self.model, self.ids, self.pixels, method="baseline", **kwargs)
        self.assertEqual(base, decode(self.model, self.ids, self.pixels, alpha=0, beta=0, **kwargs))
        stopped = decode(self.model, self.ids, self.pixels, method="baseline", eos_id=base[0],
                         max_tokens=4, seed=35)
        self.assertEqual(stopped, [])
    @torch.inference_mode()
    def test_five_beams_match_hf_with_full_prefix_contrast(self):
        model = tiny_llava()
        head = model.language_model.lm_head
        head.bias = torch.nn.Parameter(torch.zeros(head.out_features))
        head.bias[model.config.image_token_index] = -10000
        head.bias[0] = -10000
        seed, alpha, beta = 7, 4., .9
        rng = torch.Generator().manual_seed(seed ^ 0x5DEECE66D)
        distorted_images = {"vcd": distort_image(self.pixels, 500, rng), "vcd_blur": blur_image(self.pixels, 1.0)}
        def full_prefix_contrast(prefix, scores):
            noisy = distorted_images[method]
            count = len(prefix)
            batch = prefix.repeat(2, 1)
            pixels = torch.cat((self.pixels.expand(count, -1, -1, -1), noisy.expand(count, -1, -1, -1)))
            states = model(input_ids=batch, pixel_values=pixels, attention_mask=torch.ones_like(batch),
                                use_cache=False).logits[:, -1]
            clean, distorted = states.chunk(2)
            return contrast_logits(clean, distorted, alpha, beta).log_softmax(-1)
        for method in ("baseline", "vcd", "vcd_blur"):
            options = dict(eos_token_id=2, pad_token_id=0, max_new_tokens=8, num_beams=5, do_sample=False)
            processors = [full_prefix_contrast] if method != "baseline" else []
            ref = model.generate(input_ids=self.ids, pixel_values=self.pixels,
                                 attention_mask=torch.ones_like(self.ids), logits_processor=processors, **options)
            expected = ref[0, self.ids.size(1):].tolist()
            if 2 in expected:
                expected = expected[:expected.index(2)]
            actual = decode(model, self.ids, self.pixels, eos_id=2, max_tokens=8, method=method,
                            selection="beam5", seed=seed, alpha=alpha, beta=beta, blur_sigma=1.0)
            self.assertEqual(actual, expected)
class SubsetTests(unittest.TestCase):
    def test_shared_subsets(self):
        raw = (DATA / "subset_manifest.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "4908ea96eaf65d28911df5a399f0abb57f2f279c1ccef42cddc75866783ebbdc")
        manifest = json.loads(raw)
        chair = examples("chair")
        self.assertEqual([r["image_id"] for r in chair], [r["image_id"] for r in manifest["chair"]])
        self.assertEqual(len(chair), 50)
        pope_ids = set()
        for v in VARIANTS:
            rows = examples("pope", v)
            keys = ("question_id", "image", "text", "label")
            self.assertEqual([{k: r[k] for k in keys} for r in rows], manifest["pope"][v])
            self.assertEqual(len(rows), 500)
            self.assertEqual(sum(r["label"] == "yes" for r in rows), 250)
            pope_ids.update(r["image_id"] for r in rows)
        self.assertEqual(len(pope_ids), 84)
        self.assertTrue(pope_ids.isdisjoint(r["image_id"] for r in chair))
    def test_pope_scoring(self):
        rows = [dict(label=a, answer=b) for a, b in
                [("yes", "Yes."), ("no", "No, thanks."), ("no", "Yes"), ("yes", "It is not there.")]]
        m = pope_metrics(rows)
        for name in ("accuracy", "precision", "recall", "f1", "fpr", "yes_ratio"):
            self.assertEqual(m[name], .5)
if __name__ == "__main__":
    unittest.main()
