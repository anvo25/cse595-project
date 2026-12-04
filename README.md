# CSE595 project: reducing hallucination in LLaVA-1.5-7B

- `opera/`: OPERA (Om). Details and the notebook are in [opera/README.md](opera/README.md).
- `pai/`: PAI (An). Details and code are in [pai/README.md](pai/README.md).
- `vcd/`: VCD (Moses). Details and code are in [vcd/README.md](vcd/README.md).

## OPERA vs. PAI vs. VCD

All three methods run on the same shared subset (`pai/subset/`, copied unchanged to `vcd/data/`). CHAIR uses the first 50 COCO 2014 val images by ID, with the prompt "Please describe this image in detail." and up to 512 new tokens. POPE uses the first 500 questions of each variant, with up to 10 new tokens. All use LLaVA-1.5-7B with deterministic 5-beam decoding.

Each method ran in its own codebase: OPERA's LLaVA code (Transformers 4.29.2), PAI's LLaVA code, and `llava-hf/llava-1.5-7b-hf` (Transformers 4.40.2) for VCD. So the three baselines differ (CHAIRs 62.0, 64.0 and 54.0), and each method is compared with **its own** baseline. OPERA and PAI score CHAIR with OPERA's `chair.py`; VCD uses the scorer from the original CHAIR repository.

Each method has the original and our extension:

- **OPERA extension (Om):** normalizes the image-attention reward across candidates and fades it out smoothly over the answer.
- **PAI extension (An):** also applies the attention boost on the first generated token, which the original code skips (for POPE that token is the Yes/No answer).
- **VCD extension (Moses):** contrasts the clean image with a Gaussian-blurred copy instead of a noisy one.

Each method row shows the score, with the change from that team's baseline in parentheses.

| Team | Method | CHAIRs ↓ | CHAIRi ↓ | CHAIR recall ↑ | POPE F1 random ↑ | POPE F1 popular ↑ | POPE F1 adversarial ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| OPERA (Om) | baseline | 62.0 | 17.6 | 76.7 | 86.9 | 85.8 | 80.9 |
| | original | **46.0** (−16.0) | **12.6** (−5.0) | 81.8 (+5.1) | 88.0 (+1.1) | 87.3 (**+1.5**) | 82.1 (**+1.1**) |
| | extension (normalized) | 56.0 (−6.0) | 13.4 (−4.2) | 77.3 (+0.6) | 86.4 (−0.5) | 85.9 (+0.1) | 81.1 (+0.2) |
| PAI (An) | baseline | 64.0 | 17.1 | 77.3 | 86.3 | 85.4 | 80.5 |
| | original | 54.0 (−10.0) | 15.4 (−1.7) | 81.8 (+4.5) | 87.2 (+0.9) | 85.9 (+0.5) | 80.7 (+0.2) |
| | extension (first-token fix) | 50.0 (−14.0) | 14.2 (−2.9) | 77.3 (0.0) | 87.3 (+1.0) | 86.6 (+1.2) | 81.1 (+0.6) |
| VCD (Moses) | baseline | 54.0 | 14.7 | 79.2 | 87.1 | 86.9 | 81.1 |
| | original (noise) | 52.0 (−2.0) | 14.0 (−0.7) | 83.2 (+4.0) | 85.7 (−1.4) | 85.2 (−1.7) | 80.1 (−0.9) |
| | extension (blur) | 66.0 (+12.0) | 18.9 (+4.2) | 84.4 (**+5.2**) | 85.2 (−1.8) | 85.5 (−1.3) | 80.7 (−0.3) |

CHAIRs is the share of captions with at least one invented object, and CHAIRi is the share of object mentions that are invented. Recall is the share of real objects that the captions mention. Bold marks the largest improvement in each column.

What we see:

1. **The OPERA original helps the most.** It has the largest drop in invented objects, recall goes up too, and it is the only method that improves POPE F1 by more than 1 point on every variant. It is also the slowest: about 44 s per caption, compared with 7 s for plain beam search (A40).
2. **The PAI extension beats the PAI original** on CHAIRs (−14 vs. −10), CHAIRi and every POPE variant, and is a close second to OPERA on captions. The PAI original keeps the recall gain (+4.5) that the extension loses.
3. **VCD barely helps captions and hurts POPE.** It lowers CHAIRs by only 2 points, and POPE F1 drops on every variant because the model says "yes" more often (false-positive rate on random goes from 10.0% to 18.4%). The blur extension mentions the most real objects but invents more too (CHAIRs +12).
4. **Only one of the three extensions beats its original** (PAI). The OPERA and VCD extensions are worse than their originals on captions.
5. **The differences are small compared with the noise.** With 50 images, one image moves CHAIRs by 2 points. OPERA's paired bootstrap intervals for POPE F1 include zero in 5 of 6 comparisons.

This is a fixed convenience subset, not the full benchmarks.

Sources: OPERA numbers are from the saved outputs of `opera/OPERA.ipynb`. PAI numbers are from `pai/results/summary.md` (`pai` = original, `paifix` = extension, see `pai/README.md`). VCD numbers are from `vcd/results/comparison.json` (`vcd` = original, `vcd_blur` = extension).
