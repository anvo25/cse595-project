# CSE595 project: reducing hallucination in LLaVA-1.5-7B

- `opera/`: OPERA (Om). Details and the notebook are in [opera/README.md](opera/README.md).
- `pai/`: PAI (An). Details and code are in [pai/README.md](pai/README.md).

## OPERA vs. PAI

Both methods run on the same shared subset (`pai/subset/`). CHAIR uses the first 50 COCO 2014 val images by ID, with the prompt "Please describe this image in detail." and up to 512 new tokens. POPE uses the first 500 questions of each variant, with up to 10 new tokens. Both use LLaVA-1.5-7B, deterministic 5-beam decoding and the same CHAIR scoring code (`chair.py` from OPERA).

The two baselines are close but not identical (CHAIRs 62.0 vs. 64.0), because each method ran in its own codebase and environment. So each method is compared with **its own** baseline. Each cell shows baseline → method (change).

Each method has the original and our extension. OPERA's extension (Om) normalizes the image-attention reward across candidates and fades it out smoothly. PAI's extension (An) also applies the attention boost on the first generated token, which the original code skips (for POPE that token is the Yes/No answer).

| Metric | OPERA original | OPERA extension (normalized) | PAI original | PAI extension (first-token fix) |
|---|---:|---:|---:|---:|
| CHAIRs ↓ | 62.0 → **46.0** (−16.0) | 62.0 → 56.0 (−6.0) | 64.0 → 54.0 (−10.0) | 64.0 → 50.0 (−14.0) |
| CHAIRi ↓ | 17.6 → **12.6** (−5.0) | 17.6 → 13.4 (−4.2) | 17.1 → 15.4 (−1.7) | 17.1 → 14.2 (−2.9) |
| CHAIR recall ↑ | 76.7 → **81.8** (+5.1) | 76.7 → 77.3 (+0.6) | 77.3 → **81.8** (+4.5) | 77.3 → 77.3 (0.0) |
| POPE F1 random ↑ | 86.9 → 88.0 (+1.1) | 86.9 → 86.4 (−0.5) | 86.3 → 87.2 (+0.9) | 86.3 → 87.3 (+1.0) |
| POPE F1 popular ↑ | 85.8 → 87.3 (**+1.5**) | 85.8 → 85.9 (+0.1) | 85.4 → 85.9 (+0.5) | 85.4 → 86.6 (+1.2) |
| POPE F1 adversarial ↑ | 80.9 → 82.1 (**+1.1**) | 80.9 → 81.1 (+0.2) | 80.5 → 80.7 (+0.2) | 80.5 → 81.1 (+0.6) |

CHAIRs is the share of captions with at least one invented object, and CHAIRi is the share of object mentions that are invented. Recall is the share of real objects that the captions mention.

What we see:

1. **The OPERA original helps the most.** It has the largest drop in invented objects, and recall goes up too, so the captions are not safer just because they mention fewer real objects.
2. **The PAI extension beats the PAI original** on CHAIRs (−14 vs. −10), CHAIRi and every POPE variant, and is a close second to OPERA on captions. The PAI original keeps the recall gain (+4.5) that the extension loses.
3. **The OPERA extension does not beat the OPERA original.** It helps captions less and barely changes POPE.
4. **The differences are small compared with the noise.** With 50 images, one image moves CHAIRs by 2 points. OPERA's paired bootstrap intervals for POPE F1 include zero in 5 of 6 comparisons.
5. **OPERA is slower.** It takes about 44 s per caption, compared with 7 s for plain beam search (A40).

This is a fixed convenience subset, not the full benchmarks.

Sources: OPERA numbers are from the saved outputs of `opera/OPERA.ipynb`. PAI numbers are from `pai/results/summary.md` (`pai` = original, `paifix` = extension, see `pai/README.md`).
