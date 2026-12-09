# Reducing object hallucination in LLaVA-1.5-7B

CSE 595 (Fall 2026) final project, Team 17: Moses Derhgopian, Om Patel, An Vo.

Vision language models often mention objects that are not in the image. We reproduce three methods that reduce this without retraining, try one extension of each, and test them all on the same COCO images.

| Folder | Method | Our extension |
|---|---|---|
| [`vcd/`](vcd/) | Visual Contrastive Decoding (Moses) | contrast with a blurred copy instead of a noisy one |
| [`opera/`](opera/) | OPERA (Om) | normalize the image-attention reward |
| [`pai/`](pai/) | Paying More Attention to Image (An) | apply the attention boost from the first word |

Each folder has its own README with setup and run commands.

## Results

Share of captions with an invented object (CHAIR<sub>s</sub>, lower is better) on 50 COCO images, LLaVA-1.5-7B, 5 beams. Each method ran in its own codebase, so it is compared with plain LLaVA in that codebase.

| Method | Plain LLaVA | Original method | Our extension |
|---|---:|---:|---:|
| VCD | 54 | 52 | 66 |
| OPERA | 62 | **46** | 56 |
| PAI | 64 | 54 | **50** |

OPERA works best. Only the PAI extension beats its original. All numbers, including POPE, are in the report.

## Data

The shared subset is in `pai/subset/`: the first 50 COCO 2014 validation images by ID for CHAIR, and the first 500 questions of each POPE split (random, popular, adversarial).
