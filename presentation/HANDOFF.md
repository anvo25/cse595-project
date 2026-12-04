# Handoff: PAI and OPERA slides (for the agent on the UMich PC)

Written 2026-12-04 by Claude Code on Great Lakes (which has no LibreOffice or PowerPoint, so nothing here was rendered or looked at).

## The task

Fill slide 5 "Technique 2: PAI" and slide 6 "Technique 3: OPERA" in `presentation_draft.pptx`. Slides 1-4 and 7-8 belong to the team; don't change them. An presents PAI and OPERA in about 1 minute each.

What An asked for:

1. On each slide, **one figure with an example** and **one figure showing which part of the model the method changes**.
2. **Bullets** that An reads out loud: short (5-8 words, at most 10), simple everyday words, no jargon.
3. **Send a PDF preview first**, before finishing the whole thing.

How An likes answers: answer first, short numbered steps, at most 5 items, one next step at the end.

## Files here

| File | What it is |
|---|---|
| `presentation_draft.pptx` | An's draft, unchanged. Start from this. |
| `first_attempt/presentation_with_pai_opera.pptx` | My unrendered first attempt at slides 5 and 6. Never opened or checked by eye. Render it and judge it; reuse or redo as you like. |
| `first_attempt/build.py` | Script that made it (`python build.py presentation_draft.pptx out.pptx`, needs python-pptx, lxml, Pillow). It measures text fit with the Carlito font (same widths as Calibri); change the `FONTS` path or drop the check. |
| `pai_opera_figures.html` | Earlier web page with the two figure ideas (also at https://claude.ai/artifact/VXYu6AeDYJZVmMCGYpkbLC, private to An). Its example numbers are made up. |

## Deck style (copy slide 4, VCD)

- 13.33 x 7.5 in, dark. Layout "Title Only" with a dark textured background image. Title placeholder at (0.6, 0.38), Calibri 36 bold.
- Theme `theme2.xml`: dk1 0D0E10, lt1 F2F4F5 (main text), dk2 15171A (panel fill), lt2 A3ABB3 (muted text), accent1 4FD8E0 (cyan), accent2 FF6B6B (coral, "bad"), accent3 3DDC97 (green, "good"), accent4 3A3F46 (panel border), accent5 1D2024 (pills, bar tracks), accent6 16383B (badge and highlight fill).
- Slide 4 layout: three or four rounded panels (fill dk2, 1 pt accent4 border, corner adj 2909). Left panel a (0.6, 1.4, 4.15 x 2.75), right panel b (4.98, 1.4, 7.75 x 2.75), bottom panels c (0.6, 4.38, 4.15 x 2.48) and d (4.98, 4.38, 7.75 x 2.48). Each has a round letter badge (0.36 in, fill accent6, accent1 outline, letter 13 pt bold accent1) and a 16 pt bold lt1 heading.
- The VCD example figure: puppy photo → "LLaVA" pill → next-word score bars (dog, ball) for two inputs → "Contrast" box → final bars, "“dog” wins". PAI and OPERA should look like siblings of this.
- The puppy photo (slide 4's "Real image", `ppt/media/image2.png`) is the deck's running example; slide 2 says its caption invents a "ball". The credit line (9 pt, bottom right) must stay on any slide that uses the photo.

## My first-attempt plan (same on both slides)

- Panel a, left, full height (0.6, 1.4, 4.15 x 5.46): "In plain words", bullets in two groups, "How it works" and "Our extension".
- Panel b, top right: the example.
- Panel c, bottom right: "Where we step in", a row of 5 boxes, Image → Vision encoder → Language model → Next-word scores → Pick the word, with "+ question and words so far" going into the language model. The boxes the method touches are highlighted (accent6 fill, accent1 outline) with a short note under each. Footnote: "The model itself never changes. No retraining."

### PAI

Bullets:
- How it works: LLaVA slowly forgets the image as it writes / So we make it look at the image more / Then we ask again, with no image at all / Words it still says come from habit / We subtract those habit words
- Our extension: The original skips the very first word / We boost that first word too / On POPE, that word is the Yes or No

Example: two rows like VCD. "Look harder" (photo, boosted) gives dog 0.85, ball 0.45. "Words only" (no image) gives dog 0.35, ball 0.6. A "Subtract" box then makes dog win and ball drop.

Where we step in: ① Language model, "look at the image more"; ② Next-word scores, "subtract the no-image scores".

### OPERA

Bullets:
- How it works: Before a mistake, LLaVA stops looking at the image / It stares at an earlier word, like a period / We keep a few possible sentences at once / Sentences with that stare get a penalty / If it keeps happening, go back and retry
- Our extension (Om's): Compare all candidates on the same scale / Lower the image bonus slowly, not all at once

Example: caption so far "A puppy sits on the grass. There is also a ___". A small attention grid (rows: There, is, also, a; columns: image, puppy, grass, “.”, new) where the “.” column is bright coral and the image column fades. Two candidates: "…also a ball." (✕ stares at “.” → penalty) and "…a yellow collar." (✓ looks at the image → kept; the puppy does wear a yellow collar). Note: "Keeps staring? Go back and retry."

Where we step in: ① Language model, "watch where it looks" (OPERA only reads the attention); ② Pick the word, "penalty, or go back".

Speaker notes for both slides are written in `build.py`.

## Facts to keep right

- **PAI** ("Paying More Attention to Image", Liu et al., ECCV 2024): at every generated token it scales up attention to the 576 image tokens (layers 2-31, alpha 0.2), and subtracts the logits of the same prompt without the image (gamma 1.1). **An's extension** applies the boost on the first generated token too; the official code skips it, and on POPE that token is the Yes/No answer. Details in `pai/README.md`.
- **OPERA**: during beam search it penalizes candidates whose self-attention piles onto a few earlier "summary" tokens (often punctuation), and rolls back to that token and picks again when the pattern repeats (threshold 15). **Om's extension** standardizes the image-attention reward across candidates (clipped to ±2) and lowers its weight gradually as the answer grows, instead of switching at a fixed cutoff. Details in `opera/README.md`.
- Results go on slide 7 ("Results"), not on the technique slides. Numbers and caveats are in the root `README.md`. CHAIRs, beam 5, 50 images: OPERA 62 → 46, OPERA extension 62 → 56, PAI 64 → 54, PAI extension 64 → 50, VCD 54 → 52, VCD blur 54 → 66. Each method is compared with its own baseline, because each ran in its own codebase.

## Checks before handing it back

1. Render to PDF (`soffice --headless --convert-to pdf`), then look at slides 5 and 6: no overflow or overlap, the same title position as slide 4, everything readable on the dark background.
2. Send An the PDF preview first, and wait for an OK before calling it final.

## Status (2026-12-04, UMich PC)

- Rendered and checked with Carlito (Calibri widths). `build.py` here is the fixed copy of `first_attempt/build.py`: the "+ question and words so far" arrow no longer crosses its label, callouts wrap inside the panel, bullets are 15 pt full sentences (An found fragments hard to read), and the figure callouts are sentences too.
- Output: `presentation_pai_opera.pptx` and its PDF `presentation_pai_opera.pdf`. Rebuild: `python build.py presentation_draft.pptx presentation_pai_opera.pptx`.
- Preview sent to An; waiting for his OK before it is final.
