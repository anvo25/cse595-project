# Shared evaluation agreement: 50 CHAIR / 500 per POPE variant

Send this folder's ID and JSONL files to every teammate before running.

CHAIR: first 50 COCO2014 validation images sorted by numeric image ID (NOT directory order, NOT the first 50 of Om's previous randomly sampled 500). Exactly one caption per image, with max_new_tokens=512. All models must use the same list in chair_50_ids.csv.
Prompt: Please describe this image in detail.

POPE: first 500 ROWS of EACH original variant file at AoiDragon/POPE commit 08d957b917e5a378a2f99d35b6293c536a66298b. They are question_id 1–500 inclusive in each variant. 1,500 questions per model, 250 yes / 250 no per variant. These questions cover 84 distinct images per variant, not 500 images. The last image has only two of its six questions because the agreed rule is exactly 500 rows.
Use the supplied pope_random_500.jsonl, pope_popular_500.jsonl, pope_adversarial_500.jsonl verbatim. A question is identified by (variant, question_id); IDs repeat across variants, but negative questions differ. Use the exact text field with no extra 'please answer yes/no' suffix. max_new_tokens=10.

Om's OPERA comparisons: baseline LLaVA-1.5-7B, official OPERA, normalized OPERA; deterministic 5-beam decoding. Scale=50, threshold=15, attention candidates=5, penalty weight=1. Other teams should document model-specific templates and decoding differences; don't imply a controlled decoding comparison if these differ. LLaVA wrapper: USER: <ImageHere> {question} ASSISTANT:. System message is recorded in the notebook. CLIP image processor: openai/clip-vit-large-patch14-336.

Report POPE separately per variant (accuracy, precision, recall, F1, FPR, yes ratio). CHAIRs/CHAIRi lower is better; report recall and caption length alongside them. This is a fixed convenience subset, NOT full-benchmark or randomly sampled results. 50 images imply considerable uncertainty. Report selection without cherry-picking. Previously inspected/reused predictions are not an untouched test.

Manifest SHA256: 4908ea96eaf65d28911df5a399f0abb57f2f279c1ccef42cddc75866783ebbdc

Exact CHAIR IDs:
42, 73, 74, 133, 136, 139, 143, 164, 192, 196, 208, 241, 257, 283, 285, 294, 328, 338, 357, 359, 360, 387, 395, 397, 400, 415, 428, 459, 472, 474, 486, 488, 502, 520, 536, 544, 564, 569, 589, 590, 599, 623, 626, 632, 636, 641, 661, 675, 692, 693

No image files, model weights or environment packages are included in this bundle. Existing assets are reused and only missing selected images are downloaded. Optional old predictions are imported only if all checked decoding settings, model path, OPERA patch and individual prompts/labels match. Per-example timing is inherited for imported predictions; do not use it as a clean fresh-run timing experiment.
