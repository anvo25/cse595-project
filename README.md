# Can OPERA help LLaVA describe only what it sees?

This notebook is the OPERA experiment from our CSE 595 project, *Investigating Techniques for Reducing Object Hallucination in VLMs*. An object hallucination is easy to picture: a caption says “a dog sleeping on a couch,” but there is no dog in the photo. We wanted to know whether changing how LLaVA chooses its next words could reduce those mistakes without making it overlook objects that really are there.

**What we found:** On the same 50 photos, baseline LLaVA produced 31 captions with at least one invented object. Official OPERA reduced that to 23. Our modified version produced 28. It improved on the baseline, but official OPERA gave the best caption results on this subset.

## What we changed

All three runs used LLaVA-1.5-7B with five-beam decoding, which keeps several possible continuations of an answer in play. We kept the model weights, images, and prompts fixed. Only the way we scored those continuations changed.

- **Baseline LLaVA** uses ordinary beam search.
- **Official OPERA** watches for a pattern where the model repeatedly focuses on a few words it has already written. This can be a warning that the caption is following its own story rather than the photo. OPERA penalizes continuations showing that pattern and can backtrack to try another.
- **Our version (normalized OPERA)** keeps OPERA’s backtracking but changes the scoring rule. First, we compare each candidate’s image-attention reward with the other candidates at the same step: we standardize the rewards and clip them to the range −2 to 2. Second, instead of switching from the image reward to the rollback penalty at a fixed cutoff, we gradually decrease the reward’s weight as the answer grows.

The idea was to prevent one unusually large attention score from dominating a decision and to avoid an abrupt change in scoring. We tested both changes together, so we cannot tell from this experiment which one contributed more.

## How we evaluated it

**CHAIR asks what the model volunteers.** Each method described the same 50 COCO 2014 validation images with the prompt “Please describe this image in detail.” We allowed up to 512 new tokens per caption. CHAIRs measures the percentage of captions containing at least one invented object. CHAIRi measures the percentage of object mentions that were invented. Lower is better for both.

**POPE asks what the model says when prompted.** We used the first 500 yes/no questions from each of three variants: random, popular, and adversarial. Each set had 250 yes and 250 no answers. We report F1 because answering “no” to everything would eliminate false alarms but miss every real object. Higher F1 indicates a better balance between precision and recall for “yes.”

| Metric | LLaVA baseline | Official OPERA | Normalized OPERA |
|---|---:|---:|---:|
| CHAIRs ↓ | 62.0% | **46.0%** | 56.0% |
| CHAIRi ↓ | 17.63% | **12.63%** | 13.39% |
| POPE F1 · random ↑ | 86.92% | **88.02%** | 86.44% |
| POPE F1 · popular ↑ | 85.83% | **87.30%** | 85.89% |
| POPE F1 · adversarial ↑ | 80.94% | **82.08%** | 81.11% |

The adversarial questions show where our version helped and what it cost. Compared with official OPERA, it incorrectly said “yes” to an absent object **7 fewer times** (49 vs. 56 out of 250), but it missed a real object **9 more times** (46 vs. 37 out of 250). In other words, it became more cautious. That explains why it made fewer false claims on these questions without achieving a higher F1.

These results describe our fixed subset, not the full benchmark. With only 50 captions, a single image changes CHAIRs by two percentage points.

## Viewing the notebook

Open [OPERA.ipynb](./OPERA.ipynb) and scroll to **Results** for the measured tables, plots, and photo–caption examples. You can view saved outputs without a GPU. For a quick qualitative check, compare the three captions beside one photo: which objects can you actually point to?

We ran inference on the University of Michigan Great Lakes cluster using an NVIDIA A40, Python 3.9, PyTorch 2.0.1 (CUDA 11.8), and OPERA’s patched Transformers 4.29.2. To reproduce generation, you also need the modified OPERA checkout, model weights, selected COCO images and annotations, POPE questions, subset manifest, and stage runner. The notebook uses paths from our cluster setup; downloading it alone is enough to read the results, but not to reproduce the run.

## References

- [OPERA paper](https://arxiv.org/abs/2311.17911) and [official implementation](https://github.com/shikiw/OPERA)
- [POPE benchmark and question files](https://github.com/AoiDragon/POPE)
- [LLaVA-1.5-7B checkpoint](https://huggingface.co/liuhaotian/llava-v1.5-7b)
