# Can blur reduce object hallucinations in LLaVA?

## 1. The problem

An **object hallucination** occurs when a vision language model claims that an image contains an object that is absent. Models such as LLaVA use both visual details and patterns learned during training to predict the next word. When certain objects frequently appear together, the model can rely on that association and mention an object the image does not show. We tested whether changing how LLaVA chooses its words reduces these false claims in yes/no answers and captions while preserving its ability to recognize objects that are present.

## 2. How we evaluated the answers

1. **POPE** asks the model to answer yes or no about whether a named object appears in an image. The three versions change how absent objects are chosen. *Random* picks one at random, *popular* picks one common in the dataset, and *adversarial* picks one that often appears alongside objects in the image. A “yes” to an absent object is a false positive. [POPE paper](https://aclanthology.org/2023.emnlp-main.20/)

2. **CHAIR** checks what the model mentions on its own when asked to describe an image. It compares the caption with objects identified in COCO annotations and human captions. **CHAIR_s** is the percentage of captions with at least one invented object. **CHAIR_i** is the percentage of object mentions that are invented. Lower is better for both. [CHAIR paper](https://aclanthology.org/D18-1437/)

Note: We used **Five-beam search** builds an answer one token at a time. At each step it extends its candidates and keeps up to five promising partial answers. At the end it returns one answer. All three methods used this same decoding rule.

## 3. What we tested

| Benchmark | Fixed subset | Output per method |
|---|---|---|
| POPE | First 500 questions from each of the three versions, all on the same 84 images. Each version has 250 “yes” and 250 “no” labels. | 1,500 answers, up to 10 new tokens each |
| CHAIR | First 50 COCO 2014 validation images sorted by numeric image ID. Each image uses the prompt “Please describe this image in detail.” | 50 captions, up to 512 new tokens each |

The two image sets covered **134 distinct images** in total (84 + 50). Each method produced **1,550 outputs**, for **4,650 outputs** across the three methods. [Subset manifest](data/subset_manifest.json)

## 4. The model

**LLaVA-1.5-7B** combines an image encoder with a 7-billion-parameter language model to answer questions about images, and all three methods used the same pretrained weights. [Model card](https://huggingface.co/llava-hf/llava-1.5-7b-hf)

## 5. How original VCD works

The **baseline** answers using the clean image alone. **Visual Contrastive Decoding (VCD)** shows the same model both the clean image and a copy distorted with random noise. For each possible next token (a word or part of one), VCD compares the model’s scores from the two views. A token gets a boost when the model favors it more strongly with the clean image. This changes how the answer is generated and requires no extra training. [Original VCD paper](https://arxiv.org/abs/2311.16922)

## 6. Our blur extension

We replaced the noisy copy with a **Gaussian-blurred copy**. Blur softens fine details while preserving the broad layout. The idea was to see whether details visible only in the sharp image could help the model decide which objects to name.

For a possible next token $w$, let $z$ be the model’s raw score for that token. Both methods apply this scoring rule.

$$
s(w) = z_{\mathrm{clean}}(w) + \alpha\bigl(z_{\mathrm{clean}}(w) - z_{\mathrm{comparison}}(w)\bigr).
$$

- **Original VCD** gets $z_{\mathrm{comparison}}$ from the noisy image. We used the released noise schedule at step 999 for POPE and step 500 for CHAIR.
- **VCD + blur** gets $z_{\mathrm{comparison}}$ from the blurred image. We applied Gaussian blur with $\sigma=5$ pixels to the 336 × 336 model input, using a 31 × 31 kernel. The blurred copy contains no added noise.

We set $\alpha=1$ in both methods, so the blur rule simplifies to $s_{\mathrm{blur}}=2z_{\mathrm{clean}}-z_{\mathrm{blur}}$. For example, if blur lowers a token’s score by 2, the contrast adds 2 to its clean score. Both methods keep a token eligible only if its clean-image probability is at least 10% of the most likely token’s probability.

## 7. Results

**Baseline had the highest POPE F1 in all three versions. Original VCD had the lowest caption hallucination rates.** Blur had the highest coverage of real objects in captions, but it also produced the most captions with an invented object.

| Benchmark | Metric | Baseline | Original VCD | VCD + blur |
|---|---|---:|---:|---:|
| POPE average | Accuracy ↑ | **84.9%** | 82.7% | 82.8% |
| | Precision ↑ | **85.4%** | 79.5% | 79.5% |
| | Recall ↑ | 84.8% | 88.4% | **88.8%** |
| | F1 ↑ | **85.0%** | 83.7% | 83.8% |
| | False-positive rate ↓ | **14.9%** | 23.1% | 23.2% |
| CHAIR | Captions with an invented object (CHAIR_s) ↓ | 54.0% | **52.0%** | 66.0% |
| | Invented object mentions (CHAIR_i) ↓ | 14.7% | **14.0%** | 18.9% |
| | Recall of real object categories ↑ | 79.2% | 83.2% | **84.4%** |
| | Mean words per caption | 95.8 | 92.3 | 92.9 |

On the 50 CHAIR images, the baseline invented an object in **27 captions**, original VCD in **26**, and blur in **33**. Switching from noise to blur gained **1.2 percentage points of object recall** but produced **seven more captions with an invented object**.

<details>
<summary>See POPE scores for each question set</summary>

All values are percentages. FPR is the false-positive rate. “Yes” is the share of questions the model answered affirmatively.

| Question set | Method | Accuracy | Precision | Recall | F1 | FPR | Yes |
|---|---|---:|---:|---:|---:|---:|---:|
| Random | Baseline | 87.4 | 89.5 | 84.8 | 87.1 | 10.0 | 47.4 |
| | Original VCD | 85.2 | 82.8 | 88.8 | 85.7 | 18.4 | 53.6 |
| | VCD + blur | 84.6 | 81.9 | 88.8 | 85.2 | 19.6 | 54.2 |
| Popular | Baseline | 87.2 | 89.1 | 84.8 | 86.9 | 10.4 | 47.6 |
| | Original VCD | 84.6 | 82.2 | 88.4 | 85.2 | 19.2 | 53.8 |
| | VCD + blur | 85.0 | 82.5 | 88.8 | 85.5 | 18.8 | 53.8 |
| Adversarial | Baseline | 80.2 | 77.7 | 84.8 | 81.1 | 24.4 | 54.6 |
| | Original VCD | 78.2 | 73.6 | 88.0 | 80.1 | 31.6 | 59.8 |
| | VCD + blur | 78.8 | 74.0 | 88.8 | 80.7 | 31.2 | 60.0 |

</details>

## 8. What each Python file does

| File | What it does |
|---|---|
| [benchmarks.py](benchmarks.py) | Reads the team’s questions and image IDs. It also scores the POPE answers. |
| [fetch_images.py](fetch_images.py) | Downloads the COCO photos on the list and checks photos already saved. |
| [llava.py](llava.py) | Loads LLaVA and prepares the image and question for the model. |
| [vcd.py](vcd.py) | Creates the noisy AND/OR blurred copy and calculates the next-token scores. It also implements five-beam search. |
| [run.py](run.py) | Generates answers for one image or one benchmark at a time. It saves predictions as it goes. |
| [chair_eval.py](chair_eval.py) | Builds the list of real objects for each image and uses the original CHAIR scorer to grade the captions. |
| `vendor/Hallucination/utils/chair.py` | The original CHAIR code downloaded during setup. It identifies object names in a caption and counts hallucinations. |
| [evaluate.py](evaluate.py) | Runs the three methods on the same examples, checks that the predictions match the expected IDs, and collects the scores. |
| [report_tables.py](report_tables.py) | Formats the scores for the terminal and writes the HTML and JSON reports. |
| [tests/test_vcd.py](tests/test_vcd.py) | Checks the noise, blur, scoring rule, and decoding behavior on small examples. It also checks the subset counts. |
| [tests/test_evaluation.py](tests/test_evaluation.py) | Uses answers with known scores to check the evaluation and report. It also tests what happens when predictions are missing or duplicated. |
