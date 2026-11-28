# PathEval: Learned Visual Grounding and Structured Reasoning

**Cornell University | CS 5787 Deep Learning | Final Project**

## Project Overview

Vision-language models (VLMs) can describe images and follow instructions, but they still struggle with fine-grained geometric comparisons, such as telling which of two paths is shorter or has fewer sharp turns.

This project asks whether **learned visual grounding** and **structured reasoning** can improve VLM-based path evaluation on the PathEval benchmark (Aghzal et al., CVPR 2025), and which of the two contributes more. We use a frozen Qwen2-VL-7B-Instruct as the evaluator and compare three ways to help it:

- **Structured prompting:** tell the model which properties to consider, how to compare the paths, and how to decide.
- **Learned visual grounding:** frozen CLIP ViT-B/32 features plus small trained heads that predict relative path length and sharp-turn count; the predictions are added to the prompt as text.
- **Visual scaffolding:** show the two paths as separate images instead of one side-by-side image.

## Key Results

All numbers are on the same 1,050 2D test examples (original layout); 50% is chance.

| Comparison | Before | After | Change | p (exact McNemar) |
| --- | ---: | ---: | ---: | --- |
| Direct prompting → Structured + CLIP | 51.05% | **59.14%** | +8.10 pp | < 0.001 |
| Structured → Structured + CLIP (effect of grounding) | 50.38% | **59.14%** | +8.76 pp | < 0.001 (Holm-adjusted) |
| Swap consistency, Direct → Structured + CLIP | 23.24% | **57.90%** | +34.67 pp | < 0.001 |

- **Learned grounding is the component that helps.** Reasoning prompts alone (step-by-step, structured) and visual scaffolding do not improve accuracy.
- **Structured reasoning helps most once the model has grounding cues to reason with.**
- **Important caveat:** 1,025 of the 1,050 test records share their full numeric path description with a training or validation record, and the gain is concentrated in those records. The results show an improvement on this benchmark's test set, not on unseen path geometries (see [Limitations](#limitations)).

Scale of the final evaluation: 8 conditions × 1,050 test examples × 2 layouts (original and swapped) = **16,800 VLM responses**, with **0 unparseable answers**.

## Team and Contributions

| Member | NetID | Primary Contributions |
| --- | --- | --- |
| Gaurav Patel | gp438 | Qwen2-VL inference, the three prompting strategies and answer parsing, swap test, dataset adapter, integrated pipeline, final-run notebooks with automatic result saving |
| Yu-Jye Hu | yh2444 | CLIP feature extraction, data preprocessing, linear and MLP prediction heads, and model training experiments |
| Zoe Krishtul | zrk7 | Visual scaffolding, ID-aligned evaluation, accuracy metrics, and integrated prototype development |

All team members ran a share of the final experiments and contributed to result interpretation and the final report.

## Research Questions

1. Can learned visual attributes improve VLM-based path selection?
2. Does reasoning before answering (generic step-by-step or task-specific structured prompting) improve path selection?
3. Can visual scaffolding (separate path images) improve spatial comparison?
4. How sensitive are VLM decisions to the left/right order of the candidate paths?
5. How much improvement is possible when the true geometric attributes are provided (oracle)?

## Dataset

We use the official [PathEval dataset](https://huggingface.co/datasets/maghzal/PathEval), introduced in *Evaluating Vision-Language Models as Evaluators in Path Planning* (CVPR 2025). Each example contains a 960×480 image with the two candidate paths side by side (Path 1 left, Path 2 right), a scenario description, seven numeric descriptors per path, and the preferred path. We use the 2D split only.

| Partition | Records | Used for |
| --- | ---: | --- |
| Training | 3,289 | Training the CLIP attribute heads |
| Validation | 836 | Selecting the heads (grouped split, seed 42) |
| Test | 1,050 | All VLM experiments (15 scenarios × 70; 530 Path 1 / 520 Path 2) |

Data handling worth knowing (all in `src/data.py`):

- `train_set_2D.json` also contains records with 3D image names; only records ending in `_2D.png` are kept (4,125).
- One test record's image path is missing its subfolder; `resolve_image_path` fixes it.
- `combined_images_2` is a byte-identical copy of `combined_images` (checked with MD5) and is not used.
- The HuggingFace field names differ from the original PathEval GitHub code, so we wrote our own loader instead of using `qwen_zeroshot.py` directly.

## System Architecture

```mermaid
flowchart TD
    A[PathEval 2D record] --> B[Side-by-side path image]
    A --> C[Scenario description]

    B --> D[Split into Path 1 / Path 2 crops]
    D --> F[Frozen CLIP ViT-B/32]
    F --> G[512-D embedding per path]
    G --> H[1024-D pair feature]

    H --> I[Path length head]
    H --> J[Sharp turns head]
    I --> K["Text cues, e.g. Path 1 is shorter, confidence 0.78"]
    J --> K

    B --> L[Frozen Qwen2-VL-7B-Instruct]
    C --> L
    K --> L
    M[Prompting strategy] --> L

    L --> N[Answer: Path 1 or Path 2]
    N --> O[Evaluation: accuracy, swap consistency, McNemar tests]
```

The diagram shows the learned-grounding conditions. The other conditions drop the cues (prompting only), replace them with the true comparisons (oracle), or send the two crops instead of the joint image (scaffolding).

## Methodology

### 1. Prompting strategies (`src/prompting.py`)

| Strategy | What the model is told |
| --- | --- |
| Direct | Answer "Path 1" or "Path 2" with a short explanation (the original PathEval prompt) |
| Step-by-step | "Let's think step by step": describe each path, reason, then answer |
| Structured | Definitions of the seven path properties, then three steps: which properties matter for the scenario (and whether lower or higher is better), compare the paths on each, decide |

All strategies end with the same `Answer: Path N` line and are scored by the same parser, which reads the last unambiguous answer line and marks unclear answers invalid instead of guessing. Qwen2-VL stays frozen; decoding is greedy (deterministic) in float16 with batches of 8.

### 2. Learned visual grounding (`src/grounding.py`)

Each image is split at its midpoint; each half goes through frozen CLIP ViT-B/32, the two 512-D embeddings are L2-normalized and concatenated (Path 1 first). Two heads predict relative attributes:

- **Path length:** which path is shorter (2 classes).
- **Sharp turns:** which path has fewer turns sharper than 90°, or a tie (3 classes, class-weighted loss).

| Hyperparameter | Value |
| --- | --- |
| Heads compared | Linear (1024 → C) and MLP (1024 → 128 → C, ReLU, dropout 0.2) |
| Optimizer | Full-batch Adam, learning rate 0.001, weight decay 0.001 |
| Training | Up to 200 epochs, early stopping on validation loss (patience 20), seed 42 |
| Split | Grouped by (length, turns) of both paths so identical pairs never straddle train/validation |

The head with the higher validation accuracy is used for each attribute; both final heads are MLPs. For swapped images, the cues are recomputed on the swapped features rather than flipped.

### 3. Visual scaffolding (`src/visual_scaffolding.py`)

The two paths are given to Qwen2-VL as two separate images (Path 1, then Path 2; reversed when swapped), and the prompt says which is which. No original joint image and no descriptor information is added.

### 4. Oracle attributes

A diagnostic condition gives the true relative length and turn comparisons, worded as exact facts without confidence scores. It shows how much perfect cues for these two attributes could help; it is not a deployable method.

### 5. Swap test

Every condition is also run with the image halves swapped and the label flipped. **Swap consistency** is the share of examples where the model picks the same physical path in both layouts. A model that answers by position (e.g. always "Path 2") scores low; consistency alone does not mean the choice is correct.

## Experimental Results

### Attribute prediction (836 validation examples)

| Task | Majority baseline | Linear | MLP | MLP macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Relative path length | 53.83% | 75.00% | **85.17%** | 0.8503 |
| Relative sharp-turn count | 65.07% | 69.50% | **75.36%** | 0.7077 |

The validation set was also used to choose checkpoints and head types, so these scores are somewhat optimistic.

### End-to-end VLM results (1,050 test examples)

| Condition | Original acc. | Swapped acc. | Swap consistency | Picks Path 2 |
| --- | ---: | ---: | ---: | ---: |
| Direct | 51.05% | 50.48% | 23.24% | 82.3% |
| Step-by-step | 49.33% | 53.05% | 13.05% | 26.7% |
| Structured | 50.38% | 50.19% | 20.19% | 17.8% |
| Direct + Scaffolding | 48.38% | 50.10% | 28.00% | 73.0% |
| Structured + Scaffolding | 47.43% | 47.14% | 27.90% | 37.1% |
| Direct + CLIP | 54.86% | 56.29% | 32.48% | 82.7% |
| **Structured + CLIP** | **59.14%** | **57.43%** | **57.90%** | 36.1% |
| Structured + Oracle | 66.29% | 68.10% | 74.00% | 35.8% |

### Paired comparisons (original layout, exact McNemar; Holm adjustment over these nine tests)

| Comparison | Accuracy change | Wins / losses | p | Holm p |
| --- | ---: | ---: | ---: | ---: |
| Direct → Step-by-step | −1.71 pp | 328 / 346 | 0.513 | 1.000 |
| Step-by-step → Structured | +1.05 pp | 213 / 202 | 0.624 | 1.000 |
| Direct → Structured | −0.67 pp | 340 / 347 | 0.819 | 1.000 |
| Direct → Direct + CLIP | +3.81 pp | 128 / 88 | 0.008 | 0.055 |
| **Structured → Structured + CLIP** | **+8.76 pp** | 245 / 153 | < 0.001 | **< 0.001** |
| Direct + CLIP → Structured + CLIP | +4.29 pp | 309 / 264 | 0.066 | 0.396 |
| Structured + CLIP → Structured + Oracle | +7.14 pp | 165 / 90 | < 0.001 | < 0.001 |
| Direct → Direct + Scaffolding | −2.67 pp | 145 / 173 | 0.130 | 0.519 |
| Structured → Structured + Scaffolding | −2.95 pp | 149 / 180 | 0.098 | 0.490 |

"Wins / losses" counts examples the second condition gets right that the first gets wrong, and the reverse.

### Key findings

- **Learned grounding helps; it is significant with structured prompting** (+8.76 pp, Holm p < 0.001). With direct prompting the gain (+3.81 pp) is not significant after correction.
- **Reasoning prompts alone do not improve accuracy.** They change which side the model favors (Path 2 82% → 18% for Structured) without making it look at the paths more.
- **Visual scaffolding does not improve accuracy** in the tested two-crop configuration.
- **Grounding makes decisions more consistent across layouts:** swap consistency rises from 23% (Direct) to 58% (Structured + CLIP).
- **True cues help further (66.29%) but do not solve the task:** the oracle still gets 354 examples wrong, because two attributes do not cover clearance, smoothness, and other scenario requirements.

## Where the Final Results Are

All final outputs are on the **`final-results`** branch in [`final_results/2D_full/`](https://github.com/zoekrishtul/Deep-Learning-Final-Project/tree/final-results/final_results/2D_full):

| File | Contents |
| --- | --- |
| `<condition>_2D.jsonl`, `<condition>_2D_swapped.jsonl` | Every answer: sample ID, prediction, raw model output, label |
| `*.jsonl.config.json` | Exact settings of each run: prompt template, sample IDs, model, dtype, decoding, code commit |
| `attributes_test.jsonl` | CLIP cues for every test example, original and swapped |
| `grounding.pt`, `grounding_comparison.json` | Trained attribute heads and their validation results |
| `RESULTS.md`, `comparison.csv`, `pairwise.csv` | Final comparison and paired-test tables |

Every run used the same 1,050 examples, the same code revision (`cb21296`), and the same model settings.

## Repository Structure

```text
Deep-Learning-Final-Project/
├── src/
│   ├── data.py                 # dataset adapter, path fix, subsets, image swapping
│   ├── prompting.py            # Qwen2-VL inference, 3 prompting strategies, parsing, run loop
│   ├── grounding.py            # CLIP features, linear/MLP heads, attribute prediction
│   ├── visual_scaffolding.py   # split images into separate Path 1 / Path 2 crops
│   ├── evaluation.py           # accuracy and invalid-response evaluation
│   ├── pipeline.py             # the 8 conditions, comparison table, McNemar tests
│   └── results_sync.py         # saves results to the final-results branch during long runs
├── notebooks/
│   ├── final_runs/             # the three notebooks that produced the final results
│   ├── kaggle_pipeline.ipynb   # whole pipeline in one notebook (smaller runs)
│   ├── kaggle_prompting.ipynb  # prompting strategies only
│   ├── kaggle_data_setup.ipynb # download and clean the 2D test set
│   └── Clip+ MLP.ipynb         # original grounding exploration
├── docs/                       # team guide, prompting and pipeline docs, milestone results
├── examples/                   # example PathEval images
├── tests/                      # 42 GPU-free tests (fake models, synthetic data)
├── data/ results/              # local data and outputs (git-ignored)
├── inspect_dataset.py
└── requirements.txt
```

More detail: [docs/prompting.md](docs/prompting.md), [docs/pipeline.md](docs/pipeline.md), [notebooks/final_runs/README.md](notebooks/final_runs/README.md).

## Installation

Python 3.10+ recommended; a CUDA GPU with about 16 GB of total memory is needed for Qwen2-VL inference (we used Kaggle's 2× Tesla T4).

```bash
git clone https://github.com/zoekrishtul/Deep-Learning-Final-Project.git
cd Deep-Learning-Final-Project
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt              # install a hardware-appropriate PyTorch first
```

Main dependencies (see `requirements.txt`): PyTorch, Transformers, Accelerate, Pillow, NumPy, scikit-learn, SciPy.

## Running the Experiments

### Final experiment (as run for the report)

The full study is split across three Kaggle notebooks in [`notebooks/final_runs/`](notebooks/final_runs/), one per team member, with no overlapping jobs. Each needs GPU T4 ×2, internet, and a `GITHUB_TOKEN` secret; results are pushed to the `final-results` branch every 10 minutes, and a run cut off by Kaggle's 12-hour limit resumes when started again. See [notebooks/final_runs/README.md](notebooks/final_runs/README.md).

### Smaller runs

`notebooks/kaggle_pipeline.ipynb` runs grounding and any chosen conditions in one notebook; set `N_PER_SCENARIO = 10` for a quick 150-example run (it is currently `None`, i.e. all 1,050, which takes far longer than one Kaggle session for all eight conditions). From the command line (`--n-train 4125` uses all 2D training records; the default is the 500-record pilot):

```bash
python -m src.grounding train   --manifest data/patheval/train_2D.jsonl --data-root data/patheval --n-train 4125 --out models/grounding.pt
python -m src.grounding predict --manifest data/patheval/test_2D.jsonl --data-root data/patheval --model models/grounding.pt --out results/attributes_test.jsonl
python -m src.pipeline run --manifest data/patheval/test_2D.jsonl --data-root data/patheval --attributes results/attributes_test.jsonl
```

### Reproduce the results tables (no GPU needed)

```bash
git fetch origin final-results
git worktree add ../final-results origin/final-results
python -m src.pipeline report --results-dir ../final-results/final_results/2D_full
```

### Tests

```bash
python -m unittest discover tests -v
```

The 42 tests check parsing, prompts, data handling, resuming, swapping, result saving, and a full run of all conditions with fake models. They do not test real-model accuracy.

## Limitations

- **Development/test overlap.** 1,025 of 1,050 test records share their complete numeric descriptors with a training (821) or validation (204) record, and a few inspected pairs have identical images. The net gain of Structured + CLIP over Direct (+85 correct answers) comes from records that overlap the head-training data (+88), with −3 on records overlapping validation data and 0 on the 25 unmatched records. The results therefore do not establish performance on new path geometries.
- Only two attributes (length, sharp turns) are predicted; clearance and smoothness are not.
- One evaluator (Qwen2-VL-7B), one training seed and split, 2D only.
- CLIP confidence scores are reported in the prompt but are not calibrated.
- The oracle's wording differs from the learned cues (exact facts, no confidence), so the oracle gap is not purely classifier error.

## Future Work

- Geometry-disjoint splits that keep all scenarios sharing an image pair in one partition.
- Heads for clearance and smoothness, and heads that reverse their answers when the inputs are swapped.
- Calibrated confidences, more training seeds, and other VLMs.
- Extending the study to the 3D split.

## Code Attribution

| Source | What we used |
| --- | --- |
| [PathEval repository](https://github.com/MohamedAghzal/PathEval) (`zero-shot/qwen_zeroshot.py` and perception prompts) | The direct prompt wording and the seven property definitions used in the structured prompt |
| [Qwen2-VL-7B-Instruct model card](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) | The standard Transformers loading and chat-template pattern |
| [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) via Transformers | Pretrained image encoder (frozen) |

All other code in `src/`, `tests/`, and `notebooks/` was written by the team. The implementation uses PyTorch.

## References

1. Aghzal, M., Yue, X., Plaku, E., and Yao, Z. (2025). *Evaluating Vision-Language Models as Evaluators in Path Planning*. CVPR 2025. [Paper](https://doi.org/10.1109/CVPR52734.2025.00646) · [Repository](https://github.com/MohamedAghzal/PathEval) · [Dataset](https://huggingface.co/datasets/maghzal/PathEval)
2. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021. [Paper](https://proceedings.mlr.press/v139/radford21a.html)
3. Wang, P., et al. (2024). *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution*. [arXiv:2409.12191](https://arxiv.org/abs/2409.12191)
4. Kojima, T., et al. (2022). *Large Language Models are Zero-Shot Reasoners*. NeurIPS 2022.

## Acknowledgments

Developed for CS 5787 Deep Learning at Cornell University. We thank the PathEval authors and the developers of CLIP and Qwen2-VL for the dataset, models, and code this project builds on. Upstream code, data, and models remain under their respective licenses.
