# PathEval: Learned Visual Grounding and Structured Reasoning

**Cornell University | CS 5787 Deep Learning | Final Project**

## Project Overview

Vision-Language Models (VLMs) have demonstrated strong multimodal reasoning capabilities but continue to struggle with fine-grained spatial and geometric understanding.

This project investigates whether learned visual grounding and structured reasoning can improve VLM-based path evaluation. Building on the PathEval benchmark (CVPR 2025), we integrate CLIP-based visual attribute prediction with Qwen2-VL to improve scenario-dependent path selection.

Our framework evaluates three complementary approaches:

- Structured prompting for scenario-dependent reasoning.
- Learned visual grounding using CLIP and trainable prediction heads.
- Visual scaffolding through separate path representations.

## Key Results

| Metric | Baseline | Improved | Improvement |
| --- | ---: | ---: | ---: |
| Path Selection Accuracy | 50.38% | 59.14% | +8.76 pp |
| Image-Swap Consistency | 20.19% | 57.90% | +37.71 pp |

Under the same structured prompting condition, incorporating learned CLIP attributes improves path selection accuracy with statistical significance (p < 0.001).

The complete evaluation includes:

- **5,175** 2D data records
- **1,050** final test examples
- **15** path-planning scenarios
- **8** experimental conditions
- **16,800** VLM inference responses

These results demonstrate improvements on the evaluated benchmark. Generalization to previously unseen path geometries remains an open question.

## Team and Contributions

| Member | NetID | Primary Contributions |
| --- | --- | --- |
| Gaurav Patel | gp438 | Qwen2-VL inference, prompting strategies, dataset adaptation, and integrated evaluation pipeline |
| Yu-Jye Hu | yh2444 | CLIP feature extraction, data preprocessing, linear and MLP prediction heads, and model training experiments |
| Zoe Krishtul | zrk7 | Visual scaffolding, ID-aligned evaluation, accuracy metrics, and integrated prototype development |

All team members contributed to experimental evaluation, result interpretation, and final project development.

## Research Questions

1. Can learned visual attributes improve VLM-based path selection?
2. Does structured prompting improve scenario-dependent reasoning?
3. Can visual scaffolding improve spatial understanding?
4. How sensitive are VLM decisions to the ordering of candidate paths?
5. How much improvement remains possible when accurate geometric attributes are provided?

## Dataset

We use the official [PathEval dataset](https://huggingface.co/datasets/maghzal/PathEval), introduced in *Evaluating Vision-Language Models as Evaluators in Path Planning* (CVPR 2025).

Each example contains:

- Two candidate path images.
- A path-planning scenario.
- Numerical geometric descriptors.
- A reference preferred-path label.

The final experiments focus on 2D path evaluation.

### Dataset Distribution

| Dataset | Number of Records |
| --- | ---: |
| Training | 3,289 |
| Validation | 836 |
| Development Subtotal | 4,125 |
| Final Test Set | 1,050 |
| **Total** | **5,175** |

The final test set contains 15 scenarios with 70 examples per scenario.

Each test example is evaluated under eight experimental conditions using both original and swapped image layouts:

**1,050 × 8 × 2 = 16,800 model responses**

## System Architecture

```mermaid
flowchart TD
    A[PathEval Dataset] --> B[Paired Path Images]
    A --> C[Scenario Description]

    B --> D[Image Preprocessing]
    D --> E[Separate Path Crops]
    E --> F[Frozen CLIP ViT-B/32]

    F --> G[512-D Embedding per Path]
    G --> H[1024-D Concatenated Features]

    H --> I[Path Length Prediction Head]
    H --> J[Sharp Turn Prediction Head]

    I --> K[Predicted Visual Attributes]
    J --> K

    B --> L[Qwen2-VL-7B-Instruct]
    C --> L
    K --> L
    M[Prompting Strategy] --> L

    L --> N[Preferred Path Prediction]
    N --> O[Evaluation Pipeline]

    O --> P[Accuracy]
    O --> Q[Swap Consistency]
    O --> R[Statistical Analysis]
```

The diagram illustrates the learned-grounding pipeline. Image-only, scaffolding, and oracle conditions are evaluated separately as controlled comparisons.

## Methodology

### 1. CLIP-Based Visual Grounding

We use a frozen CLIP ViT-B/32 vision encoder to extract geometric information from paired path images.

The grounding pipeline consists of:

- Splitting each paired image into two ordered path crops.
- Extracting normalized 512-dimensional CLIP embeddings.
- Concatenating both embeddings into a 1,024-dimensional feature vector.
- Training supervised prediction heads for relative geometric attributes.

Two geometric attributes are predicted:

- Relative path length.
- Relative sharp-turn count, including ties.

The predicted attributes are converted into textual evidence and provided to Qwen2-VL during inference.

### 2. Attribute Prediction Models

We compare two prediction architectures:

| Architecture | Description |
| --- | --- |
| Linear Classifier | Direct prediction from concatenated CLIP features |
| Two-Layer MLP | Nonlinear prediction using a hidden layer, ReLU activation, and dropout |

The final MLP configuration uses:

| Hyperparameter | Value |
| --- | --- |
| Input Dimension | 1,024 |
| Hidden Dimension | 128 |
| Activation | ReLU |
| Dropout | 0.2 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Weight Decay | 0.001 |
| Maximum Epochs | 200 |
| Early Stopping Patience | 20 |
| Random Seed | 42 |

Grouped training and validation splits are used to reduce descriptor overlap between the two development partitions.

Both final attribute prediction heads are selected using validation accuracy.

### 3. Qwen2-VL Reasoning

We use Qwen2-VL-7B-Instruct as the multimodal reasoning model.

Three prompting strategies are evaluated:

- **Direct Prompting:** directly selects the preferred path based on the scenario and visual input.
- **Step-by-Step Prompting:** encourages intermediate reasoning before making a decision.
- **Structured Prompting:** guides the model to evaluate scenario requirements and relevant path attributes before selecting a path.

The pretrained Qwen2-VL model remains frozen throughout the experiments.

### 4. Visual Scaffolding

Visual scaffolding separates the combined image into individual path views.

This approach investigates whether explicitly presenting the candidate paths improves spatial comparison without supplying ground-truth geometric descriptors.

### 5. Oracle Attributes

A separate oracle condition provides ground-truth relative geometric attributes to Qwen2-VL.

This diagnostic experiment evaluates the potential benefit of more accurate attribute information. Oracle attributes are not used as inference evidence in the learned-grounding conditions.

## Experimental Results

### Attribute Prediction Performance

The following results are obtained from the final validation set of 836 examples.

| Prediction Task | Majority Baseline | Linear Classifier | MLP |
| --- | ---: | ---: | ---: |
| Relative Path Length | 53.83% | 75.00% | **85.17%** |
| Relative Sharp-Turn Count | 65.07% | 69.50% | **75.36%** |

### MLP Evaluation Metrics

| Prediction Task | Validation Accuracy | Macro F1 |
| --- | ---: | ---: |
| Relative Path Length | 85.17% | 0.8503 |
| Relative Sharp-Turn Count | 75.36% | 0.7077 |

Compared with the linear classifiers, the MLP improves validation accuracy by:

- **10.17 percentage points** for relative path length.
- **5.86 percentage points** for relative sharp-turn count.

These results indicate that nonlinear prediction heads extract more useful geometric information from frozen CLIP representations than the evaluated linear classifiers.

### End-to-End VLM Performance

All eight conditions are evaluated on the same 1,050 test examples.

| Experimental Condition | Original Accuracy | Swapped Accuracy | Swap Consistency |
| --- | ---: | ---: | ---: |
| Direct | 51.05% | 50.48% | 23.24% |
| Step-by-Step | 49.33% | 53.05% | 13.05% |
| Structured | 50.38% | 50.19% | 20.19% |
| Direct + Scaffolding | 48.38% | 50.10% | 28.00% |
| Structured + Scaffolding | 47.43% | 47.14% | 27.90% |
| Direct + CLIP | 54.86% | 56.29% | 32.48% |
| **Structured + CLIP** | **59.14%** | **57.43%** | **57.90%** |
| Structured + Oracle | 66.29% | 68.10% | 74.00% |

Structured + CLIP achieves the strongest performance among the evaluated conditions that do not use ground-truth attributes as inference evidence.

### Statistical Analysis

We use exact paired McNemar tests to compare model correctness across matched test examples.

| Comparison | Accuracy Improvement | Statistical Significance |
| --- | ---: | --- |
| Direct vs. Direct + CLIP | +3.81 pp | Not significant after multiple-comparison correction |
| Structured vs. Structured + CLIP | +8.76 pp | p < 0.001 |
| Direct vs. Structured + CLIP | +8.10 pp | p < 0.001 before correction |

Adding learned CLIP attributes under structured prompting produces a net increase of 92 correct predictions.

The improvement remains statistically significant after multiple-comparison correction, subject to the assumptions of the paired statistical test.

### Model Robustness

We evaluate sensitivity to image ordering by swapping the positions of the two candidate paths.

Swap consistency measures whether the model selects the same underlying path before and after swapping, independently of whether the selection is correct.

| Condition | Swap Consistency |
| --- | ---: |
| Structured | 20.19% |
| Structured + CLIP | 57.90% |
| Structured + Oracle | 74.00% |

Adding learned attributes improves swap consistency by **37.71 percentage points**, suggesting reduced sensitivity to image ordering.

## Key Findings

- Learned CLIP attributes improve path selection accuracy under both direct and structured prompting.
- Structured prompting combined with learned visual grounding achieves the strongest non-oracle performance.
- Prompting alone does not demonstrate an accuracy improvement over direct prompting.
- Visual scaffolding alone does not improve original-layout accuracy in the evaluated configuration.
- Learned visual attributes improve decision consistency across image layouts.
- Oracle attributes provide additional improvement, indicating opportunities for more accurate geometric attribute prediction.

## Repository Structure

```text
Deep-Learning-Final-Project/
├── data/
├── docs/
├── examples/
├── notebooks/
├── results/
├── src/
│   ├── data.py
│   ├── grounding.py
│   ├── prompting.py
│   ├── visual_scaffolding.py
│   ├── evaluation.py
│   └── pipeline.py
├── tests/
├── inspect_dataset.py
├── requirements.txt
└── README.md
```

| Component | Description |
| --- | --- |
| `src/data.py` | Dataset loading, preprocessing, manifests, and image swapping |
| `src/grounding.py` | CLIP feature extraction, prediction-head training, and attribute inference |
| `src/prompting.py` | Qwen2-VL inference, prompt construction, and response parsing |
| `src/visual_scaffolding.py` | Separate path-image representations |
| `src/evaluation.py` | Accuracy and invalid-response evaluation |
| `src/pipeline.py` | Experiment execution, swap consistency, and statistical comparisons |
| `notebooks/` | Development notebooks and integrated experiments |
| `results/` | Experiment outputs and evaluation artifacts |
| `docs/` | Technical documentation and experimental records |
| `tests/` | Synthetic-data and fake-model tests |

## Installation

### Requirements

- Python 3.10 or 3.11 recommended
- PyTorch
- Hugging Face Transformers
- NumPy
- Pandas
- Scikit-learn
- Pillow
- CUDA-compatible GPU for full VLM inference

### Clone the Repository

```bash
git clone https://github.com/zoekrishtul/Deep-Learning-Final-Project.git

cd Deep-Learning-Final-Project
```

### Create a Virtual Environment

```bash
python -m venv .venv

source .venv/bin/activate
```

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

Install a hardware-compatible PyTorch build, followed by the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Experiments

### Kaggle Environment

The integrated pipeline can be executed using:

[notebooks/kaggle_pipeline.ipynb](notebooks/kaggle_pipeline.ipynb)

Recommended environment:

- GPU acceleration: Tesla T4 × 2
- Internet access enabled
- Sufficient storage for datasets, pretrained models, and experiment outputs

The notebook supports dataset downloading, grounding-model training, Qwen2-VL inference, and evaluation.

For the final experiment configuration, use:

| Setting | Value |
| --- | --- |
| Development Records | 4,125 |
| Test Examples | 1,050 |
| Experimental Conditions | 8 |
| Image Layouts | Original and Swapped |
| Batch Size | 8 |
| Decoding | Greedy |
| Model Precision | Float16 |

The integrated notebook may retain smaller development or milestone settings. Adjust the configuration to match the final experiment before running the complete benchmark.

### Pipeline Workflow

1. Download and preprocess the PathEval dataset.
2. Extract CLIP embeddings from paired path images.
3. Train and validate the attribute prediction heads.
4. Generate predicted attributes for the test set.
5. Load Qwen2-VL.
6. Execute the eight experimental conditions.
7. Repeat inference with swapped image layouts.
8. Calculate accuracy, swap consistency, and paired statistical comparisons.
9. Export predictions, configurations, and evaluation summaries.

Use a new output directory when changing experiment configurations to avoid mixing results from different runs.

### Software Testing

Run the repository's automated tests using:

```bash
python -m unittest discover tests -v
```

These tests validate pipeline behavior using synthetic examples and fake models. They do not independently establish real-model performance or GPU compatibility.

## Reproducibility

The final experiments evaluate matched test examples across all conditions.

For reproducibility, retain:

- Dataset manifests and sample IDs.
- Training and inference configurations.
- Model checkpoints and attribute predictions.
- Raw VLM responses.
- Accuracy and swap-consistency summaries.
- Paired statistical comparison results.
- Code revisions and dependency versions.

The recorded final code revision is `cb21296`.

Exact numerical reproduction may depend on pretrained model revisions, software versions, hardware configurations, and checkpoint availability.

Earlier milestone results are documented separately in [docs/milestone-results.md](docs/milestone-results.md) and should not be confused with the final benchmark.

## Limitations

Although the proposed approach improves performance on the evaluated test set, several limitations remain:

- Some development and test records share identical geometric descriptor signatures. Inspection also identified examples with identical path images across partitions. Therefore, the results do not establish generalization to unseen path geometries.
- The grounding module predicts only two geometric attributes rather than all available PathEval descriptors.
- The experiments focus on 2D path evaluation and do not establish performance on 3D environments.
- The study evaluates a single VLM architecture and one training split and random seed.
- Prediction confidence scores are not calibrated.
- The oracle condition uses ground-truth attributes and is intended for diagnostic comparison rather than practical deployment.

## Future Work

Potential extensions include:

- Constructing geometry-disjoint training and test splits.
- Extending visual grounding to additional geometric attributes.
- Improving prediction consistency under image swapping.
- Calibrating attribute prediction confidence.
- Evaluating additional vision-language models.
- Extending the framework to 3D path-planning environments.

## Conclusion

This project demonstrates that learned visual grounding can complement structured reasoning in vision-language models.

By integrating CLIP-based geometric attribute predictions with Qwen2-VL, we improve path selection accuracy from 50.38% to 59.14% and image-swap consistency from 20.19% to 57.90% under matched structured prompting conditions.

The findings highlight the potential of combining specialized visual prediction modules with general-purpose multimodal reasoning models. Further evaluation on geometry-disjoint datasets is needed to establish generalization.

## Technologies

- Python
- PyTorch
- CLIP ViT-B/32
- Qwen2-VL-7B-Instruct
- Hugging Face Transformers
- Scikit-learn
- NumPy
- Pandas
- Kaggle
- CUDA
- Git and GitHub

## References

1. Aghzal, M., Yue, X., Plaku, E., and Yao, Z. (2025). *Evaluating Vision-Language Models as Evaluators in Path Planning*. CVPR 2025.
   - [Paper](https://doi.org/10.1109/CVPR52734.2025.00646)
   - [Original Repository](https://github.com/MohamedAghzal/PathEval)
   - [Dataset](https://huggingface.co/datasets/maghzal/PathEval)

2. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*.
   - [Paper](https://proceedings.mlr.press/v139/radford21a.html)
   - [CLIP Model](https://huggingface.co/openai/clip-vit-base-patch32)

3. Wang, P., et al. (2024). *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution*.
   - [Paper](https://arxiv.org/abs/2409.12191)
   - [Qwen2-VL Model](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)

## Acknowledgments

This project was developed as part of CS 5787 Deep Learning at Cornell University.

We acknowledge the original PathEval authors and the developers of CLIP and Qwen2-VL for providing the datasets, pretrained models, and research foundations used in this project.

Upstream code, datasets, and pretrained models remain subject to their respective licenses and usage terms.
