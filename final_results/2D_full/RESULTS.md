# Final results: PathEval 2D test set

All 8 conditions on all 1,050 2D test examples, on the original images and with the left and right halves
swapped (16,800 answers). Every run used the same examples, the same code (`main` at `cb21296`), and the same
model settings (Qwen2-VL-7B-Instruct, float16, greedy decoding). No answer was invalid.

## Main table

| Condition | Accuracy | Acc. swapped | Consistent | Picks Path 2 | Invalid | vs direct (+/-) | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `direct` | 51.0% | 50.5% | 23.2% | 82% | 0.0% |  |  |
| `step_by_step` | 49.3% | 53.0% | 13.0% | 27% | 0.0% | +328 / -346 | 0.513 |
| `structured` | 50.4% | 50.2% | 20.2% | 18% | 0.0% | +340 / -347 | 0.819 |
| `direct+scaffold` | 48.4% | 50.1% | 28.0% | 73% | 0.0% | +145 / -173 | 0.130 |
| `structured+scaffold` | 47.4% | 47.1% | 27.9% | 37% | 0.0% | +270 / -308 | 0.124 |
| `direct+clip` | 54.9% | 56.3% | 32.5% | 83% | 0.0% | +128 / -88 | 0.008 |
| `structured+clip` | 59.1% | 57.4% | 57.9% | 36% | 0.0% | +331 / -246 | <0.001 |
| `structured+oracle` | 66.3% | 68.1% | 74.0% | 36% | 0.0% | +366 / -206 | <0.001 |

- **Accuracy / Acc. swapped / Invalid:** from Zoe's `evaluate()` (`src/evaluation.py`), original and swapped images.
- **Consistent:** share of examples where the same underlying path is chosen in both layouts.
- **Picks Path 2:** how often the model answers "Path 2" on the original images (labels are about 50/50).
- **vs direct (+/-), p:** examples this condition gets right that `direct` gets wrong, and the reverse;
  two-sided exact McNemar test on the original images.

## Pairwise comparisons (original images, exact McNemar test)

| Comparison | Question | Accuracy | Wins / losses | p |
| --- | --- | --- | --- | --- |
| `direct` -> `step_by_step` | Reasoning in general | 51.0% -> 49.3% | +328 / -346 | 0.513 |
| `step_by_step` -> `structured` | Task structure beyond generic reasoning | 49.3% -> 50.4% | +213 / -202 | 0.624 |
| `direct` -> `structured` | Total effect of structured prompting | 51.0% -> 50.4% | +340 / -347 | 0.819 |
| `direct` -> `direct+clip` | Grounding alone | 51.0% -> 54.9% | +128 / -88 | 0.008 |
| `structured` -> `structured+clip` | Grounding, with structured reasoning | 50.4% -> 59.1% | +245 / -153 | <0.001 |
| `direct+clip` -> `structured+clip` | Structured reasoning, given hints | 54.9% -> 59.1% | +309 / -264 | 0.066 |
| `structured+clip` -> `structured+oracle` | Perfect vs learned hints | 59.1% -> 66.3% | +165 / -90 | <0.001 |
| `direct` -> `direct+scaffold` | Scaffolding alone | 51.0% -> 48.4% | +145 / -173 | 0.130 |
| `structured` -> `structured+scaffold` | Scaffolding, with structured reasoning | 50.4% -> 47.4% | +149 / -180 | 0.098 |

## Files

| File | Contents |
| --- | --- |
| `comparison.csv`, `comparison.json` | The main table, one row per condition |
| `pairwise.csv`, `pairwise.json` | The pairwise comparisons above |
| `<condition>_2D[_swapped].jsonl` | Every answer: prediction, raw model output, label |
| `<condition>_2D[_swapped].jsonl.config.json` | Exact settings, prompt template and sample IDs of each run |
| `attributes_test.jsonl` | CLIP hints for every test example (original and swapped) |
| `grounding.pt`, `grounding_comparison.json` | Trained CLIP heads and their validation results |

## How to reproduce the tables

From the repository root (no GPU needed):

```sh
git fetch origin final-results
git worktree add ../final-results origin/final-results
python -m src.pipeline report --results-dir ../final-results/final_results/2D_full
```

The pairwise table uses `src.pipeline.mcnemar_exact` on the same files, for each pair of conditions listed.
