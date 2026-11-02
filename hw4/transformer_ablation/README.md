# Transformer attention and position ablation

Completed 100-epoch results and interpretation: [RESULTS.md](RESULTS.md).

This directory compares three variants of the original `MyConvTFVQVAE`, now
archived in `reference_models.py` after the Notebook model was simplified:

| Variant | Heads | Positional encoding |
| --- | ---: | --- |
| `heads4_position` | 4 | Learned, enabled |
| `head1_position` | 1 | Learned, enabled |
| `heads4_no_position` | 4 | Disabled |

## Notebook usage

The current Notebook model is fixed to one head without positional encoding
and is created with `MyConvTFVQVAE()`. To reproduce the earlier single-head
variant **with** positional encoding or load its saved weights, import the
archived class instead (working directory `hw4/`):

```python
from transformer_ablation.reference_models import MyConvTFVQVAE as ReferenceTFVQVAE

tf_model = ReferenceTFVQVAE(nhead=1, use_position=True).to(device)
```

The archived model defaults to four heads with positional encoding. A different head
count changes how the 32-dimensional representation is divided, not the
attention projection parameter count. Disabled positional weights are retained
but frozen and excluded from the forward pass so all variants consume the same
initialization random draws and have identical initial state tensors.

## Run

From the repository root, with the `MathModel` environment and existing MNIST
files under `hw4/data/`:

```bash
conda run -n MathModel python hw4/transformer_ablation/run_experiments.py --self-check
conda run -n MathModel python hw4/transformer_ablation/run_experiments.py
```

The script uses the archived model classes and extracts plotting helpers from
the Notebook without executing its dataset or training cells. The full experiment
uses 60,000 training images, 100 epochs, batch size 256, Adam with learning rate
`4e-5`, L1 + codebook MSE + commitment MSE, and temperature annealing from 1.0
to 0.5. Each variant starts from identical state tensors (seed 42), gets the
same shuffled data order (seed 42), and uses a separately reset Gumbel sampling
seed (142). Deterministic PyTorch algorithms are enabled. Each variant is
trained independently from scratch; existing Notebook weights are not reused.

An optional small smoke run can use a separate output directory:

```bash
conda run -n MathModel python hw4/transformer_ablation/run_experiments.py --epochs 2 --limit-train 1024 --output /tmp/opencode/transformer-ablation-smoke
```

## Evaluation and outputs

- `metrics.csv` and `summary.json`: deterministic top-score reconstruction
  metrics on all 10,000 test images, active code count, perplexity, largest
  code share, parameter counts, training time, settings and source hash.
- Each variant directory: `history.json`, `weights.pt`, the first training
  sample for digits 0-9, and codebook usage/PCA figures and statistics.
- `training_and_test.png/.pdf`: training reconstruction curves and test L1.
- `digits_comparison.png` and `noisy_five_comparison.png`: identical inputs
  across all three variants, with fixed Gaussian noise of standard deviation
  `5/255` for the first digit 5.
- `codebook_comparison.png/.pdf`: the same 256 fixed test images for every
  variant, with shared heatmap color limits. PCA is fit separately for each
  model and cannot be interpreted as a shared coordinate system.

Training code counts include Gumbel sampling; evaluation and heatmap counts
use deterministic selections. Full-test metrics and 256-image diagnostic
metrics intentionally describe different sample sizes. Each model has one
initialization in this experiment, so numerical differences are exploratory
and do not establish statistical significance.
