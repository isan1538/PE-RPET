# Reproducibility checklist

Record the following for every reported experiment:

- Git commit hash and repository version.
- Dataset checksum and train/evaluation sampling policy.
- Mode, Reynolds number, and whether parameter estimation is enabled.
- Random seed, training/collocation sizes, optimizer, learning rates, and step count.
- Architecture dimensions: layers, heads, embedding width, dropout, and residual hidden width.
- All data, pressure, PDE, continuity, and residual regularization weights.
- Hardware, CUDA version, PyTorch version, and measured training time.
- Evaluation time index, residual batch size, and metric aggregation procedure.

For comparisons, keep every item fixed except the model-specific architecture and explicitly
justified optimizer settings.
