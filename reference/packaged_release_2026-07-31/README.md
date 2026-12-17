# RPET: Residual Physics-Embedded Transformer

RPET is a physics-enhanced Transformer framework for reconstructing two-dimensional
incompressible Navier–Stokes flow fields from sparse observations. The maintained
implementation targets the cylinder-wake benchmark and predicts velocity and pressure
`(u, v, p)` from space-time coordinates `(x, y, t)`.

The repository supports three controlled modes:

- **`residual`** — known physics attention plus a learned missing-physics correction.
- **`physics`** — known physics attention without the learned residual correction.
- **`pure`** — data-driven model without the known-physics attention bias.

A standard feedforward PINN baseline and optional Reynolds-number estimation are included.

## Repository layout

```text
RPET-GitHub/
├── src/rpet/                 Maintained Python package
│   ├── train_rpet.py         Canonical RPET/PET/pure training entry point
│   ├── train_pinn.py         PINN baseline training entry point
│   ├── pet_model.py          PET architecture and physics-biased attention
│   ├── rpet_model.py         Residual attention and missing-physics modules
│   ├── pinn_model.py         Feedforward PINN baseline
│   ├── rpet_utils.py         Residual Navier–Stokes helpers
│   └── utils.py              Data loading, PDE residuals, metrics, and plots
├── scripts/                  Convenience wrappers and multi-seed runner
├── examples/cylinder_wake/   Reproducible command examples
├── tests/                    CPU smoke/unit tests
├── docs/                     Architecture notes and representative figures
├── data/raw/                 Local dataset location; data are not committed
├── results/                  Generated metrics and figures; ignored by Git
├── checkpoints/              Generated model checkpoints; ignored by Git
└── legacy/                   Archived historical experiment scripts
```

## Installation

Python 3.9 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e .
```

For development and tests:

```bash
pip install -e ".[dev]"
pytest
```

## Dataset

Place the cylinder-wake MATLAB file at:

```text
data/raw/cylinder_nektar_wake.mat
```

`CylinderWakeData` expects the following MATLAB variables:

| Key | Expected shape | Description |
|---|---:|---|
| `U_star` | `(N, 2, T)` | Velocity components `(u, v)` |
| `p_star` | `(N, T)` | Pressure |
| `t` | `(T, 1)` | Time coordinates |
| `X_star` | `(N, 2)` | Spatial coordinates `(x, y)` |

Datasets and model binaries are intentionally excluded from Git. Store large files in an
external dataset repository, release asset, object store, or Git LFS rather than normal Git.

## Train RPET

```bash
rpet-train \
  --data_path data/raw/cylinder_nektar_wake.mat \
  --device cuda \
  --mode residual \
  --Re 100 \
  --n_train 500 \
  --n_colloc 5000 \
  --steps 20000 \
  --out_dir results/rpet_certain \
  --save_path checkpoints/rpet_certain/ckpt.pt
```

Equivalent module command:

```bash
python -m rpet train-rpet --help
```

## Train comparison modes

PET with known physics only:

```bash
rpet-train --data_path data/raw/cylinder_nektar_wake.mat --mode physics --Re 100
```

Pure data-driven mode:

```bash
rpet-train --data_path data/raw/cylinder_nektar_wake.mat --mode pure --Re 100
```

PINN baseline:

```bash
rpet-pinn \
  --data_path data/raw/cylinder_nektar_wake.mat \
  --device cuda --Re 100 \
  --n_train 500 --n_colloc 5000 --steps 20000 \
  --out_dir results/pinn_certain \
  --save_path checkpoints/pinn_certain/ckpt.pt
```

## Estimate the Reynolds number

```bash
rpet-train \
  --data_path data/raw/cylinder_nektar_wake.mat \
  --mode residual --estimate_Re \
  --true_Re 100 --Re_init 20 --Re_min 1 --Re_max 300 \
  --lr_Re 1e-3
```

The learned Reynolds number is constrained to `[Re_min, Re_max]` with a sigmoid
parameterization, and viscosity is computed as `nu = 1 / Re`.

## Multi-seed experiments

```bash
chmod +x scripts/run_multiseed.sh
DATA=data/raw/cylinder_nektar_wake.mat DEVICE=cuda scripts/run_multiseed.sh
```

Summarize generated metric files:

```bash
rpet-aggregate --root results/multiseed
rpet-results-table --root results/multiseed
```

## Outputs

Training writes checkpoints, NumPy metric dictionaries, reconstruction figures, training
curves, and Reynolds-number estimation plots. The generated directories are ignored by Git;
only representative documentation figures are committed.

## Reproducibility notes

- Set `--seed` explicitly for each run.
- Use the same dataset file, training points, collocation points, evaluation time index,
  and optimization budget for model comparisons.
- Record the exact PyTorch/CUDA environment and GPU model with published results.
- Use `--device cpu` for debugging and smoke tests; full experiments are designed for a GPU.

## Publishing to GitHub

```bash
git init
git add .
git commit -m "Initial RPET repository"
git branch -M main
git remote add origin git@github.com:YOUR_USERNAME/RPET.git
git push -u origin main
```

## Citation

Repository citation metadata are provided in [`CITATION.cff`](CITATION.cff). Update the
publication title, venue, DOI, and author list before creating a public release.

## License

The current repository is distributed as **all rights reserved** because an open-source
license was not specified. Replace [`LICENSE`](LICENSE) with MIT, BSD-3-Clause, Apache-2.0,
or another selected license before presenting the project as open source.
