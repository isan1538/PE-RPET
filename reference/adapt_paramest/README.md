# ADAPT vs PET — Parameter Estimation

Treats viscosity ν as unknown and compares **PET** (no Δ) vs **ADAPT** (Δ + R_s + R_l + R_o)
in their ability to recover ν_true under model misspecification.

## Files

| File | Purpose |
|---|---|
| `model.py`         | PAT backbone (unchanged — copied from your tree). |
| `utils.py`         | `CylinderWakeData` loader (unchanged). |
| `train_paramest.py` | Training script. ν is now a learnable scalar. Adds `--delta_on / --delta_off`, `--nu_init`, `--nu_lr`, `--miss_strength`. |
| `compare_paramest.py` | Driver: runs PET then ADAPT with identical settings and saves results. |
| `plot_paramest.py` | Produces 5 figures, including the headline **ν̂(step)** trajectory. |

## Key concepts

The model wraps three learnables: backbone θ, optional Δ-net φ, and a scalar viscosity ν̂ = softplus(ρ).
The PDE residual the model minimises is

```
‖ F(u; ν̂) + f + Δ ‖² + ‖ ∇·u ‖²
```

where:
* `F(u; ν)` is the momentum residual of incompressible 2D NS;
* `Δ(x,y,t)` is the structured discrepancy field (zero in PET mode);
* `f(x,y,t)` is an **injected, model-unknown forcing** activated by `--miss_strength > 0`,
  designed to create the parametric ambiguity ADAPT is meant to resolve.

For ADAPT, the orthogonality regularizer

```
R_orth = ( ⟨ Δ_u , −Lap(u) ⟩ )² + ( ⟨ Δ_v , −Lap(v) ⟩ )²
```

forces Δ to live in the complement of the −Lap(u) direction (which is ∂F/∂ν),
preventing Δ from absorbing the ν degree of freedom. ν̂ then identifiably
recovers ν_true even with `f ≠ 0`.

## Usage

```bash
# Clean problem  (miss_strength=0):  both should recover ν
python compare_paramest.py \
    --data_path ../cylinder_nektar_wake.mat \
    --device cuda --out_dir ./paramest_out_clean \
    --steps 3000 --nu_init 0.005

# Misspecified problem  (the headline experiment):
#   PET drifts ν̂ to absorb f;  ADAPT keeps ν̂ near ν_true
python compare_paramest.py \
    --data_path ../cylinder_nektar_wake.mat \
    --device cuda --out_dir ./paramest_out_miss \
    --steps 6000 --nu_init 0.005 --miss_strength 0.1 \
    --k_warm 1000 --k_ramp 2000 --lam_o_max 1.0
```

Toggle the Δ branch explicitly with `--delta_on` (ADAPT, default) or `--delta_off` (PET).
The comparison driver does both for you.

## Output

```
paramest_out/
├── pet_eval.npz             snapshot truth, prediction, residuals, ν̂
├── adapt_eval.npz           ditto + Δ field
├── pet_history.npz          training curves incl. ν̂ trajectory
├── adapt_history.npz        ditto
├── summary.json             headline metrics
└── figures/
    ├── 01_nu_trajectory.png  ← THE headline figure (★)
    ├── 02_reconstruction.png  u/v/p truth vs PET vs ADAPT + abs errors
    ├── 03_delta_field.png    ADAPT's Δ overlaid on injected f (sanity check)
    ├── 04_training_curves.png  loss, eval MSE, clean PDE, |Δ|
    └── 05_metrics_bar.png    grouped log-scale metric bars
```
