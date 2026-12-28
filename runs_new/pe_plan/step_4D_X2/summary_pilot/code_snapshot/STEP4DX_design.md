# Step 4D-X: physics-guided cross-attention in PE-RPET

Added before Step 4D-3. Steps 4D-3 to 4D-6 (and the learning-rate check proposed after 4D-2) are **pending, not cancelled**.
No production run has been started by Claude. Results are for ChatGPT and Ehsan to interpret.

## 1. In simple words

The network reads 1000 sensor values and then answers "what is the pressure at this point?".

- Inside the reader, sensors talk to each other (**self-attention**). All PE-RPET runs so far already push this with a physics
  term (the Green-function bias).
- When the network answers for one point, that point looks at the sensors (**cross-attention**). In PE-RPET this step had no
  physics term. It was switched off.
- The earlier R-PET project switched it on and got about 8.5 % lower test error. Step 4D-X switches the same code on here and
  checks whether it helps.

This is **not** the same as the equation correction. Cross-attention changes *which sensors the network listens to*. The
equation correction adds a *missing term to the Darcy equation* after the pressure is predicted. They can be used together.

## 2. Math

Self-attention (unchanged): `softmax(Q_s K_s^T/sqrt(d) + Gamma_self) V_s`.

Cross-attention (new switch): `softmax(Q_q K_s^T/sqrt(d) + Gamma_cross) V_s`, with

1. Coarse 24 x 24 Dirichlet operator `A_c` of `-div(a grad p)` with harmonic face permeability.
2. `G = P_q A_c^{-1} P_s^T` (`P_q`, `P_s`: bilinear interpolation at query and sensor positions).
3. Per query row: `z = log(max(G, 1e-6 * row max))`, subtract the row mean, scale to unit RMS.
4. `Gamma_cross = 0.5 * z`. A query on the boundary has `G = 0` everywhere and gets zero bias.
5. The same bias is added to all 8 heads, before the softmax. There is no new trainable number.

Two variants:

- **constant**: `a = 1` everywhere. It only tells the network about geometry and the zero boundary.
- **sensor**: `a` on a coarse node = permeability of the nearest sensor (geometric mean if tied). The full permeability field
  is never used to build the bias.

With uniform permeability the two give the same bias, because step 3 removes the overall scale.

## 3. Old mechanism and new use

`code/darcy_pe/rpet_darcy/models.py` is a byte copy of R-PET `code/darcy/src/models.py` (commit `ebd0e78`,
SHA-256 `4feb23ab...`). `CoarseGreenBias` and `CrossAttention` are used **unchanged**. `step4dx_models.py` only switches the
existing module on.

| Setting | R-PET validated runs (`darcy_cross_green_confirm`, 3e27a1c / 4c7e338) | PE-RPET 4D-X |
|---|---|---|
| Bias strength / grid / floor | 0.5 / 24 / 1e-6 | same |
| Starting checkpoint | `full/darcy/nobs_1000/pet_data/pet/seed_k/best.pt` | same file, seed 0 |
| **Self-attention multiplier** | **alpha = 2.0 (m = 4)** | **alpha = 0.5 (m = 1)**, as in all PE-RPET runs |
| Physics loss | none (`w_pde = 0`, data + boundary only) | projected strong residual, `w_pde = 3.5e-4`, unknown source f |
| Residual corrections | both off | off in XA-XC, both on in XD-XF |
| Epochs / LR floor | 150 / 0.2 | 60 / 0.02 |
| Precision | fp16 + EMA | float32, no EMA |
| Seeds | 0-4 | 0 |

Recorded R-PET test results (5 seeds, 103 fields): sensor bias vs none -8.53 % relative L2, constant vs none -8.05 %, sensor vs
constant -0.51 %; PDE residual +7.39 % (sensor vs none). So most of the gain came from **geometry**, and only a little from
**permeability**.

Because the settings above differ, the old gain is **not** guaranteed to appear here.

## 4. Experiments

| Name | Self bias | Cross bias | Corrections |
|---|---|---|---|
| XA | on | none | off (original PET) |
| XB | on | constant | off |
| XC | on | sensor | off |
| XD | on | none | on (constrained R-PET) |
| XE | on | constant | on |
| XF | on | sensor | on |

- **X1** (no training): the pretrained checkpoint, all six, strengths 0 / 0.1 / 0.25 / 0.5, f = 1, val and test. 24 evaluations.
  At this checkpoint the corrections are zero, so XD-XF predict exactly like XA-XC. The old R-PET pilot also showed that a newly
  switched-on bias first makes a finished model **worse**, until training adapts. So a worse XB/XC in X1 is expected and is not
  a verdict.
- **X2** (joint training): six models x four strengths x f_init {0.936, 2.0}, seed 0 = 48 runs.
  `pilot` = 12 runs at strength 0.5. `all` = all 48, keeping the pilot.
  XA and XD are the Step 4C-C PET and constrained R-PET runs. They are reused only if the verification replays their first epoch
  within tolerance; otherwise they are trained again. `FRESH_CONTROLS=1` forces new XA/XD runs (16 more in `all`, 4 in the pilot).
- **X3** (optional, not authorised): XA, XC, XD, XF at strength 0.5, both starts, 1000 / 500 / 250 / 100 / 50 nested sensors
  (the 4D-5 sensor sets), plus frozen baselines. The network accepts any number of sensors, so no compatibility change was needed.

All training settings are those of Step 4C-C. No weight was recalibrated. Gradient ratios before any update are saved for the
12 pilot configurations.

## 5. What is measured

- `step4dx_diagnostics.py`: every model, trained or reused, is evaluated with the same code: pressure errors (all / observed /
  unobserved / boundary / interface), source estimates, residuals, correction recovery (applied and raw, with predicted and, as a
  diagnostic only, true pressure), null-space split, inference time, memory.
- `step4dx_attention.py`: per head entropy, largest weight, effective number of sensors, content-logit RMS, bias RMS, their
  ratio, attention with and without the bias for the same q/k/v, distance of attended sensors, sensor-vs-constant bias
  difference. Saved at epochs 0, 1, 3, 5, 6, 10, then every 5. Attention maps for three fixed query points (smooth,
  permeability interface, near boundary) chosen from the permeability only.
- Training: gradient norms of cross-attention projections, self-attention projections and both corrections at every update;
  a counter that stops the run if any training pass lacks the bias.

Per-epoch attention history and projection gradient norms do **not** exist for reused Step 4C-C runs (XA, XD). Use
`FRESH_CONTROLS=1` if ChatGPT needs them.

## 6. Verification map (request section 16)

| Item | Where |
|---|---|
| 1 same mechanism as the successful one | file hash check; settings table above |
| 2 disabling reproduces PET | verify "XA with the switch off"; test: XA = Step 4C trainer bit for bit |
| 3 strength 0 = ordinary attention | verify; test: XB with strength 0 trains exactly like XA |
| 4, 5 constant vs sensor | verify (real two-valued and uniform permeability) |
| 6 shapes, 7 chunking, 8 before softmax | verify |
| 9 gradients, 13 source trainable | verify |
| 10, 11 no leakage, hidden forcing unused | verify (permeability away from sensors changes nothing; training keys) |
| 12 zero-mean identity | verify |
| 14, 15 same backbone, batches, sensors | verify, trainer checks, collector |
| 16 diagnostics harmless, 17 save/resume | `test_step4dx.py` |
| 18 CPU smoke test of all six | `test_step4dx.py` |
| 19 GPU environment | launcher preflight (torch 2.6.0+cu124, `.venv-gpu`) |
| 20 old results untouched | only new files; new folders `step_4D_X1..3` |

CPU tests use a tiny untrained stand-in model. They check code, not science, and are **not** GPU verification.
