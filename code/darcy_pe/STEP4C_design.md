# Step 4C design: three Darcy experiments before Step 5

Approved plan: ChatGPT/Ehsan, 2026-12-23. This file describes the implementation. It contains no results.

## Hypotheses
- **A (seeds):** the gain from projected physics is reproducible across training seeds, and the constrained correction keeps f identifiable.
- **B (source values):** the method recovers different unknown source strengths and does not simply drift to 1.
- **C (missing physics):** when the assumed equation is incomplete, constrained R-PET learns the missing term while still estimating f.

## Mathematics
L_h(u) = -div_h(a grad_h u) (5-point scheme, harmonic faces). 46 test functions v_k (G, L35, L20).
A_k = h^2 sum_i v_k(i) L_h(u)_i, B_k = h^2 sum_i v_k(i), C_k = h^2 sum_i v_k(i) delta_i.

| Kind | Model | Residual | Physics weight |
|---|---|---|---|
| A | PET strong | mean (L_h u - f)^2 | 1e-6 |
| B | PET projected | sum (A_k - f B_k)^2 / sum B_k^2 | 3.5e-4 |
| D | constrained R-PET strong | mean (L_h u - f + delta_c)^2 | 1e-6 |
| E | constrained R-PET projected | sum (A_k - f B_k + C_k(delta_c))^2 / sum B_k^2 | 3.5e-4 |
| U | unrestricted R-PET projected | sum (A_k - f B_k + C_k(delta))^2 / sum B_k^2 | 3.5e-4 |

delta_c = delta - sum_j W_j delta_j / sum_j W_j with W_i = sum_k B_k v_k(i), which gives sum_k B_k C_k = 0.
Penalty inside the physics loss: 1e-4 * mean(delta_c^2) (D, E) or 1e-4 * mean(delta^2) (U).

## Common protocol (same as Step 4B-2)
60 epochs, 6180 updates, AdamW, lr 5e-5, source lr 5e-3, f = exp(log f), 1000 sensors (seed 123), data and boundary
weights 1, batch 4 x 2 accumulation, 2 physics fields per batch, full domain, float32 training, float64 diagnostics,
same pretrained PET checkpoint, no selection on validation or test (final-epoch model).

## Experiment A: 40 runs, 32 new
Kinds A, B, D, E; seeds 0-4; f_init 0.936 and 2.0; f_true = 1.
**Label: fine-tuning seed robustness with a fixed pretrained model** (not independent pretraining).
The seed changes batch shuffle, dropout, physics-field picks and correction initialisation. Sensors, splits and the
pretrained backbone are fixed. All dropout is in the PET network (the correction networks have none) and the model is
built in a forked random stream, so within one seed PET and R-PET draw identical random numbers (checked).

The eight seed-0 runs of Step 4B-2 are reused only if all of these hold (`reuse_manifest.json`): complete, same
configuration, weights, data, checkpoint, torch version and batch order, checkpoint file unchanged, and a GPU replay of
epoch 1 with the new trainer matches the saved updates (losses within 2 %, f within 2e-4). If a run fails this, it is
trained again in step_4C_A; the old folder is not touched.

Statistics: per seed values, mean, sample sd, median, min, max, t-based 95 % interval (assumes independent, roughly
normal seed results; n = 5 cannot test this), paired differences A-B, D-E, A-D, B-E per initial value, and
S_f = |f(2.0) - f(0.936)| per seed.

## Experiment B: 24 runs (seed 0)
f_true in {0.25, 0.5, 1, 1.5, 2, 3}; models B and E; f_init 0.4 and 2.5 for every source. Seeds 1, 2 only when authorised.
Data: u_target = c * u_original (linearity of -div(a grad u) = f). Every stored pressure is scaled, including observations
and boundary values (not forced to zero). The original normalisation scale is used for every c. The source value is
never a model input. **These are rescaled data, not independent simulations; discretisation error and boundary
discrepancy scale with c.** The boundary loss target stays zero, as in the protocol.
A frozen pretrained-PET baseline is evaluated first (no training). Its residual columns are evaluated at f_true,
which is evaluation only.

## Experiment C: 24 runs (seed 0)
True: -div(a grad u) = 1 + eps q. Assumed: -div(a grad u) = f. eps in {0, 0.1, 0.25, 0.5}; models B (PET), U, E;
f_init 0.936 and 2.0. q: sin(2 pi x) sin(2 pi y) on interior nodes, minus its W-weighted mean, divided by its interior RMS.
So sum_i W_i q_i = 0 and RMS(q) = 1: eps is both the absolute RMS amplitude and the value relative to f_true = 1.

**Identifiability assumption:** the missing term is separable from f only because it has no component along the
constrained direction (zero W-weighted mean). A missing term with a constant part cannot be uniquely split between f
and delta without extra information.

Data (`step4c_darcy_solver.py`, float64 sparse solver, scipy): u_eps = u0 + eps * uq with zero boundary values.
The eps = 0 comparator comes from the same solver, not from the original data set (the difference is recorded).
**Controlled same-discretisation experiment:** the solver uses the same stencil as the training operator, so this does not
prove physical generalisation. A refined-grid comparison (factor 2 and 4) is written for 4 fields.
The training loader reads only permeability and pressure; q and eps are in a separate evaluation-only file.

Correction target: delta_true = -eps q. Recovery metrics (RMSE, relative L2, Pearson, amplitude ratio, projected error)
for the raw and the applied correction, on predicted pressure and on true pressure (diagnostic only), plus the
comparison with -(L_h u_hat - L_h u_true), which is what the correction would be if it only absorbed pressure error.
Undefined ratios (eps = 0) are left empty, never 0. Maps: validation field 0, test fields 0, 1, 2.

## Optional experiments (not in any default command; need approval)
- **Nonzero weighted mean:** q + OFFSET, data in `generated_data_nonorthogonal/`, runs in `step_4C_C_nonorthogonal/`.
  OFFSET has no default; it must be chosen by ChatGPT/Ehsan.
- **Independent pretraining seeds:** only if another PET data-stage checkpoint trained with the same protocol exists.
  It was not checked whether one exists on the server.

## Files
`step4c_common.py`, `step4c_train.py`, `step4c_diagnostics.py`, `step4c_drive.py`, `step4c_darcy_solver.py`,
`step4c_verify.py`, `step4c_multiseed.py`, `step4c_source_scaling.py`, `step4c_missing_physics.py`,
`collect_step4c.py` (+ `_a`, `_b`, `_c`), `run_step4c_{a,b,c}.sh`, `run_step4c_common.sh`, `test_step4c.py`.
Outputs: `runs_new/pe_plan/step_4C_{A,B,C}/`, archives in `runs_new/pe_plan/_collected/`.
