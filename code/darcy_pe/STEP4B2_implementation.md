# Step 4B-2 implementation (12 matched runs)

## Approved decisions (not changed by the code)
| Config | Method | Physics form | w_pde |
|---|---|---|---|
| A | PET | strong, all interior nodes | 1e-6 |
| B | PET | projected strong | 3.5e-4 |
| C | PET | weak | 3.5e-4 |
| D | R-PET, zero-mean correction | strong | 1e-6 |
| E | R-PET, zero-mean correction | projected strong | 3.5e-4 |
| F | R-PET, zero-mean correction | weak | 3.5e-4 |

f_init 0.936 and 2.0, seed 0, 60 epochs (6180 updates). Total loss = data + boundary + w_pde * (residual + 1e-4 * mean(delta_c^2)). float32 training, float64 diagnostics, no autocast, tf32 off.

## What is new
- D10 (F only): the correction network is evaluated on all nodes; the weighted mean is removed over the whole domain with the weak quadrature. The penalty stays on interior nodes (D11). D and E are unchanged.
- Everything else follows the Step 2/3 protocol: same model initialisation, data, sensors, batch order (reproduced from the same DataLoader generator), AdamW groups, warm-up and cosine schedule, network-only gradient clipping at 1.0, two random physics samples per microbatch.

## Files
`step4b2_physics.py` objective; `step4b2_diag.py` measurements; `step4b2_verify.py` checks before training; `step4b2_train.py` one run; `run_pe_plan_step4b2.sh` launcher; `collect_pe_plan_step4b2.py` validation and archive; `test_step4b2.py` CPU smoke test.

## Safety rules in the code
A run stops on: a failed verification check; wrong checkpoint/data/torch; initial weights, correction initialisation or predictions differing from the Step 2/3 record; batch order differing from calibration; epoch-0 physics gradients differing from calibration by more than 1e-4 (relative); non-finite loss or gradient; non-float32 physics. It never stops or changes because of scientific performance.

Resume: state is saved after every epoch; a stopped run continues from the last finished epoch (same code and arguments only). Interrupted before epoch 1 finished: RESTART=1 moves the folder aside.

## Recorded diagnostics
- Every update (`updates.csv`): losses, raw penalty L_delta and weighted penalty, pre- and post-clipping norms, clipped flag, module gradient norms, raw and weighted log_f gradient, log_f update, f, correction RMS / max / weighted mean, sum_k B_k C_k identity.
- Every epoch (`history.csv`): f and its change, learning rates, fraction of clipped updates, time, peak GPU memory, hash of the physics sample picks.
- Epochs 0, 1, 3, 5, 6, 10, 15, ..., 60: `diagnostics.csv` (val and train subset: pressure errors, unobserved, interface, boundary pressure, source estimates, residual before/after correction, raw and centred correction statistics, true-field versions), `source_estimates.csv` (error of the mean and mean absolute individual error for strong, no-jump, projected and weak incl. G, L35, L20), `grad_diag.csv` (4 fixed update groups = calibration batches 0-3, eval and train/dropout mode), `model_diag.csv`.
- Final frozen checkpoint: val, test, train subset, full train (`result.json`, `final_per_field.csv`, `final_source_estimates.csv`).

Note: the learned source is `learned_f`; every other source number is a post-training estimate. Test values are only in the final results and are not used for any selection.
