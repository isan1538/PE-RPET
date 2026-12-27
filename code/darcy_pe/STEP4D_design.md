# Step 4D: can R-PET discover the missing physics?

Status: implemented and smoke-tested on CPU. Not verified on GPU. No production run has been launched.

## Conventions

Model equation `-div(a grad u) - f + delta = 0`, true source `f = 1`, so `delta_true = f - L_h[a] u_true`
(`= -eps q` for the additive forcing). Projections `C = P delta`, `P_ki = h^2 v_k(i)`, `B = P 1`, `W = P^T B`,
centring `H = I - 1 W^T/(W^T 1)`, so `M = P H = (I - B B^T/B^T B) P`: `rank M = rank P - 1` and `B^T M = 0`
(the zero-mean correction cannot shift the source estimate). Physics objective unchanged from Step 4C:
`sum_k (A_k - f B_k + C_k)^2 / sum_k B_k^2 + w_reg mean(delta_c^2)`, weighted by `w_pde`.

## Stages

| Stage | Hypothesis tested | Trains | Runs |
|---|---|---|---|
| 4D-1 | the 46 projections cannot determine the spatial correction | nothing | analysis |
| 4D-2 | pressure error and joint optimisation block correction learning | correction network only (pressure, f frozen) | 16 + 1 supervised oracle |
| 4D-3 | an unrestricted field has too many unseen degrees of freedom | PET + structured coefficients + f | 12 new |
| 4D-4 | the calibrated weight is too small | as 4D-3, chosen basis | weight or regularisation study |
| 4D-5 | dense observations let PET absorb the missing physics | PET, R-PET, structured | 30 |
| 4D-6 | recovery generalises to other mechanisms | as 4D-5 | per mechanism 12 |

## Choices made while implementing (please review)

1. **Coefficient learning rate** `LR_COEF = 5e-3`, the source parameter's rate (no weight decay, not clipped).
   The spec does not give one. The network rate (5e-5) limits each coefficient to about 0.2 of total movement over
   6180 updates, less than the size needed for the target. 4D-2 and the neural correction keep 5e-5.
2. **Fourier basis contains the original missing term.** Integer modes with |k| <= 2 include
   `sin 2 pi x sin 2 pi y` (as a difference of two cosines). This favours Fourier on C1; no single basis
   function equals it, and Legendre and B-spline do not contain it exactly.
3. **Basis sizes**: Fourier 24, Legendre 20, B-spline 24 (25 products, one removed by centring). All bases are
   orthonormalised after centring; the span is unchanged.
4. **Sensor nesting**: farthest-point ordering of the original 1000 sensors (seed 123), starting nearest the centre.
5. **4D-2 physics picks**: a fixed generator picks the 2 fields per microbatch, identical in all configurations
   (the joint runs use the device random stream, which a correction-only run does not reproduce). Gradient clipping
   sees only the correction network; in joint training it sees all network parameters.
6. **Test fields**: 4D-4 is validation-only by default (`VAL_ONLY=0` to override) and its collector never writes
   test columns. Elsewhere `VAL_ONLY=1` turns test evaluation off.
7. **4D-6 amplitudes (proposed, need approval)**: C2, C3 eps = 0.25, 0.5; C4 eps = 0.10, 0.25; C5, C6 relative
   strength 0.25, 0.5 with `beta = strength / rms(u_train)` (C5) or `strength / rms(u_train^3)` (C6).
   `run_step4d_6.sh data-test` prints the table.

## Reuse

The Step 4C-C controls (PET, constrained and unrestricted R-PET, eps in {0.25, 0.5}) are reused only if `verify`
replays epoch 1 of the 4C-C constrained run with the 4D trainer within tolerance, and data, checkpoint and weights
match. Later stages also reuse identical Step 4D runs. Reused runs are listed with their result hashes.

## Identifiability limits

C4, C5 and C6 have a nonzero weighted mean `m` that the zero-mean models cannot represent; the expected fitted source
is `f - m` per field (`identifiability_per_field.csv`). Their correction also differs between fields, which global
coefficients cannot express; the conditional coefficient network (`COND=1`) is optional and needs approval.

## Files

`step4d_{common,projection,observability,basis,structured,oracle,train,diagnostics,weights,sparsity,solver,mechanisms,drive,verify}.py`,
`collect_step4d*.py`, `run_step4d_{1..6}.sh`, `test_step4d.py`. Outputs: `runs_new/pe_plan/step_4D_<k>/`, archives in
`runs_new/pe_plan/_collected/`.
