# Step 4B - design record (4B-1 implemented; 4B-2 NOT implemented, needs explicit authorization)

## Matrix (Step 4B-2): 6 configurations x f_init {0.936, 2.0}, seed 0 = 12 runs
A PET strong (all interior cells) | B PET projected strong | C PET weak | D R-PET strong, zero-mean | E R-PET projected | F R-PET weak.
Same pretrained PET backbone (sha256 e1ff15d8...), data, sensors, splits, batch order, normalisation, architecture, data and boundary losses, optimizer, schedule and 60 epochs as Step 3. The Step 2/3 no-jump runs stay separate references; they are not full-domain controls.

## Physics objective (step4b_physics.py), everything below is multiplied by the physics weight lambda (D8, open)
- A/D: mean over all 139x139 interior nodes and samples of (L_h u - f [+ delta_c])^2, finite-volume operator with harmonic faces.
- B/E: mean over samples of sum_k (A^S_k - f B_k [+ C^S_k])^2 / sum_k B_k^2; A^S_k = h^2 sum v_k L_h u. Projected first, then squared.
- C/F: same form with the Step 4A weak A_k and C_k = integral(delta_c v_k).
- Centering per sample, mean not detached: D uniform weights; E W_i = sum_k B_k v_k(i), nodal sums; F the same W with 2x2 Gauss integration of bilinear products; delta = 0 on boundary nodes before centering and the constant is removed at all nodes.
- Penalty: w_delta_reg (1e-4) * mean over samples and interior nodes of delta_c^2 (same measure for D, E, F), inside the physics objective, so multiplied by lambda as in Steps 2 and 3.
- Chunking: the pointwise correction network may be evaluated in chunks; chunks are concatenated over the whole grid before centering. No centering across samples.

## Calibration definition (4B-1)
No optimizer. 16 batches = 16 optimizer-update groups (2 microbatches of 4 samples, training order of epoch 1, seed 0); physics on the first 2 samples of each microbatch; group gradient = mean of microbatch gradients. Primary ratio on backbone parameters only. Mode eval primary, train (dropout) secondary. Physics in float32 (training precision), float64 reference.

## Choices to approve before 4B-2
- D10 (form F): boundary value of the correction. Implemented as approved in Step 4A (0 on boundary nodes). Consequence: a constant added to the NETWORK OUTPUT is not exactly invisible to the weak loss (manufactured check: relative change 2.3e-6); sum_k B_k C_k = 0 still holds. Alternative: evaluate the network on boundary nodes too.
- D11: penalty measure above.
- D12: float32 physics in training.

## Required records of the 4B-2 runs (not implemented now)
Source history and final learned source; absolute and percentage parameter error; pressure error and unobserved-point error; full-domain strong, no-jump strong, projected and weak source estimates; G, L35, L20 estimates; correction mean, RMS, std, raw and centered; gradient norms and cosines; initialization sensitivity; residual MSE before and after correction; boundary pressure diagnostics; time and peak GPU memory; epoch-0 diagnostics; final frozen-checkpoint evaluation. The learned source is always reported separately from diagnostic estimates. The test set is excluded from model and weight selection.

## Step 1B reuse (information only)
Step 1B has PET full-domain strong runs at lambda 1e-5, 1e-4, 1e-3, 1e-2 with f_init 0.936 only. Same checkpoint, seed and epochs, but trained with darcy_pe_v2, which builds the model on the global random stream (dropout masks and physics subsampling differ from a fork_rng trainer). Not a bit-exact match for a new matrix.
