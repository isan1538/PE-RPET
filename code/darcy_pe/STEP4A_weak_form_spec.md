# Step 4A - weak-form Darcy diagnostic: mathematical specification (PROPOSAL, awaiting approval)

Status: design only. No diagnostic code, no training. `step4a_algebra_scratch_check.py` is a throw-away
algebra check (random and manufactured fields; no model, no dataset), not the diagnostic.

## 0. What the existing code and data are (inspected, read-only)
- Data `darcy_clean.npz` (sha256 60b9551f...fc5f6, equals run.json data_sha256): native 141x141, train/val/test 819/102/103.
  Equation `-div(a grad u) = 1` (metadata forcing 1.0), unit square, converted from FNO 421-grid data. a is nodal, values {3,12}.
- Grid: x_i = i*h, h = 1/140, i = 0..140. Array axis 0 = x, axis 1 = y (meshgrid indexing "ij"). Length unit = dataset unit (domain side 1).
- Pressure: network works in u_hat = u/u_scale (u_scale = 0.006818725); all physics uses u = u_hat*u_scale (dataset units). f has dataset units.
- Strong form: conservative 5-point FV, harmonic face coefficients 2 a_c a_n/(a_c+a_n), at the 139x139 interior nodes. Jump cell = interior node whose a differs from a 4-neighbour (train 4.32 %, val 4.39 %). The no-jump runs weight only non-jump nodes (Step 2/3); Step 1A/1B weight all interior nodes.
- Stored true pressure is NOT exactly 0 on the boundary: max |u_b| 1.67e-3 (train), rms 5.9e-5, versus interior rms 6.8e-3.
- Reference strong-form f* of the true fields: val 0.994216 (all cells), train 0.993913 (earlier artifacts; shown only as known context, never used to choose anything below).

## 1. Test functions v_k (nodal values on all 141x141 nodes, dimensionless, 0 <= v_k <= 1, max v_k = 1, v_k = 0 on every boundary node)
- G (1 function, global): v = sin(pi x) sin(pi y).
- L35 (9 functions, R = 35h = 0.25): v = phi((x-xc)/R) phi((y-yc)/R), phi(t) = (1-t^2)^2 for |t|<1 else 0 (C1, >= 0). Centres xc, yc in {35h, 70h, 105h}.
- L20 (36 functions, R = 20h = 1/7): same phi, centres in {20h, 40h, 60h, 80h, 100h, 120h}.
- K = 46. All supports lie inside [0,1]^2 (they touch the boundary at most where v = 0). Chosen from geometry alone (nodes aligned, 50 % overlap); no field, model or f value was used.
- Inside a cell v is the bilinear interpolant of its nodal values.

## 2. Supports and permeability interfaces
- No cell is ever removed from a weak integral. Supports may contain any number of interface cells.
- Per field and per k we only REPORT the number and fraction of interface cells in the support. A diagnostic subset "interface-free supports" (zero interface cells) is reported separately (may be empty) and never replaces the primary estimate.

## 3. Quadrature and gradient
- Cell K_ij = [x_i,x_{i+1}] x [y_j,y_{j+1}], 140x140 cells. u and v are bilinear in each cell (nodal interpolants).
- 2x2 Gauss rule, points (xi,eta) in {g1,g2}^2, g = (1 -/+ 1/sqrt3)/2, weights h^2/4. Exact for products of bilinears with a cell-constant coefficient. sum of weights = 1 (checked).
- Gradient at a Gauss point: u_x = [(1-eta)(u10-u00) + eta(u11-u01)]/h, u_y = [(1-xi)(u01-u00) + xi(u11-u10)]/h (same for v).
- B_k = integral of v_k = h^2 * sum_nodes v_k (exact for the bilinear interpolant); compared with the analytic integral (G: 4/pi^2; L: R^2 (16/15)^2).

## 4. Permeability in a cell (interface treatment)
- a^x_K = 1/2 [H(a00,a10) + H(a01,a11)], a^y_K = 1/2 [H(a00,a01) + H(a10,a11)], H(p,q) = 2pq/(p+q): harmonic along the flux direction (layers in series, flux continuity), arithmetic across it. Reduces to a in uniform regions.
- A_k = sum_K h^2 * (1/4) sum_{Gauss} [ a^x_K u_x v_x + a^y_K u_y v_y ].
- Alternative (not proposed): cell-mean arithmetic coefficient (not flux consistent).

## 5. Boundary conditions
- v = 0 exactly on the boundary, so no boundary term appears. The stored/predicted u on boundary nodes enters only through the boundary-adjacent cells' gradients and is used as given. The independent boundary loss is untouched.
- Diagnostics: max and rms |u| on the boundary, share of |A_k| from boundary-adjacent cells, and (diagnostic only, not primary) A_k recomputed with u forced to 0 on the boundary.

## 6. Units, normalisation, dtype
- Dataset units throughout (h = 1/140, area 1). A_k has units [a][u]; B_k [area]; f_k = A_k/B_k has the units of f.
- v_k normalised to max 1 (so B_k grows with support size). Everything in float64 (predictions cast after the network). u_hat -> u uses u_scale.

## 7. Source estimators (per field s)
- Per test function: f_k = A_k/B_k (A_k from the predicted or true pressure and the true a).
- Combined: f_LS = sum_k A_k B_k / sum_k B_k^2 (= sum_k B_k^2 f_k / sum_k B_k^2; larger supports weigh more; overlapping supports are not independent; no extra weights).
- Reported per tier (G, L35, L20, all) and for the interface-free subset. Aggregation: mean and std over fields, per split. Equal-weight mean of f_k is a secondary descriptive row.

## 8. Stability checks
- Valid test function: v_k = 0 on the boundary, B_k >= 1e-3 (geometry-only, domain area 1), discrete vs analytic B_k relative difference <= 1e-3, A_k finite. sum B_k^2 > 0. Count of valid functions reported per split.
- Cancellation ratio |A_k| / sum_K|quadrature terms| per k; float32-vs-float64 comparison on the true fields.
- None of these thresholds depends on any field, prediction or f value.

## 9. Spatial coverage for fair comparison (same predictions each time)
- S1: strong form, uniform over all 139^2 interior nodes. S2: existing no-jump strong reference (non-jump nodes), kept separate.
- S3 (coverage matched): f^S_k = sum_interior v_k L_h u / sum_interior v_k, and f^S_LS with the same B_k^2 weights.
- Exact fact (checked with random fields: difference 9e-13 on a scale of 2.4e3): the face-flux weak form with the SAME harmonic face coefficients, sum over faces a_face dU dV, equals h^2 * sum v L_h u identically. So S3 is the finite-volume "lumped" weak form with weight v. The proposed weak form (section 4) differs from S3 only in gradient/quadrature (bilinear Q1 + 2x2 Gauss versus lumped faces), so weak - S3 isolates the numerical-method difference and S3 - S1 isolates the spatial weighting.

## 10. Weak physics loss and the zero-mean equation correction (later training stage, not now)
- delta is the equation correction on interior nodes (0 on boundary nodes). Centering per sample, mean not detached, never across samples or chunks, empty mask rejected:
  delta_c = delta - sum(W delta)/sum(W).
- Proposed weight W(x) = sum_k B_k v_k(x) over interior nodes. Then sum_k B_k * integral(delta_c v_k) = 0 exactly, so the correction cannot shift the least-squares source. Alternative: reuse the Step 3 non-jump weights (needs approval; weak supports cross interfaces, those weights would not match the weak coverage). Per-test-function centering is rejected: it would make integral(delta_c v_k) = 0 for every k, i.e. disable the correction.
- Residual: R_{s,k} = A_{s,k}(u_hat) - f B_k + integral(delta_c v_k) (same quadrature; boundary loss unchanged).
- Loss: (1/S) sum_s sum_k R_{s,k}^2 / sum_k B_k^2 + w_delta_reg * sum(w delta_c^2)/sum(w) (penalty definition as in Step 3, applied with delta_c). With delta = 0 the minimiser over f is f_LS. Loss weight w_pde and matched controls are decided at the training stage; here only recorded: existing strong controls are no-jump (Step 2 PET, Step 3 zero-mean R-PET); full-domain strong controls do not exist yet.

## 11. Verification required before any model evaluation
- V0 algebra: face-sum identity (<=1e-9 relative); areas and B_k; exactness for bilinear u, v with constant a (<=1e-10).
- V1 constant a, u = sin sin: f_k equals integral(f v)/integral(v) with the analytic f = 2 pi^2 u; observed order >= 1.8 on N = 71, 141, 281.
- V2 smooth a = 2 + xy with analytic f: observed order >= 1.8.
- V3 layered a (interface at a dual-cell edge, f = 1, exact piecewise-quadratic u): |f_hat - 1| <= 1e-4 at N = 141 (scratch: 1e-6).
- V4 true Darcy fields (train, val): all checks of section 8, boundary diagnostics, strong/weak/S3 values from TRUE pressure reported as discretisation references. Tolerances are fixed in advance and none refers to f being 1.
- Test split is never loaded (code refuses it).

## 12. Output layout (proposal)
`runs_new/pe_plan/step_4A/diagnostic/`: `spec_config.json` (this spec, grid, test-function table hash, input hashes), `test_functions.csv`, `verification.csv` (V0-V3), `ground_truth_checks.csv` (V4), `model_summary.csv` (model x split), `per_testfunction.csv` (model x split x k: mean/std of A_k, f_k, valid count, interface fraction), `per_field.csv`, `coverage_matched.csv`, `validation.txt`, `manifest.json`, `code_snapshot/`, archive `runs_new/pe_plan/_collected/pe_plan_step_4A_<host>_<UTC>.tar.gz`.

## 13. Approval and implementation notes (2026-12-22)
Approved by Ehsan: D1, D2, D3, D4, D5, D6, D7, D9. D8 deferred until the diagnostic results are reviewed. Ehsan's D7 clarification: centering uses the same interpolation, integration and quadrature as the weak correction residual; verify sum_k B_k int(delta_c v_k) = 0 numerically.
- Code: `weak_form.py`, `step4a_verify.py`, `step4a_diagnostic.py`, `run_pe_plan_step4a.sh`, `collect_pe_plan_step4a.py`, `test_step4a.py`.
- D7: delta is nodal with 0 on boundary nodes; the constant m = int(W delta)/int(W) is subtracted at ALL nodes (otherwise the identity does not hold).
- "Interface cell" (section 2) = bilinear cell whose four corner permeabilities are not all equal. The no-jump strong reference keeps its existing node definition.
- V3 limit 1e-4 is applied to f_G and the combined f_LS at N=141 (the quantities behind the figure in section 11). Fixed in the code before the first run. Per-function values are reported without a limit; for L20 the largest is 5.3e-4 at N=141 (1.3e-4 at N=281).
- Frozen predictions must reproduce the saved val / train-full pressure error and strong-form means (relative 1e-4; pretrained PET val error 1e-3) or the run stops.
