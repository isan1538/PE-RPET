# PE-RPET | Implementation instructions for Claude Code

Work in D:\TXU\2027 Spring\PE-RPET. I am Ehsan. You implement experiments. I run them on the Linux GPU server and review the evidence with ChatGPT. I alone decide when to advance.

Read AGENTS.md, MEMORY.md and To Ehsan.md first. Inspect code/darcy_pe/darcy_pe.py, run_darcy_pe_remote.sh, run_darcy_followups.sh, run_darcy_followups2.sh and the relevant saved run.json files. For Step 5 inspect code/RPET_PE_0531.py, rpet_model.py and the actual residual and evaluation routines. Saved arguments override names and comments. Historical next-step suggestions do not change this plan.

## Strict workflow

- Start with Step 1A only. Implement working files in this repo. Do not generate later stages ahead of time. Do not run production training, push commits or change the scientific plan. Small synthetic tests and syntax checks are allowed.
- At each stop give me the exact commands, then wait. When I supply output, check only completeness, configuration, numerical validity and execution errors. Return raw results and file paths. No interpretation, recommendations, model ranking, automatic tuning or decisions based on scores.
- Advance only when I explicitly say "Proceed to Step 1B", "Proceed to Step 2", etc. Returning a log does not authorize advancement. If I request a fix, stay on the same step. If a required choice is unspecified and affects the experiment, ask me one precise question. Never silently substitute a checkpoint, change a hyperparameter, or skip a failed run.
- Preserve all existing scripts, results, data and provenance. Use new versioned scripts and launchers. Append to MEMORY.md and To Ehsan.md as required by AGENTS.md. Record implemented, tested, executed and pending separately. Link numbers to artifacts.
- Run jobs sequentially on one selected GPU, stop on error, prevent overwriting, and provide safe restart commands. Use runs_new/pe_plan/step_ID/method/config/seed_ID/. Store smoke tests separately. Keep large checkpoints and datasets off Git.
- For each stage provide the changed paths, actual checks and their outputs, exact Windows PowerShell commands to transfer only the new code via Git, Linux commands to verify the checkout, activate the verified environment, check data/checkpoints, launch, monitor, collect and return compact results. Discover branch and remote, never assume or use destructive Git commands. If a server path is unknown provide a preflight command and wait for its output. No pseudocode or manual source editing.
- Provide a collector and a small shareable archive for ChatGPT with a manifest, run.json, result.json, raw CSV histories, diagnostic CSVs, exact commands, code revision and script hashes, checkpoint/data identifiers and hashes, environment, seeds, masks, timing, peak GPU memory, status, warnings and failed runs. Include a plain CSV with one row per run and a short copyable table. Exclude weights, datasets and secrets. Label computed diagnostics separately from saved metrics. Validate expected runs and missing or nonfinite values. Never invent missing values.

## Common Darcy protocol

Use runs_new/darcy_pe/goodstart/pet_f0.936_s0/run.json for Step 1 and the matching runs_new/darcy_pe/nojump/ configurations for Steps 2 and 3. Read the actual files. Use the original pretrained data-stage checkpoint, never the end of an earlier physics run. Preserve the split, sensors, normalization, optimizer restart, schedule, boundary/data terms, batch order and evaluation protocol. Record all differences from the reference. Use seed 0 for the pilot. Do not silently add seeds. Save epoch-zero measurements before any update and validation at least at epochs 1, 3, 6 and the end without changing training RNG. Keep test data out of selection.

For all Darcy runs record training and validation pressure relative L2, unobserved-point error, final test relative L2, f history, absolute and percentage errors against nominal f=1, raw and weighted loss terms, learning rates, and gradient norms of data and physics terms on the same network parameters on a fixed diagnostic batch. Record residual MSE before and after correction, mean and RMS correction, and mean L_h(u) on active cells and all interior cells. Report the same estimates from true pressure separately. Compute final diagnostics on the same frozen checkpoint and samples, not moving training averages. Include mask counts and pressure error near interfaces and away from them. Do not mix normalized and physical units.

## Step 1A - Restart control

Continue plain PET from the goodstart reference with all interior cells and --w_pde 0. Keep the original boundary loss. Freeze f at 0.936 and verify it stays fixed. Mark parameter estimation unavailable. Check that the physics term contributes zero network gradient. Record the pressure metrics and raw residual for diagnostics. Do not change the network learning rate. STOP.

## Step 1B - Physics weight sweep

Restart independently from exactly the same pretrained weights as 1A. Restore trainable f initialized at 0.936. Run w_pde = 0.00001, 0.0001, 0.001, 0.01 sequentially. Include the zero-weight control in the output table. Verify the 0.01 configuration against goodstart. Keep all other settings identical. Do not choose a winner. STOP.

## Step 2 - Separate the two corrections

Use the saved nojump protocol with --exclude_jump_cells, w_pde=0.01, starts 0.936 and 2.0. Begin with attention only. Run the complete matrix for each start.

- Attention only: rpet --no_equation_correction
- Neither: pet
- Equation only: rpet --no_attention_correction
- Both: rpet with both corrections enabled

Use identical pretrained backbone weights across variants. Verify matching tensors, initial predictions, actual active modules, trainable parameter counts, and gradient flow. Check how missing correction weights are initialized. If the reference checkpoints prevent a matched comparison, stop and report the mismatch. Save field-implied f, fitted f, mean correction and mean corrected residual together for each run. STOP.

## Step 3 - Zero-mean equation correction

Keep Step 2 settings, both starts and attention enabled. Compare full unconstrained R-PET against the same architecture with only the equation correction centered. Reuse a Step 2 control only if matched and complete.

For each sample separately compute delta_c = delta - sum(w * delta)/sum(w) over its active spatial cells using the exact physics weights. Use delta_c in the residual and correction penalty. Keep gradients through the mean. Reject empty masks. Never center across different samples or separately per query chunk. Test constant shifts, nonuniform masks, batch independence, gradients and disabled-mode equivalence. Save raw and centered correction means, RMS, maximum absolute per-sample weighted mean after centering, and all common metrics. STOP.

## Step 4 - Weak-form Darcy physics

Implement the weak-form option only. Use integral(a grad u dot grad v) - f integral(v), plus integral(delta_c v) where applicable, for test functions v vanishing on the outer boundary. Use physical units. Preserve the independent boundary loss. Include support crossing permeability interfaces. Do not drop interior cells from a weak integral without accounting for interface terms.

Before coding this stage, show me the proposed test functions, supports, quadrature, derivative approximation, normalization, mask, loss weight and matched strong-form controls. Wait for my explicit approval of these unspecified numerical choices. Do not switch to finite volume. Compare PET and constrained R-PET under both formulations with matched starts and training settings. Test using a manufactured smooth solution and true Darcy fields before production. Save each formulation's reference residual, field-implied least-squares f, and both residual measures on identical predictions. Keep the Step 3 no-jump reference separate from full-domain controls. STOP.

## Step 5 - Navier-Stokes Reynolds estimation

Use the matched inverse protocol in MEMORY.md section 10. Run PET, original R-PET and projected R-PET for initial Re 50 and 130, seeds 0, 1, 2, 500 labeled points, 5000 collocation points, 50000 steps, warmup 1000. Keep all other settings matched. Verify saved arguments, actual starting Re, samples and initial shared weights. Never infer initial Re from the folder name.

Let phi = (Laplacian u, Laplacian v). Use one shared scalar coefficient over both momentum components and all collocation points in the update. Compute delta_perp = delta - phi * inner(delta,phi)/(inner(phi,phi)+epsilon). Apply only to the equation correction. Keep attention, viscosity parameterization, continuity and the original data terms unchanged. Use the projected correction for its penalty. Document epsilon, reduction and gradient handling. Test parallel, orthogonal and near-zero cases, gradients and equivalence when projection is off. Log projection coefficient, phi norm, raw/projected correction norms and inner products, Re and viscosity trajectories, Re error against 100, known and corrected momentum residuals and continuity error.

Use only observed training labels as encoder context. Never provide true full-snapshot labels to the encoder. Report u, v and p errors separately on unobserved points. Include snapshot 100 and agree with me on additional fixed snapshots before launching. Save per-seed results and mean and standard deviation grouped by start and method. No scientific interpretation. STOP.

## First response

Implement Step 1A now. Give me only the files, verification output, exact commands and the archive path or output I should return. Wait for me.
