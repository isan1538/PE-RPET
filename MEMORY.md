# PE-RPET — project memory for AI agents

Read this, then [To Ehsan.md](To%20Ehsan.md). Paths are relative to the repository root
(`D:\TXU\2027 Spring\PE-RPET`). Labels: **saved** = in an original artifact;
**diagnostic** = computed at migration (2026-12-17) without retraining; **inferred** = reconstructed.

## 1. Research question
Can R-PET (Residual Physics-Embedded Transformer) recover the Reynolds number of 2D
cylinder wake flow from a few scattered observations, while reconstructing u, v, p?
A second question ran beside it: if the assumed Re is wrong and **not** trainable
(150 instead of 100), does R-PET's learned correction reduce the damage?

## 2. Current status
- Summer 2026 work (runs 2026-05-19 to 2026-07-09) migrated here. No training since.
- Headline, **saved**: plain PET (no learned correction) estimates Re best, 99.49 and 99.38
  (0.5–0.6 % error). R-PET gives 92.2–97.2 in its 30,000- and 50,000-step runs (2.8–7.8 %).
  Single seed (0) everywhere, settings not matched. See §7.
- The original reconstruction scores use a flawed evaluation context (§8.1). Re estimates
  are not affected by that flaw, because they come from training.
- Migration commit `c932791`; the move was completed after it and re-verified (678/678
  checksums, restore tested on two checkpoints).
- Security: GitHub tokens sit in plain text in ADAPT `git commands.txt` (pushed) and
  `2026 Summer\useful command.txt`; the user was asked to revoke them. Never copy them here.
- **Next step:** the matched PET vs R-PET experiment in §10. Nothing is running.
- 2026-12-17: new Darcy experiment (§12): estimate the source term f with PET and R-PET.
  Code written and smoke-tested locally; **not yet run on the GPU, no results.**

## 3. Data and setup
- `data/cylinder_nektar_wake.mat` (not in Git): Raissi et al. cylinder wake, 5,000 points ×
  200 times, U = D = 1, reference **Re = 100, ν = 0.01**. SHA-256
  `99d9e1f9da7d2dff113ff2723373237b455e2de6c6747ac681846fe86fbba3d0`.
- Observations: `n_train` random (x,y,t) points with u, v **and p** (pressure labels are
  used, unlike the classic PINN inverse setup). Collocation: `n_colloc` = 5,000 fresh
  dataset coordinates per step, no labels.
- Evaluation: snapshot index 100 only. There is no held-out test split.
- Environment used at migration: `D:\anaconda3\python.exe`, torch 2.2.0+cu121,
  RTX 3050 Ti 4 GB. Original runs used a remote Linux GPU (not recorded which).
  On Windows set `PYTHONUTF8=1`, or training crashes on a `✓` print.

## 4. Model and how Re is represented
Code: [code/RPET_PE_0531.py](code/RPET_PE_0531.py) (inverse runs),
[code/RPET_PE_0622.py](code/RPET_PE_0622.py) (forward and multiseed),
[code/rpet_model.py](code/rpet_model.py), [code/rpet_utils.py](code/rpet_utils.py),
[code/utils.py](code/utils.py).

- Trainable scalar `raw_Re`; `Re = 1 + 299·sigmoid(raw_Re)` (range [1, 300]);
  `nu = 1/Re`. Own AdamW group, `lr_Re` 1e-3, same warmup + cosine-to-zero schedule.
- Re gets its gradient **only from the momentum residual** at collocation points:
  `u_t + u u_x + v u_y + p_x − ν(u_xx+u_yy) = 0` (same for v), plus continuity.
- The known heat-kernel attention bias also uses the current ν, but as a detached number:
  no gradient flows to Re through attention.
- `mode=physics` (PET): network + known bias + exact residual.
  `mode=residual` (R-PET): adds `MissingPhysicsNet` δ(x,y,t,u,v,p,u_x,u_y,v_x,v_y,speed)
  to both momentum residuals (penalty `w_delta_reg` = 1e-4) and a learned attention
  correction (β = 0.1). `mode=pure`: data-driven base (PDE still on unless weights are 0).
- Loss: `w_data·(u,v) + w_p·p + w_pde·momentum + w_cont·continuity + w_delta_reg·δ²`.
- Trainable in inverse runs: all network weights + `raw_Re` (+ correction nets in R-PET).
  In forward runs: network weights only; Re fixed at the assumed value.
- Model: 6 layers, 8 heads, width 256, 5,999,366 parameters.
- Why R-PET can be biased (hypothesis, not tested): δ can absorb part of the viscous
  term, so ν is not uniquely determined.

## 5. How the work progressed
Source: `provenance/adapt_history_RPET.json` (ADAPT Git history), `results/ledger.csv`.

| Date (2026) | What happened | Outcome |
|---|---|---|
| 05-19 – 05-25 | Forward R-PET built (`RPET_NS.py`); Test1–Test3 runs | rel L2 0.04–0.27 (old protocol) |
| 05-30 – 05-31 | Re made trainable, start 20, `w_data = 0.1` | Estimates stuck low: 15.8 (1k steps) to 80.7 (20k) |
| 05-31 – 06-01 | `w_data = 1.0`, longer runs, start 50 | PET 96.27 (10k), **99.49** (50k); R-PET 92.25 (30k) |
| 06-02 – 06-10 | Sweep of starting Re; more points (1,200); warmup 10 vs 1,000 | R-PET 94.86–97.25; PET from 110 → **99.38** |
| 06-22 – 07-03 | Forward study: assumed Re 100 vs 150, 5 seeds | §7.3 |
| 07-01 – 07-09 | Coordinate-MLP PINN baselines, including inverse PINN | PINN estimates 57.0 / 65.7 |
| 07-31 | Packaged copy made (`reference/packaged_release_2026-07-31/`) | code only, no new runs |

`w_data` 0.1 → 1.0 coincides with estimates jumping into the 90s. Steps and dates also
changed, so this is an observation, not an isolated ablation.

## 6. Key files
| Path | Content |
|---|---|
| `results/ledger.csv` | One row per checkpoint (78): settings, initial/assumed/estimated Re, errors, code commit |
| `results/inverse/` | Re runs from the final folder (checkpoint, `run.json`, `re_history.csv`, plots) |
| `results/recovered_from_git/runs/` | Earlier runs, each of which had been overwritten in `checkpoints/`; named date_commit_outdir |
| `results/recovered_from_git/deleted_paths/` | Deleted folders (PE_Res120, PE_Res_new_110/130, PE_Residual, Test*) |
| `results/forward/`, `results/multiseed/` | Fixed-Re runs; `forward/pinn0703_*` are inverse PINN runs |
| `results/diagnostics/context_protocol.csv` | Original vs sparse-context scores (diagnostic) |
| `results/tables/results_table.tex` | Summer 5-seed table (original protocol) |
| `provenance/migration_manifest.csv` | Original path → new path, SHA-256, Git blob |
| `provenance/code_versions/` | Every historical version of each script, named `name@blob8` |
| `tools/verify.py`, `build_ledger.py`, `context_diagnostic.py`, `restore.py` | Checks and rebuilds |
| `docs/notes/` | Summer slides and paper draft (contain errors, §8.3) |
| `reference/adapt_paramest/` | Related ADAPT ν-estimation code; no saved results; not RPET |

`script_inferred` in the ledger is inferred from dates and folders; checkpoints do not record it.

## 7. Verified results
Error % = |Re_est − 100| / 100 × 100. rel L2 = ‖pred − true‖₂ / ‖true‖₂ on snapshot 100,
averaged over u, v, p. PSNR = 20·log10(max|true| / RMSE). "Known PDE residual" = mean
squared momentum + continuity residual without δ, on snapshot 100, at the estimated ν.

### 7.1 Re estimation, R-PET / PET (saved; all seed 0)
| Run (checkpoint under `results/`) | Mode | Start Re | Points | Steps | Warmup | Re_est | Err % |
|---|---|---|---|---|---|---|---|
| `recovered_from_git/runs/2026-06-01_0bc75b2_PE_physics` | PET | 50 | 500 | 50k | 1000 | 99.49 | 0.51 |
| `inverse/PE_delta0_init110` | PET | 110 | 500 | 50k | 10 | 99.38 | 0.62 |
| `inverse/PE_Res110` (folder name misleading) | R-PET | **50** | 1200 | 50k | 1000 | 97.24 | 2.76 |
| `inverse/PE_Res130` | R-PET | 130 | 1200 | 50k | 1000 | 96.76 | 3.24 |
| `inverse/PE_Res90` | R-PET | 90 | 1200 | 50k | 1000 | 95.74 | 4.26 |
| `inverse/PE_Res20` | R-PET | 20 | 1200 | 50k | 1000 | 95.14 | 4.86 |
| `inverse/PE_Res_20` | R-PET | 20 | 1200 | 50k | 10 | 94.86 | 5.14 |
| `recovered_from_git/runs/2026-06-02_905fd31_PE_Res110` | R-PET | 110 | 500 | 50k | 1000 | 93.92 | 6.08 |
| `recovered_from_git/runs/2026-06-01_36b9cda_PE_Residual` | R-PET | 50 | 500 | 30k | 1000 | 92.25 | 7.75 |
| `recovered_from_git/runs/2026-05-31_69497ca_PE_physics` | PET | 50 | 500 | 10k | 1000 | 96.27 | 3.73 |
| `inverse/PE_Res50` | R-PET | 50 | 1200 | **5k** | 1000 | 77.02 | 22.98 |

Shorter and `w_data = 0.1` runs are in the ledger. Estimates were still creeping upward
when the learning rate reached zero (+0.05 to +0.3 over the last 20 % of logged steps in
50k runs), so final values partly reflect the schedule.

### 7.2 Inverse PINN (saved; `results/forward/pinn0703_*`, start 20)
| Points | Re_est | Err % | rel L2 avg |
|---|---|---|---|
| 100 | 57.00 | 43.0 | 0.2089 |
| 500 | 65.71 | 34.3 | 0.0827 |

The "seed1" 500-point run is numerically identical to seed0: not an independent repeat.
The script saved no arguments; its command is in the script's docstring. Different
network, steps (20k) and learning rate, so it is not a matched baseline.

### 7.3 Forward study, Re fixed at 100 or 150, 500 points, 20k steps (rel L2 avg, mean ± population std)
| Model | Original, Re=100 | Original, Re=150 | Sparse, Re=100 (diagnostic) | Sparse, Re=150 (diagnostic) |
|---|---|---|---|---|
| PET (5 seeds) | 0.1532 ± 0.0916 | 0.1763 ± 0.0627 | 0.0051 ± 0.0012 | 0.0178 ± 0.0017 |
| R-PET (5 seeds) | 0.1463 ± 0.0847 | 0.1556 ± 0.0840 | 0.0086 ± 0.0012 | 0.0133 ± 0.0033 |
| PINN, `PINN_NS.py` (5 seeds) | 0.0186 ± 0.0010 | 0.0407 ± 0.0363 | — (no context) | — |

Sources: `results/multiseed/*/ckpt_metrics.npy`, `results/forward/pinn_*_seed*/ckpt_metrics.npy`,
`results/diagnostics/context_protocol.csv`. `pinn_uncertain_seed4` used **100** points, not
500; seeds 0–3 average 0.0226. In the sparse columns R-PET is worse than PET on all five
seeds at the correct Re and better on all five at the wrong Re. This is one snapshot and a
protocol chosen after seeing the problem: treat it as a lead, not a result.

## 8. Problems and unresolved questions
1. **Evaluation context flaw.** `predict_full_snapshot` feeds the encoder every point of
   snapshot 100 with its **true u, v**, then asks for u, v, p there. So u,v are not sparse
   reconstruction. It is also unlike training (context = training points; with a single
   time the causal mask leaves only the global token). The diagnostic (context = the run's
   training points) reproduces all 52 saved scores under the original protocol and gives
   much lower errors. `PE_Res_20` goes from 0.358 to 0.0019 (`python tools/verify.py
   --reevaluate results/inverse/PE_Res_20/rpet_ns_20.pt`).
2. **PET vs R-PET for Re is not controlled**: points (500/1200), warmup (10/1000), starts
   and steps differ; one seed.
3. **Summer slides are wrong in places** (`docs/notes/RPET_presentation_summer2026.pptx`):
   "start 50 → 77.02" is the 5k-step run (the 50k run from 50 gave 97.24); "start 110 →
   97.25" is really start 50; so the "outlier / multiple basins" conclusion has no support.
   "R-PET is the only method that improves under wrong Re" holds for seed 0 only (5-seed
   uncertain/certain ratio 1.065, original protocol). "PET/R-PET substantially outperform
   PINN" is contradicted by the `PINN_NS.py` seeds under the original protocol.
4. **Conflicting records**: folder `PE_Res110` holds a start-50 checkpoint but its PNGs show
   a start-110 run ending near 96; the start-50 run's plots are in `PE_Res50/`, whose
   checkpoint is the 5k-step run. Docstrings say `--mode physics` for a run saved as
   `residual`. `EstTest1_RPET_delta` and `..._delta1e1` have identical settings and results.
5. **Missing artifacts**: no console logs or shell history for any run; no checkpoint or
   metrics for `PE_Res120` (plot: start 120, about 88 at 20k) or for the start-110 plot in
   `PE_Res110/` (about 96; values read from the image only); `PE_Res_new_110` stopped at
   12,200 steps, no metrics; exact script for runs before 05-31 20:30 not recorded;
   GPU and library versions of the Summer runs not recorded.

## 9. Commands
From the repository root (PowerShell; torch needed for all but the first):
```powershell
python tools/verify.py
python tools/verify.py --reevaluate
python tools/build_ledger.py
python tools/context_diagnostic.py
python tools/restore.py
```
Original launch commands are in the docstrings of the `code/` scripts. The **saved
arguments** beside each checkpoint (`run.json`) are authoritative where they differ.
Aggregation: `cd code; python aggregate_multiseed.py --root ../results/multiseed`.
Scripts default to `--data_path ../cylinder_nektar_wake.mat`; here pass
`--data_path ../data/cylinder_nektar_wake.mat`.

## 10. Next step (not run)
Matched Re-estimation comparison. From `code/`, for `--mode physics` and `--mode residual`,
`--Re_init 50` and `130`, seeds 0–2 (12 runs; more seeds if the gap is small):
```powershell
$env:PYTHONUTF8=1; python RPET_PE_0531.py --data_path ../data/cylinder_nektar_wake.mat --estimate_Re --Re_init 50 --mode physics --n_train 500 --steps 50000 --warmup 1000 --seed 0 --no_plot --out_dir ../runs_new/pet_i50_s0 --save_path ../runs_new/pet_i50_s0/ckpt.pt
```
Recorded training time per 50k run: about 5 h (PET, 500 points), about 10.6 h (R-PET, 1,200
points). Before reporting reconstruction, change the evaluation context to the training
points (as `tools/verify.py` does) in a new script copy. Optional follow-ups: `--w_p 0`
(no pressure labels), and measuring how large δ is relative to the viscous term.

## 11. Storage and provenance
- Source: `D:\TXU\2026 Fall\ADAPT\RPET` (all 419 non-cache files **moved** here; they remain
  in ADAPT Git commit `fec7cde`; restore with `git -C "D:\TXU\2026 Fall\ADAPT" checkout -- RPET`).
  The deletions in ADAPT are uncommitted. Older backups, untouched:
  `D:\TXU\2026 Summer\RPET`, `...\ADAPT\main\RPET`, `...\RPET.rar`.
- Copied, not moved: the dataset, packaged release, `adapt_paramest`, the two notes.
- Outside Git: `*.pt`, `*.mat`, `*.rar` (present on disk). `tools/restore.py` recovers them
  by SHA-256. Remote `origin` = https://github.com/isan1538/PE-RPET.git
  (`main` pushed 2026-12-17; the untracked `*.pt`/`*.mat`/`*.rar` files are not on GitHub).
- `D:\TXU\2026 Fall\R-PET` is a **different, later project** (four benchmarks); its NS
  `--estimate_Re` path produced none of the results here.

## 12. Darcy source-term estimation (added 2026-12-17, not yet run)
- Code: `code/darcy_pe/` (`darcy_pe.py`, `run_darcy_pe_remote.sh`, `summarize_darcy_pe.py`,
  README). Model code copied unchanged from R-PET commit `ebd0e78` (`rpet_darcy/SOURCE.md`).
- Problem: `-div(a grad u) = f`, u = 0 on boundary; data `darcy_clean.npz` (R-PET project,
  SHA-256 `60b9551f...c5f6`, not in this repo; on the GPU host under `~/RPET/RPET/code/darcy/data/`).
  Unknown: scalar f, truth 1. f = exp(log_f), lr_f 5e-3, gradient only from the PDE term
  (w_pde 0.01). R-PET adds delta(x,y,u,a) to the residual; delta can absorb a constant, so
  it may bias f (hypothesis).
- Reference: least-squares f of the true fields under the same stencil, f* = 0.9956
  (diagnostic, resolution 41, smoke test); the 141-grid value is written to each `run.json`.
- Start from R-PET data-stage checkpoints on the GPU host
  (`~/RPET/RPET/code/runs_remote/full/darcy/nobs_1000/{pet,rpet}_data/...`). Not on this PC.
- Default matrix: pet/rpet x f_init 2.0/0.5 x seeds 0-2, 60 epochs, fp32. Command in
  `code/darcy_pe/README.md`. Outputs go to `runs_new/darcy_pe/<RUN_TAG>/` (git-ignored).
- **Results (run 2026-12-18 on the GPU host, RUN_TAG=main, 12 runs, JOBS=4, 09:30–17:26; saved on
  the host in `~/PE-RPET/runs_new/darcy_pe/main/analysis/summary.md`, not copied here yet).**
  Truth f = 1; f* = 0.9939. f_hat mean ± sd over seeds 0–2 (err % vs 1):
  PET 0.5058 ± 0.0019 (49.4 %) from f_init 0.5 and 0.5057 ± 0.0019 (49.4 %) from 2.0;
  R-PET 0.0586 ± 0.0152 (94.1 %) from 0.5 and 0.3177 ± 0.0396 (68.2 %) from 2.0.
  Test rel L2 about 0.1585–0.1588 for all four (reconstruction is not what differs).
  Reading: neither method recovers f. PET lands at the same wrong value from both starts
  (stable, not start-dependent); R-PET is worse and depends on the start, consistent with the
  delta-absorbs-a-constant hypothesis but not proof. Cause of PET's ~0.5 is untested.
- **Steps 1-2 of the "find only f" check (2026-12-18, diagnostic, no model, local CPU):**
  `code/darcy_pe/oracle_f_check.py` -> `runs_new/darcy_pe/oracle/` (git-ignored; key numbers here).
  True train fields (819, res 141): f* = 0.9939 (all cells), 0.9919 (away from jumps).
  Damaged true fields: amplitude error eps moves f by about eps (16 % -> 0.835/1.153); zero-mean
  smooth or white-noise errors (even 16 % rel L2) leave f at 0.994; a Gaussian *blur* of only
  0.9 % rel L2 (sigma 2 px) already gives f = 0.607, sigma 5 px (2.9 %) gives 0.504 = PET's result.
  Why (checked numerically, exact match 0.9937 and 0.5033): sum of the conservative stencil
  telescopes, so mean(L_h u) = total flux through the domain boundary / cells. f from the pooled
  residual is set by the field's gradient at the boundary only. Models smooth/misplace that
  gradient -> wrong f. Hypothesis for PET's 0.506, NOT yet shown for the real checkpoints.
  Next: Step 3 (freeze the pretrained PET/R-PET checkpoints on the GPU host, closed-form
  f = mean(L_h u_hat)), Step 4 (R-PET delta and f together).
- **Step 3 built, not yet run on the GPU host:** `code/darcy_pe/frozen_f_check.py` (smoke-tested
  locally: random init at res 41 and a tiny real R-PET checkpoint; edge fluxes sum to f_closed).
  Command in `code/darcy_pe/README.md`. Expect: data-stage PET gives f_closed near 0.5 if the
  boundary-flux explanation holds; compare with the final.pt models and the true-field 0.994.
- **Step 3 RESULT (run on GPU host 2026-12-18; table in `~/PE-RPET/runs_new/darcy_pe/frozen/frozen_f_check.md`,
  seed 0, f_closed = mean(L_h u_hat); true fields 0.9939 train / 0.9942 val):**
  | checkpoint | train f_closed | train rel L2 | edge-band / core rel L2 (val) |
  |---|---|---|---|
  | pet_data_s0 (before any f training) | 0.9362 | 0.0121 | 0.0039 / 0.0125 |
  | rpet_data_s0 | 0.9358 | 0.0121 | 0.0039 / 0.0125 |
  | pet_final_f2.0_s0 (after joint training) | 0.5023 | 0.1581 | 0.0931 / 0.1255 |
  | rpet_final_f2.0_s0 | 0.3570 | 0.1584 | 0.0975 / 0.1225 |
  Reading: the data-stage fields are good (1.2 % error) and with the network frozen f is found to
  0.936 (6.4 % low; stencil floor 0.6 %), PET = R-PET. The wrong f (0.50 / 0.36) appears only after
  joint training, which also worsens the field 13x (rel L2 0.012 -> 0.158), edge fluxes all about
  halved. This REFUTES the earlier "pretrained field slightly too smooth" suspicion (data-stage error
  is not blur-like: 1.2 % error gives 0.936, blur of 0.9 % gave 0.61). Cause of the degradation is
  untested; leading suspect: PDE residual at permeability-jump cells (code comment: 96 % of the
  reference residual) while f is still wrong. Next: (a) f-only (`--lr 0`), (b) joint with
  `--exclude_jump_cells`, (c) joint starting from f_init 0.936.
- **Follow-ups built (2026-12-19), not yet run:** `darcy_pe.py --freeze_network` (f-only: params
  frozen, eval mode; smoke-tested: f moves, no error) and `code/darcy_pe/run_darcy_followups.sh`.
  Stage 1 `fonly` (RUN_TAG): pet+rpet x f_init 0.3/0.936/2.0/4.0, seed 0, 10 epochs, frozen
  network; expect all near 0.936. Stage 2 `goodstart`: joint training, pet+rpet x f_init
  0.936/1.0, seed 0, 60 epochs (extend seeds with SEEDS_G="0 1 2", resumable). Outputs
  `runs_new/darcy_pe/{fonly,goodstart}/`. Local 4 GB GPU not used: the data-stage checkpoints are
  only on the GPU host and full resolution filled the card.
- Attention (code reading): PET = Green-function bias in self-attention among sensor tokens
  (`square_green_bias`, alpha 0.5); R-PET adds `ResidualAttentionBias` (strength 0.1, starts at
  zero) on that same self-attention bias. Cross-attention (queries -> sensors) has no physics
  bias in our runs (`cross_bias` default none, never set in `darcy_pe.py`).
- Local check: both methods ran end to end at resolution 41 (2 epochs, from scratch);
  laptop GPU is too small for full resolution (about 1 min per update, memory full).

### Darcy follow-up results (2026-12-19, server, seed 0; read from terminal, not copied into repo)
- Stage 1 (f only, frozen net, 10 ep): f_init 0.3/0.936/2.0 -> 0.936-0.937 (PET and R-PET equal); f_init 4.0 -> 1.037 (probably not converged in 10 ep, untested). Val rel L2 0.013 unchanged.
- Stage 2 (joint from good f, 60 ep): PET f=0.504, R-PET f=0.080/0.087; test rel L2 0.158 (was 0.0129 before joint). Good start does NOT fix it; joint training itself degrades field and f.
- Suspect (untested): PDE residual at permeability-jump cells. Next: --exclude_jump_cells joint run (not built); frozen_f_check on goodstart final.pt; longer stage-1 from f=4.

### Follow-up 2 built (2026-12-19), NOT yet run
- darcy_pe.py: new --alternate (--f_epochs 3 --net_epochs 3): f-only phase (net frozen) then net-only phase (f frozen, lr_f constant), history.csv has `phase` column. Smoke-tested on CPU (field unchanged in f phase, f unchanged in net phase).
- code/darcy_pe/run_darcy_followups2.sh: stage A `alternate` (63 epochs, ends on f phase) and stage B `nojump` (joint, --exclude_jump_cells, 60 ep); PET/R-PET x f_init 0.936, 2.0, seed 0. Results to runs_new/darcy_pe/{alternate,nojump}/.

### Follow-up 2 results (2026-12-19, server, seed 0; read from terminal, not copied into repo)
| run | PET f (start .936 / 2.0) | R-PET f | test rel L2 |
|---|---|---|---|
| frozen f-only (ref) | 0.937 / 0.936 | 0.936 / 0.936 | 0.0129 |
| plain joint (goodstart, ref) | 0.504 (starts .936, 1.0) | 0.080 / 0.087 (starts .936, 1.0) | 0.158 |
| alternate (63 ep) | 0.471 / 0.471 | 0.600 / 0.611 | 0.169 |
| joint, no jump cells (60 ep) | 0.848 / 0.848 | 0.674 / 0.848 | 0.057-0.059 |
- Alternating does not help. Excluding jump cells helps a lot but field is still ~4x worse than frozen. R-PET no-jump f depends on start (one seed, unexplained).
- Inferred, not checked in history.csv: the physics term applied to the network itself bends the field, even with f fixed near truth.

### Follow-up results now in repo (2026-12-19, server commit 33b3606; matches the tables above)
- runs_new/darcy_pe/{fonly,goodstart,alternate,nojump,frozen}/.
- alternate history.csv (pet/rpet f0.936): the FIRST net phase (epochs 4-6, f fixed 0.942) already raises val rel L2 0.013 -> 0.22. So the damage is immediate, not a gradual round-by-round build-up (corrects the earlier inference).
- Missing control: same continuation with --w_pde 0, to separate the physics term from the training restart (new optimizer on a converged net). Not run.

## 2026-12-20 - Review of saved Darcy and Reynolds results
The Darcy runs are complete through the December 19 follow-ups. No new training today.
New diagnostic from the last logged training windows in [low start](runs_new/darcy_pe/nojump/rpet_f0.936_s0/f_history.csv) and [high start](runs_new/darcy_pe/nojump/rpet_f2.0_s0/f_history.csv):
the field alone implies f = 0.8153 and 0.8159. The average learned correction is -0.1475 and +0.0254, while fitted f ends at 0.6742 and 0.8478. These are window averages alongside final estimates, not exact checkpoint identities. The correction appears to trade off with f. This does not explain the pressure damage in plain PET.
Next compare the same PET restart with and without PDE loss (--w_pde 0, pressure only for scoring), then repeat both no-jump R-PET starts with --no_equation_correction and attention kept on. Compare against [frozen](runs_new/darcy_pe/fonly/analysis/summary.md) across seeds. Matched Reynolds comparison remains pending.

## 2026-12-20 - Claude implementation handoff
Prepared [Claude_PE_RPET.md](Claude_PE_RPET.md) with PowerShell Set-Content after checking the notes and launcher with Get-Content. It separates coding from scientific review and specifies which logs to return. The next task is the PET restart control only. No experiment was implemented or run. Later stages require Ehsan's explicit instruction.

## 13. PE plan, Step 1A (restart control) — implemented and tested locally; NOT yet run (2026-12-20)
Plan file: [Claude_PE_RPET.md](Claude_PE_RPET.md) (approved five-step plan; Ehsan alone advances steps). Only Step 1A exists.
- **Implemented (new files, `code/darcy_pe/`; `darcy_pe.py` untouched):** `darcy_pe_v2.py` (training; reuses `dp.losses`, same optimizer/schedule/batch order; adds epoch-0 + epochs 1,3,6,5k,end measurements, frozen f, zero-physics-gradient check, final diagnostics on reloaded `final.pt`), `pe_plan_common.py` (field/interface/mask statistics, gradient diagnostics, hashes), `pe_plan_preflight.py`, `run_pe_plan_step1a.sh` (preflight / run / status, no overwriting, `RESTART=1` moves a partial run aside), `collect_pe_plan.py` (archive + validation), `test_pe_plan_step1a.py`.
- **Tested (laptop CPU, tiny model, `test_pe_plan_step1a.py`, all PASS):** statistics against closed-form cases; v2 with w_pde 0.01 and trainable f is bit-identical to `darcy_pe.py` at every update (f, data, bc, pde losses); with w_pde 0 + frozen f: data/bc losses identical to the reference w_pde 0 run, f bitwise unchanged, physics adds exactly 0 gradient while raw physics gradient is non-zero; reloaded checkpoint equals memory weights; refuses to overwrite; `--plan_step 1A` rejects w_pde != 0. Collector and preflight exercised on smoke output (failures on laptop GPU/checkpoint are expected).
- **Executed (2026-12-20, server, code commit `1cdf754`, results commit `09577f5`):** Step 1A ran to completion and was collected; collector: 40/40 checks passed, 0 failed ([archive](runs_new/pe_plan/_collected/pe_plan_step_1A_cs-227162_20261220T214405Z.tar.gz), [run](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/result.json)). Checked locally after pull: status complete, 6180 updates, 60 epochs, evaluations at 16 epochs incl. 0,1,3,6, f bitwise unchanged at 0.936 (fixed input, not an estimate), physics gradient exactly 0 at all 16 evaluations, no NaN/inf, no weights in Git. Saved raw numbers (not interpreted): final val / test pressure rel L2 0.012918 / 0.012752 (n=102/103), train-full 0.011923; wall time 2181 s incl. 66 s evals, peak 7.31 GB. Differences from the reference run.json: output_dir and w_pde only. Run-time git tree had three untracked `.out` logs, no code changes.
- **Pending:** ChatGPT review of the archive. Step 1B is NOT started; wait for "Proceed to Step 1B".
- Run layout: `runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/` (+ `_launch/`); archives in `runs_new/pe_plan/_collected/`.
- Known difference from the reference run (also in run.json `rng_note`): evaluations use no DataLoader and run in `fork_rng`, so dropout masks after the first reference evaluation (epoch 5) can differ from the goodstart run. Batch order is unchanged.
- Runtime not measured. Reference goodstart run: 9169 s with 4 jobs sharing one A6000, peak 7.3 GB ([result](runs_new/darcy_pe/goodstart/pet_f0.936_s0/result.json)).

## 2026-12-20 - Step 1A review
Get-Content and Import-Csv confirmed [completion and fixed source](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/result.json) and [zero weighted physics gradient](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/grad_diag.csv). [Validation pressure error](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/diagnostics.csv) went from 1.314% to 1.292%, versus [15.657% after joint training](runs_new/darcy_pe/goodstart/pet_f0.936_s0/history.csv). Restart alone did not reproduce the damage in this seed. Recommend [Step 1B](Claude_PE_RPET.md) to test physics weights with trainable f. Awaiting Ehsan's go-ahead. No training launched.

## 14. PE plan, Step 1B (physics-weight sweep) — implemented, tested, EXECUTED on the GPU host and pulled; awaiting ChatGPT review (2026-12-20)
Approved by Ehsan after ChatGPT reviewed Step 1A ([§13](#13-pe-plan-step-1a-restart-control--implemented-and-tested-locally-not-yet-run-2026-12-20)). Step 2 not started.
- **Design:** plain PET, same pretrained checkpoint as Step 1A (preflight checks its sha256 against [Step 1A run.json](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/run.json)), f trainable from 0.936, seed 0, 60 epochs, w_pde = 0.00001, 0.0001, 0.001, 0.01 run sequentially on one GPU, everything else identical to Step 1A / [goodstart](runs_new/darcy_pe/goodstart/pet_f0.936_s0/run.json). Step 1A is the zero-weight reference (not rerun).
- **New/changed files (`code/darcy_pe/`):** `run_pe_plan_step1b.sh` (preflight/run/status, resumable, stops on error, `RESTART=1` moves partial runs aside), `darcy_pe_v2.py` (adds the `--plan_step 1B` guard: trainable f, weights from the approved list, epochs 60, lr unchanged), `pe_plan_preflight.py` (`--files`, `--step1a_run_json`), `collect_pe_plan.py` (generic: `--step 1A|1B`; 1B collects the four runs plus Step 1A; adds cross-run checks and a goodstart comparison for w_pde 0.01), `test_pe_plan_step1b.py`. All Step 1A diagnostics are unchanged (individual and weighted gradient norms, pressure errors, f history, residuals).
- **Output:** `runs_new/pe_plan/step_1B/pet/wpde_<w>/seed_0/`, archives in `runs_new/pe_plan/_collected/`.
- **Tested (laptop CPU, tiny model, `test_pe_plan_step1b.py`, all PASS):** w_pde 0.01 with trainable f is bit-identical to `darcy_pe.py` update by update; f moves and is recorded as an estimate; weighted physics gradient non-zero; identical epoch-0 measurements across runs; guard rails reject frozen f, w_pde 0 / unapproved weights, wrong epochs (for the right reason); collector `--step 1B` on a synthetic layout: 225/225 checks; collector `--step 1A` on the real Step 1A data: 44/44.
- **Executed (server cs-227162, all four runs, code commit `b65c757`, results commit `f5d83d5`, pulled locally and checked 2026-12-20):** all four runs `complete`, 6180 updates, 60 epochs, 16 evaluation epochs each. Collector validation `225/225 passed; 10 warnings` ([validation.txt in the archive](runs_new/pe_plan/_collected/pe_plan_step_1B_cs-227162_20261221T030933Z.tar.gz)). The warnings are recorded notes: allowed argument differences vs goodstart (`output_dir`, `w_pde`) and an unclean server git tree at run time (three untracked `.out` files only). Cross-run checks passed: identical epoch-0 val and train-subset pressure rel L2, same checkpoint sha256 (`e1ff15d8…`, equal to Step 1A) and data sha256. No weights in Git (68 archive members, no `.pt`). Local pull is clean.
- **Raw final values (copied from the archive's results_table.md; no interpretation, no ranking):**

| w_pde | f final | val rel L2 | test rel L2 | train-full rel L2 | val mean L_h(u) |
|---|---|---|---|---|---|
| 0 (Step 1A, f frozen) | 0.936 | 0.0129183 | 0.0127521 | 0.011923 | 0.934658 |
| 1e-05 | 0.948053 | 0.0171214 | 0.0169654 | 0.0160916 | 0.938407 |
| 1e-04 | 0.900163 | 0.0245035 | 0.0247104 | 0.0236511 | 0.896768 |
| 1e-03 | 0.768524 | 0.0529724 | 0.0539656 | 0.0528395 | 0.772402 |
| 1e-02 | 0.504014 | 0.156575 | 0.158202 | 0.158086 | 0.50981 |

- **Pending:** ChatGPT review of Step 1B; wait for "Proceed to Step 2". Step 2 not started.

## 2026-12-20 - Step 1B review
Get-Content and Import-Csv verified completion, final errors and gradients in [Step 1B](runs_new/pe_plan/step_1B/pet/) against [Step 1A](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/result.json). The [lowest tested positive weight](runs_new/pe_plan/step_1B/pet/wpde_0.00001/seed_0/result.json) gave the best joint result. Increasing the weight reduced validation equation error while worsening both pressure and source accuracy. One seed and a near-true start limit the conclusion. Recommend proceeding to the original Step 2 no-jump ablation unchanged for comparability. Keep the low weight as a candidate for later validation. No new training or change to the plan.

## 2026-12-20 - Detailed Step 1B handoff
Expanded [To Ehsan.md](To%20Ehsan.md) with the pressure versus source tradeoff, gradient evidence, limits and rationale for retaining the no-jump protocol. Step 2 awaits Ehsan's approval. No experimental changes.


## 15. PE plan, Step 2 (separate the two R-PET corrections) — implemented and tested locally; NOT yet run (2026-12-20)
Approved by Ehsan after ChatGPT reviewed Step 1B. Step 3 not started. No result of Step 1B was used to change the protocol.
- **Design:** saved nojump protocol: `--exclude_jump_cells`, `--w_pde 0.01`, f trainable, seed 0, 60 epochs, lr 5e-5, lr_f 0.005, f_init **0.936 and 2.0**. Four variants per start: **R-PET-A** (`--method rpet --no_equation_correction`, runs first), **PET** (neither), **R-PET-E** (`--no_attention_correction`), **full R-PET**. 8 runs, sequential, one GPU, order: four variants at 0.936, then four at 2.0. Output `runs_new/pe_plan/step_2/<method>/<variant>_f<start>/seed_0/`.
- **Matching (the key decision):** ONE pretrained backbone for all four variants: the PET data-stage checkpoint `pet_data/pet/seed_0/best.pt` (sha256 must equal Step 1A's `e1ff15d8…`, checked at launch). The correction modules are NOT in that checkpoint; they are created fresh (`attention_correction.*` 4,480 params, `equation_correction.*` 4,545 params; backbone 1,355,137) with an initialisation that depends only on (seed, module) and with zero last layers, so every corrected model equals plain PET at step zero. The loader requires the missing keys to be exactly the active correction modules and every checkpoint tensor to load bit-identically; in-run it also compares predictions with a plain PET model (max abs diff must be within 1e-6 relative; bitwise equality recorded).
- **Mismatch to know about (recorded in each run.json, not hidden):** the saved nojump R-PET runs ([rpet_f0.936_s0](runs_new/darcy_pe/nojump/rpet_f0.936_s0/run.json), [rpet_f2.0_s0](runs_new/darcy_pe/nojump/rpet_f2.0_s0/run.json)) started from the `rpet_data` checkpoint (1,364,162 parameters, best_metric 0.013183), a different backbone from the PET one (best_metric 0.013168). Step 2 R-PET rows are therefore a new matched experiment, not a rerun of those. Preflight prints, read-only, how the two checkpoints differ (tensor equality, max difference, stored correction tensors and their norms). The PET Step 2 runs use the same checkpoint as the saved nojump PET references.
- **Random stream:** model built inside `fork_rng`, corrections initialised in their own seeded forks, so training's global stream (dropout, physics-field subsampling) is identical across the four variants. The saved nojump runs evaluated through DataLoaders (consuming RNG) and built the model on the global stream, so dropout masks differ from them. Batch order unchanged.
- **New files (`code/darcy_pe/`, nothing existing modified except `pe_plan_preflight.py`, which gained optional arguments):** `darcy_pe_v3.py` (trainer), `pe_plan_step2.py` (diagnostics), `run_pe_plan_step2.sh` (preflight / run / status, resumable, stops on error, `RESTART=1` moves partial runs aside, optional `ONLY=rpetA|pet|rpetE|rpetAE`), `collect_pe_plan_step2.py`, `test_pe_plan_step2.py`. Guard `--plan_step 2` rejects wrong f_init, `--freeze_f`, w_pde, missing `--exclude_jump_cells`, epochs, both corrections disabled.
- **Recorded in every run (beyond 1A/1B):** field-implied f (mean L_h(u_hat), active and all cells), fitted f, known residual before correction (mean and MSE), residual after (mean and MSE), mean / RMS / std of the equation correction (active and all cells; also on the true pressure), gradient norms (raw and weighted: data, boundary, physics uncorrected, physics as trained) on the backbone and, separately, on each correction module, cosines (data+bc vs physics, data vs bc, uncorrected vs as-trained physics), analytic dL/dlogf, attention effect on predictions, correction-parameter norms at init and final, parameter counts, module presence, initial-equivalence hashes, correction init fingerprints. Final diagnostics (including a final gradient diagnostic) are computed on the reloaded `final.pt` on the same samples. `n/a` (blank in CSV) means the module is absent, never zero.
- **Tested (laptop CPU, tiny model, `test_pe_plan_step2.py`):** constant-delta closed-form checks of the correction statistics; gradient linearity and cosine bounds for all four variants; eight tiny v3 runs (both starts, all variants): modules active or disabled as expected, parameter counts, identical epoch-0 numbers, initial predictions bitwise equal to plain PET, matched correction initialisation, attention/equation activity (parameters move, effect on predictions, gradients flow); guard rails; overwrite refusal. Collector on the synthetic layout: 523/523 checks, and a deleted file is reported as one FAIL (after a fix: it first crashed instead of reporting). One caveat: the full test script was run to its last check, which failed on the old collector; after the fix I verified that last check by running the collector by hand (not by rerunning the whole script).
- **Executed:** nothing on the GPU. **Pending:** commit/push/pull, preflight, 8 runs, collect, ChatGPT review. Runtime not measured: Step 1A/1B runs took about 2200 s each; R-PET variants add a small cost, so the 8 runs may take roughly 5-6 h in total (estimate).

## 16. PE plan, Step 2 — EXECUTED on the GPU host, pulled and checked locally (2026-12-21); awaiting ChatGPT review

Status split: **implemented** (§15) · **tested** (tiny model, §15) · **executed** (8/8 runs complete on `cs-227162`, GPU 0, server commit `3980c09`, launcher at `a8f43ce` after the CRLF fix `cf0ac54`→`a8f43ce`) · **pending** (ChatGPT review; Step 3 not started, needs "Proceed to Step 3").

- Runs: `runs_new/pe_plan/step_2/{pet,rpet}/<variant>_f<start>/seed_0/` for pet, rpetA, rpetE, rpetAE at f_init 0.936 and 2.0. All status complete, 6180 updates. Launch logs and preflight outputs in `step_2/_launch/`.
- The server did not push a collector archive. I re-ran `collect_pe_plan_step2.py` locally on the pulled files: **0 failed checks, 548 PASS**, 3 warnings (all recorded and expected: reference no-jump R-PET used the rpet_data checkpoint, this run uses the PET checkpoint; server git tree had untracked `.out` files). Archive: `runs_new/pe_plan/_collected/pe_plan_step_2_Isan_20261221T160655Z.tar.gz` (host label "Isan" because it was built locally, not on the server).
- Raw final values (val rel L2, fitted f), copied from the run logs, no interpretation:
  - pet f0.936: 0.055019, 0.84797 | pet f2.0: 0.055047, 0.84817
  - rpetA f0.936: 0.055018, 0.84797 | rpetA f2.0: 0.055046, 0.84816
  - rpetE f0.936: 0.056875, 0.65401 | rpetE f2.0: 0.056828, 0.84935
  - rpetAE f0.936: 0.056874, 0.65402 | rpetAE f2.0: 0.056827, 0.84935
- Matching checks passed in the collector: identical epoch-0 val and train-subset errors, identical backbone/checkpoint/data/sensor hashes, identical initial prediction hash, attention and equation fingerprints equal between single-module and full runs, checkpoint equals Step 1A's, module activity and gradient-flow checks.
- Not done: no ranking, no interpretation, Step 3 not started.

## 2026-12-21 - Step 2 review and decision
I used Get-Content and ConvertFrom-Json on the [Step 2 runs](runs_new/pe_plan/step_2/) to compare run.json settings and result.json final measurements. All runs finished with seed 0, physics weight 0.01 and jump cells excluded. We changed the starting guess and which corrections PET could learn. The true source is 1. Each link below points to a saved final result.

| Model | Source from start 0.936 | Source from start 2.0 |
|---|---:|---:|
| PET | [0.84797](runs_new/pe_plan/step_2/pet/pet_f0.936/seed_0/result.json) | [0.84817](runs_new/pe_plan/step_2/pet/pet_f2.0/seed_0/result.json) |
| Attention only | [0.84797](runs_new/pe_plan/step_2/rpet/rpetA_f0.936/seed_0/result.json) | [0.84816](runs_new/pe_plan/step_2/rpet/rpetA_f2.0/seed_0/result.json) |
| Equation only | [0.65401](runs_new/pe_plan/step_2/rpet/rpetE_f0.936/seed_0/result.json) | [0.84935](runs_new/pe_plan/step_2/rpet/rpetE_f2.0/seed_0/result.json) |
| Both | [0.65402](runs_new/pe_plan/step_2/rpet/rpetAE_f0.936/seed_0/result.json) | [0.84935](runs_new/pe_plan/step_2/rpet/rpetAE_f2.0/seed_0/result.json) |

Attention alone barely changed the answer. Adding the equation correction made the answer depend strongly on the initial guess. The full model had almost the same test pressure error in both runs (5.83% and 5.82%). That similarity alone would have hidden the source problem.

The full-model validation results linked above show why. On cells used by the physics loss, pressure alone implied 0.8185 and 0.8202. The correction averaged -0.1652 and +0.0285. Adding those averages to the pressure estimates nearly reproduces each fitted source. The change in the mean correction accounts for about 99% of the fitted gap (diagnostic difference ratio, not a causal percentage). Even the pressure estimates alone are low compared with 0.9919 from the true validation pressure. This leaves two separate issues.

Recommend [Step 3](Claude_PE_RPET.md) as planned. Subtract the weighted average correction separately for each pressure map on the same active cells. Keep the original settings and compare with both full-model runs. Check the mean is near zero, whether the starting guesses agree, whether the estimate gets closer to the truth, and whether pressure accuracy holds. Agreement alone can still give a wrong answer. This pilot cannot establish generality across seeds. No new experiment ran. Awaiting Ehsan's authorization.

(Correction to §15, 2026-12-21: the Step 2 launcher first had CRLF line endings, which broke bash on the server; fixed as `a8f43ce` before any run started. Step 2 launcher is LF. Step 3 launcher written LF and checked, 0 CR bytes.)

## 17. PE plan, Step 3 (zero-mean equation correction) — implemented and tested locally; NOT yet run (2026-12-21)

Status split: **implemented** (below) · **tested** (CPU, tiny model, 88 PASS lines + collector 254/254, plus a dry check against the REAL Step 2 control run.json files) · **executed**: none · **pending**: server run of 2 runs, collection, ChatGPT review. Step 4 not started.

- Task (user paste, "Proceed to Step 3"): `delta_c = delta - sum(w*delta)/sum(w)` per sample over the complete interior grid with the exact physics-loss weights `w` (non-jump cells), used in the residual AND the correction penalty; mean not detached; no centering across samples or query chunks; empty mask rejected; unconstrained code preserved. Everything else identical to the Step 2 full R-PET runs (both corrections, w_pde 0.01, no-jump, f_init 0.936 and 2.0, seed 0, PET checkpoint sha256 equal to Step 1A's, 60 epochs).
- Controls: the completed Step 2 `rpetAE_f0.936` and `rpetAE_f2.0` runs are REUSED, not re-run. Matching is verified inside every Step 3 run (`--control_run_json`): all arguments equal except output_dir/config_name/plan_step/control_run_json/zero_mean flag; data, sensor, backbone, correction-initialisation, initial prediction hashes and trainable count equal; otherwise the run stops. Dry check: the exact launcher arguments pass against the real saved Step 2 run.json (both starts).
- New files in `code/darcy_pe/` (nothing existing modified): `pe_plan_step3.py` (center_delta, losses3, correction_stats3, evaluate_set3, gradient_diagnostics3), `darcy_pe_v4.py` (v3 + the switch `--zero_mean_equation_correction`, `--control_run_json`), `run_pe_plan_step3.sh` (preflight|run|status, RESTART=1, GPU=), `collect_pe_plan_step3.py`, `test_pe_plan_step3.py`.
- Output dirs: `runs_new/pe_plan/step_3/rpet/rpetAEzm_f<start>/seed_0/`, launch files in `step_3/_launch/`. Variant label `rpet_AE_zeromean`.
- Recorded in addition to Step 1/2 items: raw and centered correction mean/RMS/std, max |per-sample weighted mean| (raw and centered), residual mean and MSE before and after (raw and centered), source implied by the predicted and by the TRUE pressure, f errors vs nominal 1 and vs discrete f*, unobserved-point pressure error, gradient norms and cosines using the applied correction, f_history with raw/applied mean and per-sample maximum. Legacy Step 2 column names describe the APPLIED correction (centered for Step 3); `raw_*` / `centered_*` columns are explicit. Control rows have raw only (centered blank = n/a, not zero) because the controls' final.pt weights are on the server only.
- Collector outputs: `step3_raw_comparison.csv` (controls and Step 3, run x split), `step3_epoch_history.csv`, `step3_initialization_sensitivity.csv` (f_init 2.0 minus 0.936, raw differences), `validation.txt`, `results_table.md`, archive `runs_new/pe_plan/_collected/pe_plan_step_3_<host>_<UTC>.tar.gz`.
- Tests that passed: constants→0; constant shift invariance; weighted mean ~1e-17 (float64); nonuniform masks vs independent numpy; per-sample independence; Jacobian = I − 1wᵀ/Σw (not detached); empty mask raises; `center=False` bit-identical to `dp.losses` (values and gradients); constant-δ centered loss equals zero-correction loss and is independent of the penalty weight; network cell-chunking and prediction query-chunking agree; per-chunk centering demonstrably differs (forbidden); `center=False` reproduces Step 2 evaluation and gradient diagnostics; v4 with centering off reproduces a v3 run exactly (history, f trajectory, final diagnostics); centering on: per-sample weighted mean ~1e-12 on frozen final checkpoints; initial weights/predictions equal the control; guard rails; overwrite refusal; collector incl. missing-file detection.
- Not tested on the GPU. No Step 3 result exists. Nothing interpreted.

## 2026-12-21 - Step 3 completed and reviewed
The earlier pending status is superseded by commit e10c3b5. I used Get-Content and ConvertFrom-Json on run.json and result.json, and tar -xOf on the [archive](runs_new/pe_plan/_collected/pe_plan_step_3_cs-227162_20261221T180257Z.tar.gz). All 254 collector checks passed without warnings. Both runs matched their controls on data, sensors, starting weights and initial predictions.

| Starting source | Original R-PET | Centered R-PET | Test pressure error before and after |
|---|---:|---:|---|
| 0.936 | [0.654016](runs_new/pe_plan/step_2/rpet/rpetAE_f0.936/seed_0/result.json) | [0.821089](runs_new/pe_plan/step_3/rpet/rpetAEzm_f0.936/seed_0/result.json) | 5.829% to 5.832% |
| 2.0 | [0.849351](runs_new/pe_plan/step_2/rpet/rpetAE_f2.0/seed_0/result.json) | [0.821367](runs_new/pe_plan/step_3/rpet/rpetAEzm_f2.0/seed_0/result.json) | 5.824% to 5.831% |

The gap between answers fell from 0.195335 to 0.000278, a calculated 99.86% reduction. This is agreement, not accuracy. The true source is 1. Centering helped the lower start and hurt the higher one. [Plain PET](runs_new/pe_plan/step_2/pet/pet_f0.936/seed_0/result.json) still came closer. One random seed limits the conclusion.

The correction still varies locally but its average on the cells used in training is essentially zero. The validation pressure implies about 0.819 on those cells and 0.916 over all interior cells. True pressure gives about 0.992 and 0.994 respectively (linked Step 3 files). The remaining bias depends on how we calculate the source from pressure. This does not prove the mask alone caused it.

Next recommend the [Step 4 design review](Claude_PE_RPET.md). First compare the weak and strong estimates on true and frozen predicted fields without retraining. Match spatial coverage and keep the no-jump runs separate. Ask Ehsan to approve numerical choices before coding. No training launched during review.

## 18. PE plan, Step 4A (weak-form Darcy diagnostic) — DESIGN ONLY, awaiting approval (2026-12-21)

Status split: **implemented**: nothing (no diagnostic code) · **tested**: only a throw-away algebra check, `code/darcy_pe/step4a_algebra_scratch_check.py` (random and manufactured fields, no model, no dataset) · **executed**: no GPU work, no training · **pending**: user approval of the numerical choices, then diagnostic code, then server inference on frozen `final.pt` files.
- Task ("Proceed to Step 4A", ChatGPT reviewed Step 3): mathematical design, checkpoint inventory, verification commands, proposed output structure. Do not start Step 4 training; do not modify Steps 1-3; no Step 5; no interpretation. Test split stays out of design selection.
- Spec: `code/darcy_pe/STEP4A_weak_form_spec.md` (46 test functions: 1 global sin-sin, 9 bumps R=0.25, 36 bumps R=1/7; bilinear u, v; 2x2 Gauss; directional harmonic/arithmetic cell coefficients; max-normalised v; f_LS = sum A_k B_k / sum B_k^2; float64; train and val only).
- Facts found while inspecting (artifacts: darcy_clean.npz, run.json files): data are native 141x141, a in {3,12}, forcing 1; stored true pressure is not exactly 0 on the boundary (max 1.67e-3 train, rms 5.9e-5 vs interior rms 6.8e-3); jump cells 4.32 % (train), 4.39 % (val); Step 1A/1B ran with `exclude_jump_cells` False, Steps 2/3 True. Local data sha256 equals run.json `data_sha256` (60b9551f...).
- Algebra check (scratch): the face-flux weak form with the existing harmonic face coefficients equals h^2*sum(v*L_h u) exactly (difference 9e-13 on scale 2.4e3), so a "finite-volume" weak form is the strong form with weights v. The proposed Q1 form differs only in gradient/quadrature. Layered-coefficient manufactured problem: harmonic cell coefficients give f_hat 1.000000 at N=141; smooth manufactured problem: second-order error decay (both forms).
- Inventory: 11 `final.pt` (Step 1A 1, Step 1B 4, Step 2 PET 2, Step 2 full R-PET 2, Step 3 2) plus the pretrained PET `best.pt` (sha256 e1ff15d83fb4...84518ae). **No .pt file exists locally** (only run.json/result.json/csv); the pretrained `best.pt` is also server-only (local folder has config/history/result only). Verification commands given to the user for the server (read-only).
- Open decisions for the user (D1-D7, D9) are listed in the spec and the chat answer; D8 (weak loss weight and matched full-domain strong controls) belongs to the later training stage. Full-domain strong controls do not exist (existing controls are no-jump).
- Step 4 training, Step 5: not started.

## 19. PE plan, Step 4A diagnostic — implemented; V0-V4 passed locally; models NOT yet evaluated (2026-12-22)
Status split: **implemented**: `code/darcy_pe/{weak_form,step4a_verify,step4a_diagnostic,collect_pe_plan_step4a,test_step4a}.py`, `run_pe_plan_step4a.sh` · **tested**: `test_step4a.py` 25 checks (tiny untrained stand-in checkpoints, 3 fields per split) · **executed**: V0-V4 on the real data on the laptop (CPU), artifacts `runs_new/pe_plan/step_4A/verify_local/` · **pending**: server run on the 12 frozen models, collection, ChatGPT review; D8.
- Approved D1-D7, D9 (spec section 13). D7: constant subtracted at all nodes; identity 4e-16 (limit 1e-10); nodal-mean centering is a different operator and fails the identity.
- V0-V4 all PASS (`verification.csv`, `ground_truth_checks.csv`). True-field strong-form f reproduces saved f* (0.99391264 train, 0.99421577 val). V3: f_G and f_LS within 4.2e-7 of 1 at N=141; largest single L20 function error 5.3e-4 (no limit on single functions; stated in spec section 13).
- Family share of the combined LS denominator (geometry only): G 0.7167, L35 0.1986, L20 0.0847 (`family_denominator_share.csv`).
- Not done: no model evaluated, no result interpreted, no training, Steps 4B/5 not started.

(2026-12-22, later) First server run of §19 (commit ed5b609): preflight and V0-V4 PASSED, then stopped on `pretrained_pet` val: pressure rel L2 0.0131377289 vs 0.0131675657 (limit 1e-3). Cause: wrong reference chosen by me (R-PET training code's result.json, another evaluation path). The recomputed value equals bit-exactly the epoch-0 val row of the Step 1A/1B/2 diagnostics.csv for the same checkpoint (e1ff15d8...). Fixed: pretrained reference = Step 1A epoch-0 val row (pressure error, strong-form means), limit tightened to 1e-4; R-PET value only recorded in models.csv. Test 27 checks pass. No other model evaluated yet; rerun with RESTART=1 pending.

## 20. PE plan, Step 4A — EXECUTED on the GPU host, pulled and checked (2026-12-22); awaiting ChatGPT review
- Run: server commit 8ec4a14, torch 2.14.1+cu130, 197 s; results commit 98ce90b; artifacts `runs_new/pe_plan/step_4A/diagnostic/`, archive `_collected/pe_plan_step_4A_cs-227162_20261222T181709Z.tar.gz`. Inference only; test split not read.
- Checks: server collector 0 failed; verification 17 PASS, V4 10 PASS, reproduction 69 PASS (max relative difference 1.6e-7), 0 FAIL. Local: manifest hashes match (A_values not pushed), archive equals pushed files, script hashes equal the repo, weak_all recomputed from per_testfunction A and B (7e-16), true-pressure val weak_all recomputed on the laptop equals server values (9e-16). The collector was not re-run locally (it needs A_values).
- Raw val means over fields, source estimate (true nominal 1), columns strong_all / weak_all (`model_summary.csv`, no interpretation): true_pressure 0.994216/0.993222; pretrained 0.933557/1.001247; step1A 0.934658/1.000669; step1B w1e-5 0.938407/1.004737, w1e-4 0.896768/0.997004, w1e-3 0.772402/0.932251, w1e-2 0.509810/0.688346; step2 PET f0.936 0.948904/1.020515, f2.0 0.949229/1.020406; step2 R-PET AE 0.915360/1.024885, 0.916988/1.025151; step3 0.916205/1.024841, 0.916454/1.024694. Train and per-family values: `results_table.md`.
- Other raw facts: max |weak - coverage-matched strong| (all set) 6.1e-4; val weak_all with boundary u forced to 0 differs from the primary value (true 0.998451 vs 0.993222; step1B w1e-2 0.919569 vs 0.688346) (`model_summary.csv`, estimator `weak_all_boundary_zero`); interface-free supports exist in 94/102 val and 784/819 train fields; frozen R-PET corrections satisfy the D7 identity to <= 3.6e-16 (`correction_weak.csv`).
- Pending: ChatGPT review; D8 (weak loss weight, matched full-domain strong controls). Step 4B and Step 5 not started.

## 21. PE plan, Step 4B-1 (gradient calibration) — implemented and smoke-tested on CPU; NOT yet run on the GPU (2026-12-22)
Status split: **implemented**: `code/darcy_pe/{step4b_physics,step4b1_verify,step4b1_calibrate,collect_pe_plan_step4b1,test_step4b1}.py`, `run_pe_plan_step4b1.sh`, `STEP4B_design.md` · **tested locally (CPU)**: operator checks 51 PASS 0 FAIL on float64/float32 manufactured fields; `test_step4b1.py` 9 checks with a tiny untrained stand-in (2 batches) · **verified on GPU**: nothing · **pending**: server verify + run, collection, ChatGPT D8 · **failed**: none.
- Authorization: Step 4B-1 only. No training, no optimizer, no weight selection; Step 4B-2 and 5 need explicit instruction.
- Six configurations A-F (PET/R-PET x strong/projected/weak, all full domain), f_init 0.936 and 2.0; calibration batch = 1 update group (2 microbatches), 16 batches, eval mode primary + dropout mode secondary, backbone gradients for the ratio.
- Open choices for approval before 4B-2: D10 weak-form boundary value of the correction, D11 penalty measure, D12 float32 physics (`STEP4B_design.md`).
- At initialization the correction is zero, so R-PET backbone physics gradients equal PET's (smoke-checked) and the penalty gradient is zero.
- 2026-12-22, first server run at 52b06de: **failed** at the checkpoint check (operator 51/0, checkpoint 21 PASS 2 FAIL: initial-prediction hash differs from the Step 2/3 run.json; backbone, correction init, data, sensors matched). Calibration did not start. Cause: the launcher defaulted to `.venv` (absent), so conda Python with torch 2.14.1+cu130 ran; Steps 2/3 used `~/RPET/RPET/.venv-gpu` (torch 2.6.0+cu124). Launcher fixed to `.venv-gpu`, stops if missing. Whether the hash then matches is **pending**. (Step 4A also ran under torch 2.14.1.)
- 2026-12-22, Step 4B-1 calibration **verified on GPU** (rerun at cc482bd, `.venv-gpu` torch 2.6.0, A6000; results c0778e2; supersedes "pending" above): validation 0 failures; operator checks 51 PASS, checkpoint/post checks 27 PASS; initial prediction hashes now equal Step 2/3. 16 batches, eval+train, 384 rows, 0 invalid; weights unchanged; test not read. float32 vs float64 max rel diff: loss 2.9e-6, gradient 2.2e-6. Laptop check: manifest (31) and archive (32 files, sha256 5cbdbba8...) equal pushed files, script hashes match, lambda recomputed (3e-16). Raw values: `runs_new/pe_plan/step_4B1/calibration/raw_results_table.md`, `candidate_weights_shared.csv`, `matched_reference_summary.csv`. No weight selected (D8 = ChatGPT); D10-D12 open; 4B-2 not authorized.

## 22. PE plan, Step 4B-2 (12 matched runs) — implemented and tested locally; NOT run on the GPU (2026-12-22)
- Authorization (user, after ChatGPT review): D8 fixed pilot weights A 1e-6, B/C 3.5e-4, D 1e-6, E/F 3.5e-4 (both starts; never tune); D10 weak-form correction evaluated on boundary nodes too; D11 penalty mean(delta_c^2) interior, w_delta_reg 1e-4; D12 float32 training, float64 diagnostics. Ehsan launches production. Step 5 not authorized.
- Files: `code/darcy_pe/{step4b2_physics,step4b2_diag,step4b2_verify,step4b2_train,collect_pe_plan_step4b2,test_step4b2}.py`, `run_pe_plan_step4b2.sh`, `STEP4B2_implementation.md`. Existing files unchanged.
- **Tested locally (CPU, tiny stand-in):** operator+D10 checks in `test_step4b2.py` 14 checks PASS (all 12 runs, 2 epochs; resume bitwise equal; skip/refuse); production-only paths checked: protocol matches Step 2/3 run.json for A-F, batch order equals calibration, 6180 updates. **Verified on GPU:** nothing. **Pending:** GPU verify, first run, matrix, collection.
- Raw fact recorded for the reviewer: from `calibration_summary.csv` (PET medians) the approved weights give R_weighted, training mode, strong 0.60, projected/weak 0.041 (f 0.936) and 0.61 (f 2.0); eval mode 0.0063, 0.0091 and 0.15.
- Resume exactness verified on CPU only (GPU kernels may not be bitwise deterministic).
- 2026-12-23, Step 4B-2 **executed and verified on GPU** (code 3d9eae6, results 0735767; supersedes "pending" above): verify 71 PASS 0 FAIL (D10-5: initial gradients equal 4B-1, difference 0); 12/12 runs complete, 60 epochs, 6180 updates each, no restarts, 39-43 min each; collector validation 112 PASS 0 FAIL; no update was clipped (pre-clip max 0.22). Laptop check: archive sha256 290952b8..., 168 files, manifest (167) and pushed copies match, code hashes match; archive unpacked into `runs_new/pe_plan/step_4B2/` (untracked). Raw values: `step_4B2/summary/raw_results_table.md`, `raw_comparison.csv`, `initialization_sensitivity.csv`, `source_estimates_final.csv`. No interpretation or ranking (ChatGPT). Step 5 not authorized.

## 23. PE plan Step 4C: three Darcy experiments before Step 5 (2026-12-23)
Why: ChatGPT/Ehsan want reproducibility and generality evidence before Navier-Stokes. Design: `code/darcy_pe/STEP4C_design.md`.
- A seeds 0-4, configs A,B,D,E, f_init 0.936/2.0: 40 runs, 32 new (8 seed-0 reused from 4B-2 if `refs` checks + GPU replay pass).
- B f_true 0.25,0.5,1,1.5,2,3 (pressure x c, normalisation unchanged), models B,E, f_init 0.4/2.5, seed 0: 24 runs + frozen PET baseline.
- C -div(a grad u)=1+eps q, eps 0,0.1,0.25,0.5 (sparse float64 solver, same stencil), models B, U (unrestricted R-PET), E, f_init 0.936/2.0: 24 runs + baseline.
- Code: `step4c_*.py`, `collect_step4c*.py`, `run_step4c_{a,b,c}.sh` (list|preflight|verify|one|all|status|collect; C also data-test|data). Optional, not approved: nonorthogonal forcing (OFFSET, no default), other-pretraining checkpoint (CKPT; existence unchecked).
- **Implemented and CPU smoke-tested** (`test_step4c.py`, stand-in model, 2 epochs, 8 fields). Solver 29 checks PASS on laptop.
- **Not verified on GPU**: verification, replay, production-mode trainer checks, data generation on server, launchers beyond `list`. **Production: pending** (Ehsan runs A, B, C separately). Step 5 not authorized.
- Laptop only: Anaconda needs `KMP_DUPLICATE_LIB_OK=TRUE` when scipy and torch are both imported.
- Local test found and fixed: collector dropped correction-recovery columns.
- 2026-12-27: **Step 4C-A executed and verified on GPU** (results e218853): verify 50 PASS 0 FAIL, replay difference exactly 0, 8/8 seed-0 runs reused, 32 new, validation 112 PASS 0 FAIL. Laptop check: archive sha256 d5a34902..., manifest (517) and pushed copies match, code hashes match; unpacked into `runs_new/pe_plan/step_4C_A/`. Raw values: `step_4C_A/summary/{seed_statistics,paired_differences,initialization_sensitivity}.csv`. 4C-C: server terminal showed all runs complete, collector 0 failed, archive 62.3 MB, **not yet pushed**. 4C-B: state not seen, nothing on GitHub. No interpretation.
- 2026-12-27: **Step 4C-B and 4C-C executed and verified on GPU** (C: 5a5861b, B: dffa91b); supersedes the "not yet pushed / not seen" note above. 24/24 runs each, validation 57 PASS 0 FAIL each, verify B 68 PASS, C 77 PASS. Laptop check: B archive sha256 366271cd... (manifest 334), C 461c91ec... (365), 0 mismatches, code hashes match; unpacked into `step_4C_{B,C}/`. C data: full, offset 0, eps=0 vs original rel L2 mean 5.5e-3. Raw values: `step_4C_B/summary/{individual_runs,source_recovery_summary}.csv`, `step_4C_C/summary/{individual_runs,correction_recovery}.csv`, `*/baseline/frozen_summary.csv`. **All of Step 4C complete.** No interpretation; optional experiments and seeds 1,2 for B/C not run; Step 5 not authorized.

## 24. PE plan Step 4D: can R-PET discover the missing physics? (2026-12-27)
Highest-priority direction (Ehsan). Design, math and flagged choices: `code/darcy_pe/STEP4D_design.md`. Stages: 4D-1 projection observability (no training), 4D-2 correction-only training with frozen pressure (16 + 1 supervised oracle), 4D-3 structured bases Fourier/Legendre/B-spline (12 new), 4D-4 weight or regularisation study (basis chosen by Ehsan/ChatGPT), 4D-5 sensors 1000/500/250/100/50 (30), 4D-6 other mechanisms C2-C6 (needs approval of amplitudes and runs).
- Files: `step4d_*.py`, `collect_step4d*.py`, `run_step4d_{1..6}.sh`, `test_step4d.py`; no earlier file changed. PART=i/n is 0-based here (4C was 1-based).
- **Implemented and CPU smoke-tested** (`test_step4d.py`, stand-in model). The 4D trainer reproduces the 4C trainer bit for bit on CPU (PET and constrained R-PET). **Not verified on GPU. Production pending.**
- Local 4D-1 (CPU, saved 4C-C maps only, 45 checks PASS): rank P 46, M 45; observable energy of q 0.9955; minimum-norm recovery rel L2 0.0672, correlation 0.9977; learned constrained correction eps 0.5 (val, one field): error norm 82.5 = observable 73.3 / unobservable 37.8 (zero correction 69.5). Server run adds all-field inference.
- Choices to review: coefficient lr 5e-3 (LR_COEF); Fourier integer basis contains q exactly; sensor nesting by farthest-point order; 4D-4 validation-only; C4-C6 amplitudes proposed only.
- Verified the quoted 4C-C numbers: 1.26 / 31.45 / 1.20 % are means over both starts; correlation 0.309, rel L2 1.218, amplitude 1.015 are TEST values (val 0.304, 1.219, 1.013).
- 2026-12-27 (end of build): `test_step4d.py` **52 checks PASS** on CPU; 4D-1 checkpoint-inference path tested with tiny runs (15 PASS); launcher list/guards tried locally (preflight/verify need the server). Commands, resume and estimates: `code/darcy_pe/STEP4D_run_guide.md`. Code committed and pushed to GitHub (d711816, 2026-12-27); server not yet pulled. Waiting for Ehsan. 4D-1 minimum-norm numbers use exact projections of the true q (ideal case: no pressure or discretisation error).
- 2026-12-27: **Step 4D-1 executed and verified on GPU** (results 1113720, code ab19bb2): verify 12 PASS, analysis 45 PASS, collector 0 failed. Laptop check: archive sha256 7bc7bbb8..., manifest (50) 0 mismatches, code hashes match; unpacked into `runs_new/pe_plan/step_4D_1/`. All-field checkpoint inference, eps 0.5 test, constrained E (f0 0.936): error norm 84.6 (observable 74.9, unobservable 39.3), zero correction 69.5, minimum-norm 4.67, Pearson 0.309, rel L2 1.217; unrestricted U: 77.5 / 70.8 (two starts). Tables: `learned_correction_decomposition.csv`, `projection_family_comparison.csv`. No interpretation. Next: 4D-2 (not started).
- 2026-12-27: **Step 4D-2 executed and verified on GPU** (results 8fcc481, 17/17, collector PASSED; archive sha256 1a3abf0c..., manifest 195 0 mismatches, code hashes match; unpacked into `step_4D_2/`). eps 0.5 test (correction rel L2 / Pearson / error norm; zero correction = 1.0 / - / 69.5): A true p, unrestricted 1.086/0.303/75.5; B true p, constrained 1.212/0.306/84.2; C pretrained PET p 1.080/0.220/75.0; D fine-tuned PET p 1.227/0.309/85.3; **E supervised oracle 0.920/0.456/64.0**. Joint 4C constrained: 1.217/0.309. Network (`ResidualEquation`, 4-64-64-1 SiLU) has no output bound.
- **Unverified hypothesis:** lr 5e-5 over 6180 updates is too small for this network to form the target (oracle fails too). If so, 4D-3 is confounded: coefficients use lr 5e-3. Proposed check (not in the plan, needs approval): supervised fit of the same network with larger lr on the laptop.

## 25. PE plan Step 4D-X: physics-guided cross-attention (2026-12-27)
Inserted before 4D-3 (Ehsan). 4D-3..4D-6 and the proposed correction-net learning-rate check are **pending, not cancelled**. (Ehsan's request also names a "Step 4D-2B"; no file here defines it.)
- Fact: every PE-RPET run up to 4D-2 used the Green bias in self-attention only; `cross_bias` was "none".
- Mechanism reused unchanged: `code/darcy_pe/rpet_darcy/models.py` (`CoarseGreenBias`, byte copy of R-PET `ebd0e78`, sha256 4feb23ab...). Strength 0.5, grid 24, floor 1e-6, same as the validated runs.
- Old validated result (`darcy_cross_green_confirm`, 3e27a1c/4c7e338, 5 seeds, test): sensor vs none -8.53% rel L2, constant vs none -8.05%, sensor vs constant -0.51%, PDE residual +7.39%. Old setup differs from PE-RPET: self-attention alpha 2.0 (m=4) vs 0.5, w_pde 0 vs projected 3.5e-4 with unknown f, 150 vs 60 epochs, fp16+EMA vs float32. Same pretrained checkpoint file. The old gain is not guaranteed here.
- Matrix: XA PET, XB +constant, XC +sensor, XD constrained R-PET, XE +constant, XF +sensor. X1 frozen (24 evaluations); X2 joint, eps 0/.1/.25/.5 x f0 .936/2.0 = 48 (`pilot` = 12 at eps .5; 4C-C XA/XD reused only if the epoch-1 replay passes, `FRESH_CONTROLS=1` retrains); X3 optional sparse sensors (40, separate authorisation).
- Files (all new): `step4dx_{common,models,attention,diagnostics,train,frozen,verify,drive}.py`, `collect_step4dx*.py`, `run_step4dx_{common,1,2,3}.sh`, `test_step4dx.py`, `STEP4DX_design.md`, `STEP4DX_run_guide.md`. Outputs `runs_new/pe_plan/step_4D_X{1,2,3}/`.
- **Implemented; CPU smoke test 64 checks PASS** (tiny untrained stand-in; XA/XD equal the 4C trainer bit for bit; strength 0 equals XA). After the test, only the collector's table columns were edited and the pilot collection rerun. **Not verified on GPU; no production run.** Code not yet committed.
- Time figures in the run guide are estimates.
- 2026-12-27 fix: on the GPU the X2 collection crashed (KeyError `trainable_parameters`): reused 4C-C XA/XD runs never recorded parameter counts. `collect_step4dx.py` now leaves those cells blank and notes it in validation.txt. Test now covers collection with reused runs: 65 checks PASS. Collectors are not hashed, so finished runs stay valid; rerun only `collect`.
- 2026-12-27 **X2 pilot executed** (cs-227162, results cccbb53, code 17b0abb): collection PASSED, 12/12 runs, epoch-1 replay of 4C-C reproduced (XA/XD reused); local check: 272 manifest files hash-match the archive (29.8 MB). eps .5, seed 0, val/test pressure rel L2 (f0 .936; f0 2.0 agrees within 1e-6): XA .013299/.013028, XB .012413/.012110, XC .012131/.011882, XD .013308/.013037, XE .012418/.012116, XF .012135/.011887. Learned f 1.012-1.013. XD/XE/XF correction vs truth: rel L2 ~1.22, Pearson ~.30. Raw record only, no selection. Full X2 archive will likely exceed GitHub 100 MB (estimate ~4x pilot): split in the collector before collecting full X2.
