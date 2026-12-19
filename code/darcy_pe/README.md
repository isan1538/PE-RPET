# Darcy parameter estimation: PET vs R-PET

**Unknown parameter: the source term f** in

    -div(a(x) grad u(x)) = f   on [0,1]^2,   u = 0 on the boundary.

The Darcy data (`darcy_clean.npz` of the R-PET project, 141 x 141 grid, 819/102/103 fields)
were made with f = 1. Everything else stays as in the R-PET Darcy benchmark: 1,000 sensors of
(u, a) per field (sensor seed 123), full permeability a inside the PDE residual, same network.

Why f: it is the only scalar in the equation (a is a whole field per sample), and it plays
the role Re played for the cylinder wake. It is identifiable: under the benchmark's own
finite-volume stencil, the true fields give f* = mean(L_h u) = 0.9956 (all cells, computed at
resolution 41 in the local smoke test; the run prints the 141-grid value in `run.json`).
Scaling a by c is the same as scaling f by 1/c, so "permeability scale" would be the same
experiment.

How f is learned: f = exp(log_f), its own AdamW group (lr_f 5e-3, no weight decay), same
warm-up + cosine schedule as the network. Gradient comes only from the PDE term
`w_pde * mean((L_h u_hat - f)^2)`, w_pde = 0.01 (the benchmark's effective PDE weight).
R-PET adds its learned correction delta(x, y, u, a) to that residual. delta can output a
constant, so it can take over part of f's job; that is the expected failure mode and what
the comparison tests (same hypothesis as for Re, never tested there).

Start: data-stage checkpoints of the R-PET benchmark (`runs_remote/full/darcy/nobs_1000`,
PET from `pet_data`, R-PET from `rpet_data`). They were trained with no PDE term, so they
carry no information about f. Default matrix: PET and R-PET x starting f 2.0 and 0.5 x
seeds 0-2 = 12 runs, 60 epochs each, fp32 (fp16 rounding is amplified by 1/h^2).

## Files
| File | Purpose |
|---|---|
| `darcy_pe.py` | One run. `--method pet|rpet`, `--f_init`, `--init_checkpoint` |
| `run_darcy_pe_remote.sh` | GPU matrix launcher (resumable, `DRY_RUN=1`, `JOBS`) |
| `summarize_darcy_pe.py` | `analysis/summary.md`, `runs.csv`, `f_history.png` |
| `rpet_darcy/` | Unchanged copies of the R-PET model code (see `SOURCE.md`) |

Per run: `run.json`, `f_history.csv` (f every 10 updates, mean residual, mean delta),
`history.csv` (per epoch), `result.json`, `final.pt`.

## Remote GPU (2x RTX A6000, `qmb16@cs-227162` via `eros.cs.txstate.edu`)
```bash
ssh -J <you>@eros.cs.txstate.edu qmb16@cs-227162
cd ~ && git clone https://github.com/isan1538/PE-RPET.git   # first time; later: cd ~/PE-RPET && git pull
cd ~/PE-RPET/code/darcy_pe
DRY_RUN=1 bash run_darcy_pe_remote.sh                                  # check paths/commands
RUN_TAG=pilot SEEDS=0 F_INITS=2.0 EPOCHS=1 bash run_darcy_pe_remote.sh  # ~5 min pipeline check
tmux new -s darcype
RUN_TAG=main GPU=0 JOBS=4 bash run_darcy_pe_remote.sh 2>&1 | tee -a darcy_pe_main.out
```
Results: `~/PE-RPET/runs_new/darcy_pe/main/analysis/summary.md`. The launcher uses the
R-PET venv `~/RPET/RPET/.venv-gpu` and expects the R-PET clone at `~/RPET/RPET`
(override with `RPET_CODE=...`).

Time (estimate, not measured on the A6000): the benchmark's fp16 physics stage took about
22 s per epoch there; fp32 with two PDE fields per step should be 3-4x slower, so roughly
1-1.5 h per run alone, and about 4-6 h for the 12 runs with JOBS=4.

## "Find only f" checks (no training of f)
| Script | Question |
|---|---|
| `oracle_f_check.py` | Steps 1-2: f from the TRUE fields, and from damaged true fields (blur, scale, noise). CPU, minutes. |
| `frozen_f_check.py` | Step 3: freeze a trained PET / R-PET and read f = mean(L_h u_hat) from its field; splits f into the four edge fluxes and reports edge vs interior error. |

Why the edges: the conservative stencil telescopes, so mean(L_h u) is the total flux through the
boundary divided by the cell count. A field that is too smooth at the edges gives f too small.
```bash
cd ~/PE-RPET/code/darcy_pe && git pull
R=~/RPET/RPET/code; D=$R/runs_remote/full/darcy/nobs_1000
python frozen_f_check.py --data_path $R/darcy/data/darcy_clean.npz --out_dir ../../runs_new/darcy_pe/frozen \
  --ckpt pet:pet_data_s0=$D/pet_data/pet/seed_0/best.pt --ckpt rpet:rpet_data_s0=$D/rpet_data/rpet/seed_0/best.pt \
  --ckpt pet:pet_final_f2.0_s0=../../runs_new/darcy_pe/main/pet_f2.0_s0/final.pt \
  --ckpt rpet:rpet_final_f2.0_s0=../../runs_new/darcy_pe/main/rpet_f2.0_s0/final.pt
```
