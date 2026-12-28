# To Ehsan

## 2026-12-17 — Entry 1: your Summer 2026 Reynolds-number work, recovered

### The short version
You wanted a model to look at a few measurements of flow past a cylinder and tell you the
Reynolds number. The true value is **100**.

- Your best results come from **plain PET: 99.49 and 99.38** (about 0.5 % off).
- **R-PET (with the learned correction) did worse: about 92 to 97** in the long runs.
- Each number is one run with one random seed, and the two models were not run with
  matching settings. So this is a strong hint, not a proof.
- I found **mistakes in the summer slides** and a **problem in how reconstruction error
  was measured**. Please read those two sections before you present any of this.

### What we wanted to learn
1. Can the model recover Re from scattered measurements?
2. If we tell the model a wrong Re (150) and do not let it change it, does R-PET's
   correction protect the reconstructed flow?

### The data and the idea
The data is the well-known cylinder-wake simulation: 5,000 points at 200 moments. The model
sees a small random set of them (usually 500 or 1,200) with velocity (u, v) and pressure (p).

Re sets how "sticky" the fluid is: viscosity ν = 1/Re. So Re = 100 means ν = 0.01.

Think of Re as a knob. The model has to do two things together: match the measurements,
and obey the Navier–Stokes equations. The equations contain ν. If the knob is wrong, the
equations do not balance, and training turns the knob to reduce the imbalance.

In code: a hidden number `raw_Re` is squeezed into the range 1 to 300
(`Re = 1 + 299·sigmoid(raw_Re)`), then ν = 1/Re goes into the equations. Only the
equation error teaches it.

- **PET** = transformer with physics built into its attention, plus the exact equations.
- **R-PET** = PET plus a small extra network that may add a "missing term" to the
  equations, and a learned adjustment to attention.

A likely reason R-PET reads low: the extra term can do some of the viscosity's job, so the
data cannot fully tell the two apart. We have not tested this.

### What we tried, in order
1. **May 19–25:** built forward R-PET (Re fixed) and tested it.
2. **May 30–31:** made Re trainable, starting at 20. Estimates were poor: 16 after 1,000
   steps, 81 after 20,000. The data part of the loss had a small weight (0.1).
3. **May 31 – June 1:** raised the data weight to 1.0 and trained longer. PET reached
   **99.49**. R-PET reached 92.25.
4. **June 2–10:** tried starting values 20, 50, 90, 110, 130. R-PET with 1,200 points ended
   between 94.86 and 97.24 from every start. PET from 110 ended at **99.38**.
5. **June 22 – July 3:** fixed Re at 100 or at the wrong 150, five seeds each.
6. **July 1–9:** ordinary neural-network PINNs for comparison. When asked to estimate Re
   they only reached **57** (100 points) and **66** (500 points). Their settings differ, so
   this is a rough comparison.

### What the key numbers mean
- **Re error %**: how far the estimate is from 100. 99.49 means 0.51 %.
- **Relative L2 error**: size of the mistake in the flow field divided by size of the true
  field. 0.01 means about 1 %. Smaller is better.
- **PDE residual**: how badly the predicted flow breaks the equations. Smaller is better.
- **Seed**: the random starting point. One seed is one try.

| Model | Start | Points | Estimate | Evidence (under `results/`) |
|---|---|---|---|---|
| PET | 50 | 500 | 99.49 | `recovered_from_git/runs/2026-06-01_0bc75b2_PE_physics/` |
| PET | 110 | 500 | 99.38 | `inverse/PE_delta0_init110/` |
| R-PET | 50 | 1200 | 97.24 | `inverse/PE_Res110/` (the folder name is wrong) |
| R-PET | 130 | 1200 | 96.76 | `inverse/PE_Res130/` |
| R-PET | 90 | 1200 | 95.74 | `inverse/PE_Res90/` |
| R-PET | 20 | 1200 | 95.14 | `inverse/PE_Res20/` |
| R-PET | 110 | 500 | 93.92 | `recovered_from_git/runs/2026-06-02_905fd31_PE_Res110/` |

All runs are in `results/ledger.csv` (open it in Excel).

### Mistakes in the summer slides
The folder names did not match what was actually run.
- The slide shows "start 50 → 77.02". That was a **short 5,000-step run**. The full run
  from 50 gave **97.24**.
- The slide shows "start 110 → 97.25". That run actually **started at 50**.
- So the story "one start got stuck in a bad solution" is **not supported**.
- "R-PET is the only method that improves when Re is wrong" is true for seed 0 only.
- "PET and R-PET clearly beat PINN" does not match the saved PINN runs under the original
  way of measuring.

### The measurement problem
When the old code scored the flow at time step 100, it **gave the model the true velocities
of every point at that time** and then asked it to predict those same velocities. That is
like handing a student the answer sheet. It also used the model in a way it was never
trained for, so scores jumped around a lot.

I re-scored the saved models giving them only their own training points. All old numbers
reproduced exactly first, so the comparison is fair to the files. Errors in the long runs
became much smaller (below 2 %). With five seeds:

| | Correct Re (100) | Wrong Re (150) |
|---|---|---|
| PET | **0.51 %** | 1.78 % |
| R-PET | 0.86 % | **1.33 %** |

This is interesting: R-PET was better than PET on all five seeds when Re was wrong, and
worse on all five when Re was right. But I chose this way of scoring after seeing the
problem, and it covers one time step. Confirm it with new runs before claiming it.

The Re estimates do not depend on this scoring step.

### What is still uncertain
- Whether PET is truly better than R-PET at estimating Re (settings differ, one seed).
- How much pressure measurements help: we used them, and many studies do not.
- Estimates were still rising slowly when training stopped.

### What I could not find
- Any console logs or command history for the runs.
- The saved model and numbers for the start-120 run (only its plots; about 88), and for the
  start-110 plot in `PE_Res110/` (about 96, read from the picture).
- Final numbers for one interrupted run (`PE_Res_new_110`, stopped at 12,200 steps).
- Which exact script made the runs before the evening of May 31.
- Which GPU and library versions the summer runs used.

### What I did today, and why
- Found the work in `D:\TXU\2026 Fall\ADAPT\RPET`. It contains everything in your Summer
  copy plus more runs. Its Git history held 26 earlier saved models that had been overwritten.
- **Moved** that folder's files into this repository, after checking every copy. They are
  still in the ADAPT Git history, and your `2026 Summer` copies are untouched. In ADAPT the
  removal is **not committed**. To undo it:
  `git -C "D:\TXU\2026 Fall\ADAPT" checkout -- RPET`
- Copied (not moved) the dataset, your July packaged code, the related ADAPT estimator
  code, and two notes.
- Verified: all 678 files match their checksums; 52 saved models reproduce their saved
  scores; a 3-step training run of the main script works.

### How to check it yourself
Run these in this folder, with a Python that has PyTorch (on your laptop,
`D:\anaconda3\python.exe`):
```powershell
python tools/verify.py --reevaluate
```
It checks the files, reads the 99.38 result, reloads that model, and shows both ways of
scoring. To look without Python: open `re_history.csv` or `re_estimation_curve.png` in any
run folder.

### A safety note
While searching I saw **GitHub access tokens written in plain text** in
`D:\TXU\2026 Summer\useful command.txt` and `D:\TXU\2026 Fall\ADAPT\git commands.txt`.
The second file is tracked by Git in ADAPT and is in both of its GitHub remote branches
(`origin/main` and `PE/main`, as last fetched). I did not copy them here. Please revoke those tokens on
GitHub and make new ones.

### Next step
Run PET and R-PET with **identical** settings: 500 points, 50,000 steps, warmup 1000,
starts 50 and 130, three seeds each (12 runs, about 5 hours or more each). The exact command
is in `MEMORY.md`, section 10. Score the flow with the training points only.

## 2026-12-17: pushed to GitHub
The repository is now on GitHub at https://github.com/isan1538/PE-RPET (branch `main`,
set as `origin`). The remote was empty, so nothing was overwritten. The large files that
Git does not track (`*.pt` checkpoints, `*.mat` data, `*.rar`) stay on this computer only.
I checked the pushed files for GitHub tokens and found none.

## 2026-12-17: Darcy parameter estimation with PET and R-PET (code ready, not yet run)

### What I built
Code that treats one number in the Darcy equation as unknown and lets PET and R-PET find it.
The equation is `-div(a grad u) = f`. I chose **f, the source term** (the right-hand side).
The data were made with f = 1, so we know the answer. It is the only single number in the
equation (the permeability a is a whole map per sample), so it plays the role Re played for
the cylinder.

Think of f as how hard the pump pushes. The model sees 1,000 sensor readings per sample and
must reproduce the pressure field while obeying the equation. If its guess for f is wrong,
the equation does not balance, and training moves the guess.

### Why R-PET may struggle here
R-PET has a small extra network that adds a "missing term" to the equation. That term can be
a constant, which is exactly what f is. So R-PET can blame part of a wrong f on its missing
term. This experiment tests whether that happens. It is a guess, not a result yet.

### What is ready
- `code/darcy_pe/darcy_pe.py`: one run (`--method pet` or `rpet`, `--f_init` = starting guess).
- `code/darcy_pe/run_darcy_pe_remote.sh`: runs 12 jobs on the GPU server (PET and R-PET,
  start at f = 2.0 and 0.5, seeds 0, 1, 2).
- `code/darcy_pe/summarize_darcy_pe.py`: the results table and a plot of f over training.
- Both methods start from the already-trained Darcy models of the R-PET project, which never
  saw the equation, so they know nothing about f.
- Checked: both methods run end to end on a small version on this laptop. The full size
  needs the server.

### How to run it on the server
See `code/darcy_pe/README.md`. In short, on the GPU server:
```bash
cd ~/PE-RPET/code/darcy_pe
RUN_TAG=main GPU=0 JOBS=4 bash run_darcy_pe_remote.sh 2>&1 | tee -a darcy_pe_main.out
```
The table appears in `~/PE-RPET/runs_new/darcy_pe/main/analysis/summary.md`.
Expected time is my estimate: about 4 to 6 hours for all 12 runs.

## 2026-12-18: Darcy experiment finished on the GPU server
All 12 runs completed (about 8 hours, 4 at a time). The true f is 1. Neither model found it:
PET ended near 0.506 from both starting guesses (about 49 % off); R-PET ended at 0.06 from
start 0.5 and 0.32 from start 2.0 (68 to 94 % off). The reconstructed pressure field was
equally good for all four settings (test error about 0.159), so the models fit the data but
read f wrongly. R-PET being worse and start-dependent fits the guess that its extra term
swallows part of f, but PET is also wrong, so the cause is not yet known.
Numbers are in `~/PE-RPET/runs_new/darcy_pe/main/analysis/summary.md` on the server (not yet
copied to this computer). Next: look at `f_history.png` and `f_history.csv` per run, and check
whether f* under the 141-grid stencil and the PDE residual of the pretrained fields explain 0.5.

## 2026-12-18: can the equation alone find f? (oracle check, no model)
I asked: if the pressure field were known, would the Darcy equation give f = 1? New script
`code/darcy_pe/oracle_f_check.py` (results in `runs_new/darcy_pe/oracle/`, not in Git).
- True fields give f = 0.9939, so f is findable (the 0.6 % is the grid's own error).
- Adding random noise or random smooth errors to the fields, even 16 %, does not move f.
- But a small *smoothing* of the fields does: 0.9 % error gives f = 0.61, 2.9 % gives 0.50.
  PET ended at 0.506, so a slightly too-smooth field is a good suspect.
- Reason, checked by computation: the average of the equation's left side over the square equals
  the total flow through the edges of the square. So f depends only on how steep the model's
  pressure is at the edges. A model that is a little too smooth near the edges gets f too small.
- This is a suspect, not a proof for the real models. Next: freeze the trained PET and R-PET
  models on the server and read f from their fields directly (Step 3), then test R-PET's extra
  term (Step 4).

## 2026-12-18: Step 3 script ready (read f from the frozen trained models)
New `code/darcy_pe/frozen_f_check.py`. It takes a trained PET or R-PET, changes nothing in it,
and computes the best f for its pressure field by simple averaging (no training). It prints it
next to the same number for the true fields (0.994), and it splits f into the four edges of the
square, so you can see where flow is lost. It also compares the model's error near the edges with
its error in the middle. Tested here on a random model and on a tiny real checkpoint; it has not
been run on the real server models yet. The command is in `code/darcy_pe/README.md`.
What to look for: if the models trained only on data (before f was learned) already give f near
0.5, then the data-stage fields cause the wrong f, and not the later joint training.

## 2026-12-18: Step 3 result, and it overturns my earlier guess
I ran the frozen check on the server (seed 0). Best f read straight from each model's field:
- Models trained on data only (before f was learned): **f = 0.936** for both PET and R-PET. Their
  fields are good (error 1.2 %). So when the network is frozen, "only find f" works to within 6 %.
- The same models after joint training: **PET 0.502, R-PET 0.357**, and the pressure error jumps
  from 1.2 % to 15.8 %. Flow through all four edges falls to about half.
So the wrong f is made during joint training, not by the pretrained fields. My earlier
suspicion (field too smooth) was wrong for these models, and the "R-PET's extra term absorbs f"
idea is not needed to explain PET's failure. Why joint training wrecks the field is not known yet.
Leading suspect: the equation error right at the permeability jumps, which the code notes makes up
96 % of the reference residual; while f is wrong, the network bends the field to fit it.
Next experiments (all use existing code): freeze the network and train only f; joint training
with `--exclude_jump_cells`; joint training starting from f = 0.936.

## 2026-12-19: follow-up runs ready (f-only from several starts, joint training from a good f)
New option `--freeze_network` in `darcy_pe.py` (only f learns; the network is untouched) and a
launcher `code/darcy_pe/run_darcy_followups.sh` that runs two stages one after the other on the
GPU server:
1. f only, network frozen, starting guesses 0.3, 0.936, 2.0, 4.0 (PET and R-PET, 10 epochs).
   If f finds itself, all start points should end near 0.936.
2. Joint training (network and f together) starting from a good f, 0.936 and 1.0 (PET and R-PET,
   60 epochs, one seed). The question: does the pressure error still jump from 1.2 % to 16 %?
Tested only on a small laptop run (f moved, nothing broke). I did not use the laptop GPU: the
trained models live on the server and the full-size run filled the 4 GB card earlier.

## 2026-12-19 - follow-up runs finished
- f-only runs: all starts (0.3, 0.936, 2.0) end at 0.936; PET = R-PET. Start 4.0 ended at 1.04 (likely needs more epochs, untested).
- Joint training from a good f still fails: f falls to 0.50 (PET) or 0.08 (R-PET) and field error rises from 0.013 to 0.158. So the bad start was not the cause.
- Next idea: leave permeability-jump cells out of the physics term and rerun joint training.

## 2026-12-19 - two new follow-up runs built (not run yet)
- A: alternate training (3 epochs f only, 3 epochs network only, repeat). B: joint training that ignores cells next to permeability jumps. Launcher: code/darcy_pe/run_darcy_followups2.sh.

## 2026-12-19 - follow-up 2 finished
- Alternating training: no help (f 0.47 PET, 0.60 R-PET; field error 0.17).
- Ignoring jump cells: much better (f 0.85 PET; field error 0.057) but not as good as the frozen two-step method (f 0.936; field 0.013).

## 2026-12-19 - results pulled and checked
- Server results match the tables. In the alternating runs the first network phase alone already raised the field error from 0.013 to 0.22.
- Control still needed: continue training with the physics weight set to 0.

## 2026-12-20 - Review of saved Darcy and Reynolds results
The Darcy runs are complete through the December 19 follow-ups. No new training today.
New diagnostic from the last logged training windows in [low start](runs_new/darcy_pe/nojump/rpet_f0.936_s0/f_history.csv) and [high start](runs_new/darcy_pe/nojump/rpet_f2.0_s0/f_history.csv):
the field alone implies f = 0.8153 and 0.8159. The average learned correction is -0.1475 and +0.0254, while fitted f ends at 0.6742 and 0.8478. These are window averages alongside final estimates, not exact checkpoint identities. The correction appears to trade off with f. This does not explain the pressure damage in plain PET.
Next compare the same PET restart with and without PDE loss (--w_pde 0, pressure only for scoring), then repeat both no-jump R-PET starts with --no_equation_correction and attention kept on. Compare against [frozen](runs_new/darcy_pe/fonly/analysis/summary.md) across seeds. Matched Reynolds comparison remains pending.
I used Get-Content, Import-Csv and Select-String to check the [Reynolds ledger](results/ledger.csv), Darcy run.json settings, summaries, training histories and [loss code](code/darcy_pe/darcy_pe.py). The goal was to see why estimates change. The first test checks whether restarting alone hurts pressure. The second checks whether the extra correction takes over part of the source. Only the two project notes changed.

## 2026-12-20 - Claude implementation handoff
Prepared [Claude_PE_RPET.md](Claude_PE_RPET.md) with PowerShell Set-Content after checking the notes and launcher with Get-Content. It separates coding from scientific review and specifies which logs to return. The next task is the PET restart control only. No experiment was implemented or run. Later stages require Ehsan's explicit instruction.

## 2026-12-20 - PE plan Step 1A code built (not run)
Following [Claude_PE_RPET.md](Claude_PE_RPET.md), I built only Step 1A: continue plain PET from the original pretrained checkpoint with the physics weight at 0, f frozen at 0.936, seed 0. New files in `code/darcy_pe/` (old scripts untouched): `darcy_pe_v2.py`, `pe_plan_common.py`, `pe_plan_preflight.py`, `run_pe_plan_step1a.sh`, `collect_pe_plan.py`, `test_pe_plan_step1a.py`. The test script passed on the laptop: v2 matches the old script exactly update by update, f stays bit-for-bit fixed, and the physics term adds exactly zero gradient. Nothing was run on the GPU, pushed or committed by me. Next: you commit/push, pull on the server, run the preflight, run Step 1A, collect, and send the archive for review. Later steps wait for your instruction.

## 2026-12-20 - Step 1A executed, pulled and checked
Step 1A ran on the server and its results were pushed (`09577f5`) and pulled here. Checked: run complete (6180 updates, 60 epochs), f unchanged, physics gradient exactly zero at every measurement, no NaN, collector 40/40 checks passed, no weight files in Git. Raw numbers are in [result.json](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/result.json) and the [archive](runs_new/pe_plan/_collected/pe_plan_step_1A_cs-227162_20261220T214405Z.tar.gz). I have not interpreted them. Next: you review with ChatGPT; Step 1B only after you say "Proceed to Step 1B".

## 2026-12-20 - Step 1A review
Get-Content and Import-Csv confirmed [completion and fixed source](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/result.json) and [zero weighted physics gradient](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/grad_diag.csv). [Validation pressure error](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/diagnostics.csv) went from 1.314% to 1.292%, versus [15.657% after joint training](runs_new/darcy_pe/goodstart/pet_f0.936_s0/history.csv). Restart alone did not reproduce the damage in this seed. Recommend [Step 1B](Claude_PE_RPET.md) to test physics weights with trainable f. Awaiting Ehsan's go-ahead. No training launched.

## 2026-12-20 - Step 1B code built (not run)
After your go-ahead I built Step 1B only: plain PET restarted four times from the same pretrained checkpoint as Step 1A, f trainable from 0.936, physics weights 0.00001, 0.0001, 0.001 and 0.01, one after the other. New launcher `code/darcy_pe/run_pe_plan_step1b.sh`; the training script, preflight and collector were extended (Step 1A diagnostics unchanged). Tests passed on the laptop: the 0.01 run matches the old script update by update, all four runs start from identical measurements, the guards reject wrong settings, and the collector passes on a synthetic layout and still passes on the real Step 1A data. Nothing ran on the GPU. No interpretation, no winner chosen, Step 2 not started. Next: commit/push, server pull, preflight, run, collect.

## 2026-12-20 - Step 1B results pulled and checked
I pulled `f5d83d5` (your server push) and checked it. All four runs (w_pde 0.00001, 0.0001, 0.001, 0.01; f trainable from 0.936) finished: 6180 updates, 60 epochs, 16 evaluation epochs each. The collector reports 225/225 checks passed with 10 warnings (allowed argument differences vs goodstart and the three untracked `.out` files on the server tree). Epoch-0 values, checkpoint hash and data hash are identical across all five runs including the Step 1A reference. The 0.01 run's arguments equal goodstart except `output_dir`. No weights were pushed. The raw final table is in [MEMORY.md](MEMORY.md) section 14 and in the archive `runs_new/pe_plan/_collected/pe_plan_step_1B_cs-227162_20261221T030933Z.tar.gz`. I did not interpret the numbers or rank the runs. Step 2 is not built; I am waiting for ChatGPT's review and your "Proceed to Step 2".

## 2026-12-20 - Step 1B review
Get-Content and Import-Csv verified completion, final errors and gradients in [Step 1B](runs_new/pe_plan/step_1B/pet/) against [Step 1A](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/result.json). The [lowest tested positive weight](runs_new/pe_plan/step_1B/pet/wpde_0.00001/seed_0/result.json) gave the best joint result. Increasing the weight reduced validation equation error while worsening both pressure and source accuracy. One seed and a near-true start limit the conclusion. Recommend proceeding to the original Step 2 no-jump ablation unchanged for comparability. Keep the low weight as a candidate for later validation. No new training or change to the plan.

## 2026-12-20 - What Step 1B taught us about Darcy flow

**Ehsan, the biggest improvement came from giving the physics equation less influence during training.** With the original setting, PET estimated only about half of the true source. With the smallest weight we tried, it recovered about 95% of the source. The [saved results](runs_new/pe_plan/step_1B/pet/wpde_0.00001/seed_0/result.json) also show why we need another test. PET started close to the right answer.

### What are we asking PET to learn?

Imagine water moving through a material. Water passes through some areas more easily than others. We know how easily water moves through each area, and we have pressure readings at selected locations. We want PET to fill in the pressure map and estimate how much water is being added throughout the material. We call that source strength **f**. In this dataset the [known answer is 1](runs_new/darcy_pe/oracle/oracle_f_check.md).

During training, PET gets feedback from the measured pressures and from the Darcy equation. The setting called **w_pde** controls how much the equation influences each update. A larger weight makes the model pay more attention to errors in the equation.

### Why we restarted training

We already had a model that predicted pressure well. When we continued training it to learn f, the pressure map got worse. We wanted to know whether simply restarting training caused the damage.

In [Step 1A](runs_new/pe_plan/step_1A/pet/restart_control_wpde0/seed_0/diagnostics.csv), we turned off the equation's influence and kept f fixed. Validation pressure error started at 1.31%, briefly rose to 1.69% at epoch 6, and finished at 1.29%. Restarting alone did not reproduce the large drop in accuracy. Since f was fixed, this run tells us nothing about how well PET could learn it.

### What changed in Step 1B

We went back to the same pretrained model for each run. We let PET update both the pressure map and f. We kept the [starting value of 0.936, random seed and training schedule](runs_new/pe_plan/step_1B/pet/wpde_0.00001/seed_0/command.txt) the same and changed only the physics weight across the joint runs.

Each weight below links to the saved result. Source error measures how far f is from the known answer. Test pressure error measures how far the predicted pressure map is from the reference map on test examples. Smaller errors are better. The last column measures how closely the predicted map follows our numerical equation on validation examples. It is a mean squared error, not a percentage.

| Physics weight | Final f | Source error | Test pressure error | Equation error |
|---|---:|---:|---:|---:|
| [0.00001](runs_new/pe_plan/step_1B/pet/wpde_0.00001/seed_0/result.json) | 0.9481 | 5.19% | 1.70% | 10.98 |
| [0.0001](runs_new/pe_plan/step_1B/pet/wpde_0.0001/seed_0/result.json) | 0.9002 | 9.98% | 2.47% | 10.32 |
| [0.001](runs_new/pe_plan/step_1B/pet/wpde_0.001/seed_0/result.json) | 0.7685 | 23.15% | 5.40% | 7.86 |
| [0.01](runs_new/pe_plan/step_1B/pet/wpde_0.01/seed_0/result.json) | 0.5040 | 49.60% | 15.82% | 3.81 |

### Why did a lower equation error come with a worse answer?

Read the table from top to bottom. Every time we increased the weight, the equation error fell, but both the source estimate and pressure map became less accurate. If we had chosen a model using equation error alone, we would have picked the worst pressure map in this table.

One possible reason is how we calculate changes in pressure between neighboring grid points. A small error in pressure can become a large error in the calculated flow, especially where the material changes sharply. The model may then change an otherwise accurate pressure map to reduce that penalty. Our [earlier experiment excluding those locations](runs_new/darcy_pe/nojump/analysis/summary.md) supports this explanation, but we have not isolated the exact cause.

We also checked the direction each part of the training objective wanted to move the network. This direction is called a gradient. When the directions oppose each other, an update that helps one goal can hurt the other. On the final sample batch we checked, the direction score was [about -0.26 at the smallest weight](runs_new/pe_plan/step_1B/pet/wpde_0.00001/seed_0/grad_diag.csv) and [about -0.87 at the original weight](runs_new/pe_plan/step_1B/pet/wpde_0.01/seed_0/grad_diag.csv). A score closer to -1 means stronger opposition. This is a diagnostic from one batch. It cannot tell us what happened at every update.

### How much did learning the source really help?

The comparison depends on where we start. The improvement over the original joint run is large. The improvement over our simpler method is smaller.

In the [earlier frozen-network experiment](runs_new/darcy_pe/fonly/analysis/summary.md), we kept the pressure model unchanged and let only f move. From the same start, PET reached 0.9368 with 6.32% source error and 1.29% test pressure error. The best joint run reduced source error to 5.19% but raised pressure error to 1.70%. So the frozen model still gives the more accurate pressure map.

We also started very close to the answer. The best joint run moved f from 0.936 to 0.9481. We still need to check whether it can recover from a poor starting guess and repeat the result with different random seeds. The smallest weight we tried is a promising candidate. We have not established the best possible weight.

### Why Step 2 keeps the original setting

Step 1B used plain PET. [Step 2](Claude_PE_RPET.md) asks a different question. Can R-PET's extra correction do part of the source's job and leave us with the wrong f even when the pressure map looks good?

One correction changes which observations the model pays attention to. The other adds a learned term directly to the equation. We will compare each correction alone, both together and both switched off. We will use the [earlier no-jump settings](runs_new/darcy_pe/nojump/rpet_f0.936_s0/run.json), including the original weight of 0.01, to reproduce the conditions where the estimates disagreed. Changing the weight at the same time would make it harder to tell which change helped.

The key check is whether different starting guesses give similar pressure maps but different values of f, with the equation correction making up the difference. That would help explain why R-PET can fit the pressure data while missing the source. We can then test the smaller weight separately.

### What I checked today

I used Get-Content and Import-Csv to compare the saved result.json, history.csv and grad_diag.csv files with Step 1A. The [launcher](code/darcy_pe/run_pe_plan_step1b.sh) and [recorded command](runs_new/pe_plan/step_1B/pet/wpde_0.00001/seed_0/command.txt) show how the runs were made. I updated the project notes only. Step 2 is ready for your approval. No new training was launched.

## 2026-12-20 - Step 2 code built (not run)
After your go-ahead I built Step 2 only. Eight runs, one after the other: PET, R-PET with attention correction only, R-PET with equation correction only, and full R-PET, each started at f = 0.936 and at f = 2.0, with the no-jump protocol (w_pde 0.01, seed 0, 60 epochs). The attention-only run goes first. All four variants start from the same pretrained PET backbone, so a corrected model gives exactly the PET predictions at step zero; the code checks this and records it.

One thing you should know before running: the saved no-jump R-PET runs used a different pretrained checkpoint (the R-PET data-stage one), so these R-PET rows are a new matched experiment and not a rerun of those. The preflight prints how the two checkpoints differ. The plan said to stop and report if a matched comparison were impossible; with the shared PET checkpoint it is possible, so I went ahead and recorded the difference in every run.json.

Every run records the estimated f during training, the source implied by the pressure field alone, mean / RMS / standard deviation of the equation correction, the known residual before and after correction, gradient norms and cosines (backbone and each correction module), and checks that modules are active or absent. Final numbers come from the reloaded final checkpoint on fixed samples. I tested everything on a tiny model on the laptop and the collector on a synthetic layout. Nothing was run on the GPU, nothing was interpreted, no variant was chosen. Step 3 is not started. Commands are in the chat reply.

## 2026-12-21 - Step 2 results pulled and checked
All eight Step 2 runs finished on the GPU host and I pulled them. The launcher first failed because it was saved with Windows line endings; I fixed that (`a8f43ce`) before anything started, so no run was affected.

The server push did not include the collector archive, so I ran the collector here on the pulled files. All 548 checks passed, none failed. It gave 3 warnings: the R-PET rows use the PET checkpoint rather than the earlier R-PET one, so they are a new matched experiment, and the server working tree had three untracked `.out` files. All four variants start from identical weights and identical predictions.

The final numbers per run are listed in `MEMORY.md` section 16 and in the archive `runs_new/pe_plan/_collected/pe_plan_step_2_Isan_20261221T160655Z.tar.gz`. I have not interpreted them or picked a variant. Step 3 is not started; I wait for your word.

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

## 2026-12-21 - Step 3 code built (not run)
After your go-ahead I built Step 3 only. It is the Step 2 full R-PET run (both corrections, same pretrained PET weights, same no-jump setting, w_pde 0.01, seed 0, 60 epochs) with one change: in each sample, the learned equation correction has its weighted average removed before it is used. The weights are exactly the ones the physics loss uses, so the cells next to permeability jumps are left out. The centered correction goes into both the residual and the correction penalty. The average is not frozen, so training sees its effect. An empty mask stops the run.

The two completed Step 2 full R-PET runs are the controls and are not repeated. Each Step 3 run checks itself against its control before training: same arguments, same weights, same data and sensors, same initial predictions. It stops if anything differs. I also checked the exact launcher arguments against the real saved Step 2 files, and they match.

I tested the centering on a tiny model: constants vanish, adding a constant changes nothing, each sample is centered on its own, gradients pass through the average, and turning the switch off reproduces Step 2 exactly. The frozen final checkpoints in the tiny runs have per-sample means near 1e-12. Nothing ran on the GPU, nothing is interpreted, and Step 4 is not started. Commands are in the chat reply.

## 2026-12-21 - Step 3 completed and reviewed
The earlier pending status is superseded by commit e10c3b5. I used Get-Content and ConvertFrom-Json on run.json and result.json, and tar -xOf on the [archive](runs_new/pe_plan/_collected/pe_plan_step_3_cs-227162_20261221T180257Z.tar.gz). All 254 collector checks passed without warnings. Both runs matched their controls on data, sensors, starting weights and initial predictions.

| Starting source | Original R-PET | Centered R-PET | Test pressure error before and after |
|---|---:|---:|---|
| 0.936 | [0.654016](runs_new/pe_plan/step_2/rpet/rpetAE_f0.936/seed_0/result.json) | [0.821089](runs_new/pe_plan/step_3/rpet/rpetAEzm_f0.936/seed_0/result.json) | 5.829% to 5.832% |
| 2.0 | [0.849351](runs_new/pe_plan/step_2/rpet/rpetAE_f2.0/seed_0/result.json) | [0.821367](runs_new/pe_plan/step_3/rpet/rpetAEzm_f2.0/seed_0/result.json) | 5.824% to 5.831% |

The gap between answers fell from 0.195335 to 0.000278, a calculated 99.86% reduction. This is agreement, not accuracy. The true source is 1. Centering helped the lower start and hurt the higher one. [Plain PET](runs_new/pe_plan/step_2/pet/pet_f0.936/seed_0/result.json) still came closer. One random seed limits the conclusion.

The correction still varies locally but its average on the cells used in training is essentially zero. The validation pressure implies about 0.819 on those cells and 0.916 over all interior cells. True pressure gives about 0.992 and 0.994 respectively (linked Step 3 files). The remaining bias depends on how we calculate the source from pressure. This does not prove the mask alone caused it.

Next recommend the [Step 4 design review](Claude_PE_RPET.md). First compare the weak and strong estimates on true and frozen predicted fields without retraining. Match spatial coverage and keep the no-jump runs separate. Ask Ehsan to approve numerical choices before coding. No training launched during review.

## 2026-12-21 - Step 4A design review (weak-form Darcy diagnostic), no code, no runs
Ehsan said "Proceed to Step 4A" after ChatGPT reviewed Step 3. I read AGENTS.md, MEMORY.md, To Ehsan.md and the Step 4 text of Claude_PE_RPET.md, then inspected the data loader, the finite-volume operator, the normalization and the saved run.json files. I wrote the proposed mathematics in `code/darcy_pe/STEP4A_weak_form_spec.md` and checked its algebra only on random and manufactured fields (`code/darcy_pe/step4a_algebra_scratch_check.py`, not the diagnostic). Nothing was trained, no model or checkpoint was evaluated, Steps 1-3 were not touched.

What matters for the decision:
- The data are native 141x141 with permeability 3 or 12, forcing 1, and the stored true pressure is not exactly zero on the boundary (rms 5.9e-5 against interior rms 6.8e-3). The weak form does not need zero pressure on the boundary because test functions vanish there.
- If the weak form used the same harmonic face coefficients as the current operator, it would equal the existing strong-form residual weighted by the test function (difference 9e-13 in a random-field check). So the proposed weak form uses bilinear fields, 2x2 Gauss quadrature and directional harmonic/arithmetic cell coefficients, and I also report a "coverage-matched strong form" that separates the numerical-method effect from the spatial-weighting effect.
- The proposed 46 test functions come from geometry only. No true source value was used.
- No checkpoint (.pt) exists on this laptop. Eleven final.pt files and the pretrained PET best.pt are on the GPU server; read-only commands to check them were given in chat.
- Existing strong-form controls are no-jump runs. A weak run covers interface cells, so full-domain strong controls would need new runs at the training stage. The Step 3 no-jump results stay separate.
Next: wait for Ehsan's approval of the numerical choices (list D1-D7, D9 in the chat answer). Then implement and test the diagnostic, then run it on the server on frozen checkpoints. Step 4 training and Step 5 not started.

## 2026-12-22 - Step 4A diagnostic built and verified; frozen models not yet evaluated
Ehsan approved D1-D7 and D9 and asked for the diagnostic only (D8 deferred). I wrote the weak-form module, the V0-V4 verification, the frozen-model runner, a launcher, a collector and a test. All V0-V4 checks passed on the real data on the laptop (`runs_new/pe_plan/step_4A/verify_local/`); the end-to-end test (25 checks) used tiny untrained stand-in checkpoints, so no real model has been evaluated.

Points to know:
- The centering uses the same bilinear interpolation and Gauss rule as the weak residual; the identity holds to about 4e-16. A simple nodal mean would not satisfy it.
- The combined estimate is dominated by the global function: it carries 72% of the denominator, L35 20%, L20 8%. This follows from the approved max-normalised weighting.
- In the layered manufactured test, single small functions near the interface are off by up to 5e-4 (the 1e-4 limit is applied to the global and combined estimates).
- The server run stops if any checkpoint is missing or if its predictions do not reproduce the values saved by the original run.
Next: run preflight and `run` on the server, collect, push the small files. Waiting for Ehsan. Step 4B and Step 5 not started.

## 2026-12-22 (later) - first server run stopped at the safeguard; reference corrected
The run passed V0-V4 and stopped at the first model because I had compared the pretrained PET with a value written by the old R-PET training code. The server's number is identical, digit for digit, to what Steps 1A, 1B and 2 recorded for the same checkpoint before training, so the checkpoint and inference are correct. I changed the reference to that record, tightened the limit to 1e-4, reran the test (27 checks) and pushed. Rerun on the server: `git pull --ff-only`, then `RESTART=1 bash run_pe_plan_step4a.sh run`.

## 2026-12-22 - Step 4A results pulled and checked
The server run finished and passed all checks (17 algebra/manufactured, 10 true-field, 69 reproduction of earlier saved values; none failed). I also checked on the laptop that file hashes and the archive match, that the combined estimate follows from the saved A and B values, and that the true-field values recomputed here equal the server's. Raw values are in `runs_new/pe_plan/step_4A/diagnostic/results_table.md`; MEMORY.md section 20 lists the validation means. No interpretation, no ranking, no training. Next: send the archive to ChatGPT for review; D8 stays open. Waiting for Ehsan.

## 2026-12-22 - Step 4B-1 built: gradient calibration (no training), GPU run pending
**What was built.** Code for the three physics losses and a program that measures, at the pretrained PET starting point, how strongly each loss pulls on the network compared with the data and boundary losses. No weight is changed anywhere.

**Why calibrate.** The physics loss is multiplied by a weight. Step 1B showed 0.01 could overwhelm the data gradient. The three losses have different sizes, so the same weight would not mean the same strength.

**What each loss calculates.**
- Strong: the equation error at every interior grid point, squared and averaged.
- Projected strong: the equation error is first averaged with each of the 46 test functions, then squared.
- Weak: uses slopes of pressure against slopes of the test functions (integration by parts), then squared per test function.
R-PET adds its correction after removing the average that could imitate the source.

**Verified (laptop CPU only).** 51 algebra, gradient and manufactured-solution checks passed, and a small end-to-end test with a stand-in model passed. Nothing has been verified on the GPU.

**Pending.** Server run, collection, ChatGPT's choice of weight (D8), and three small choices D10-D12 listed in `code/darcy_pe/STEP4B_design.md`.

**Results will be in** `runs_new/pe_plan/step_4B1/calibration/` and `runs_new/pe_plan/_collected/pe_plan_step_4B1_*.tar.gz`.

## 2026-12-22 - Step 4B-1 first server run stopped before calibrating
A safety check failed: the starting predictions were not bit-for-bit those of the Step 2/3 runs, although weights, data and sensors matched. My launcher had picked a different Python (PyTorch 2.14.1 instead of the 2.6.0 used for training). I fixed the launcher; the rerun is pending.

## 2026-12-22 - Step 4B-1 calibration finished on the GPU
The rerun with the training environment passed every check (0 failures) and changed no weight. I checked the returned files on the laptop. The raw numbers are in `runs_new/pe_plan/step_4B1/calibration/raw_results_table.md`; the archive is `runs_new/pe_plan/_collected/pe_plan_step_4B1_cs-227162_20261223T002425Z.tar.gz`. No weight has been chosen and nothing was trained. Next: send the archive to ChatGPT for D8 (and D10-D12).

## 2026-12-22 - Step 4B-2 built: the 12 training runs are ready to launch
**What it does.** Trains six methods (PET or R-PET, with strong, projected or weak physics), each from two starting values of f, with your approved fixed weights. Everything else matches Steps 2 and 3.

**D10.** In the weak version of R-PET the correction is now also computed on the boundary, then its weighted average is removed.

**Safety.** The launcher first repeats the mathematical checks and the calibration on the GPU and refuses to train if they fail. An interrupted run continues from its last finished epoch.

**Status.** Tested on the laptop with a tiny stand-in model (14 checks passed). Nothing verified or trained on the GPU. Commands and file list: `code/darcy_pe/STEP4B2_implementation.md`; results will be in `runs_new/pe_plan/step_4B2/`.

## 2026-12-23 - Step 4B-2: all 12 training runs finished
The GPU checks passed, all 12 runs completed 60 epochs, and the validation had 0 failures. I checked the files on the laptop. Raw numbers are in `runs_new/pe_plan/step_4B2/summary/raw_results_table.md`; the archive for ChatGPT is `runs_new/pe_plan/_collected/pe_plan_step_4B2_cs-227162_20261223T174007Z.tar.gz`. Nothing has been interpreted or ranked, and Step 5 has not been started.

## 2026-12-23 - Step 4C built (not yet run on the GPU)

**Why.** Before Navier-Stokes we want three more Darcy tests.
- A: do the results stay the same with other random seeds? (This is "fine-tuning seed robustness with a fixed pretrained model", not independent pretraining.)
- B: can the method find other true sources (0.25, 0.5, 1, 1.5, 2, 3), not only 1?
- C: if the equation we give the model is missing a term, can constrained R-PET learn that term and still find f?

**Maths.** Residual per test function k: R_k = A_k - f B_k (+ C_k for R-PET). A_k is the weighted operator L_h(u), B_k the weight integral, C_k the weighted correction. The constrained correction is centred so that sum_k B_k C_k = 0. In C the truth is -div(a grad u) = 1 + eps*q, the model only knows -div(a grad u) = f, and the correct correction is -eps*q.

**Runs.** A: 40 (32 new, 8 reused from Step 4B-2 if they pass the check). B: 24. C: 24. About 40 minutes each, so roughly 21 h (A), 16 h (B), 16-17 h (C) on one GPU; about half with two.

**State.** Implemented and tested on the laptop with a tiny stand-in model. Not yet verified on the GPU. Production runs pending.

**Server commands** (run one experiment at a time, inside tmux):
    cd ~/PE-RPET && git pull --ff-only && cd code/darcy_pe
    bash run_step4c_a.sh list
    bash run_step4c_a.sh verify
    bash run_step4c_a.sh all
    bash run_step4c_a.sh collect
    (same for b; for c first: bash run_step4c_c.sh data-test, then bash run_step4c_c.sh data)

**If a run is interrupted:** start the same `all` command again. Finished runs are skipped; an unfinished run continues from its last epoch. `RESTART=1` moves a broken run folder aside (nothing is deleted). Use `GPU=1` to pick the second GPU, and `PART=1/2` / `PART=2/2` to split one experiment over two GPUs (run `verify` once first).

**Returning results** (example for A):
    cd ~/PE-RPET
    git add -f runs_new/pe_plan/step_4C_A/summary runs_new/pe_plan/step_4C_A/verify/*.csv runs_new/pe_plan/step_4C_A/verify/status.json runs_new/pe_plan/_collected/pe_plan_step_4C_A_*.tar.gz
    git commit -m "PE plan Step 4C-A results"
    git pull --rebase && git push
Then tell me "pull the results". No interpretation, ranking or Step 5 has been done.

## 2026-12-27 - Step 4C-A results pulled
Experiment A is complete (32 new runs and 8 reused); its checks passed and the files are fine on the laptop. Tables are in `runs_new/pe_plan/step_4C_A/summary/`. Experiment C finished on the server but is not pushed yet. I have not seen the state of experiment B. Nothing has been interpreted.

## 2026-12-27 - Step 4C complete (A, B, C)
All three experiments are finished, checked and on the laptop. B and C each have 24 runs and 0 validation failures. Tables and plots are in `runs_new/pe_plan/step_4C_B/summary/` and `step_4C_C/summary/`; the three archives for ChatGPT are in `runs_new/pe_plan/_collected/` (names contain `4C_A`, `4C_B`, `4C_C`). Nothing has been interpreted. Extra seeds, the optional experiments and Step 5 have not been run.

## 2026-12-27 - Step 4D built (not yet run on the server)
Goal: find out why R-PET gets the source right but not the missing spatial term. Six separate stages:
1. **4D-1** (no training): can the 46 averages the physics loss uses even see the missing term?
2. **4D-2**: freeze the pressure and the source, train only the correction. Tests whether pressure errors or joint training are the problem. One extra run teaches the correction the true answer directly, to test whether the network can draw it at all.
3. **4D-3**: replace the free correction with a small set of fixed shapes (Fourier, Legendre, B-spline) and learn their weights.
4. **4D-4**: try other physics weights or correction penalties. You and ChatGPT choose the basis first.
5. **4D-5**: repeat with 500, 250, 100 and 50 sensors.
6. **4D-6**: other kinds of missing physics (more frequencies, local source, wrong permeability, reaction terms). Needs your approval.

Tested on the laptop with a tiny stand-in model only; nothing is verified on the GPU and no production run has started.

Please check before running (details in `code/darcy_pe/STEP4D_design.md`):
- The new shape weights use learning rate 5e-3 (the source's rate), because the network rate is too small to move them far enough.
- The Fourier set contains the missing term exactly (as two of its waves), which favours it.
- The 4D-6 strengths are only proposals.

Early 4D-1 numbers from the laptop (saved maps only): the 46 averages keep 99.5% of the missing term, and a plain least-squares reconstruction from them has correlation 0.998, while the trained correction reached about 0.30. I have not interpreted this; please look at it before spending GPU time.

The laptop test now passes all 52 checks. The commands are in `code/darcy_pe/STEP4D_run_guide.md`. The code is now on GitHub (commit d711816); the server still needs `git pull --rebase`. One caution about the 0.998 above: it is the best case, computed from the true missing term's own averages, without the pressure errors that real training has.

## 2026-12-27 - Step 4D-1 finished on the server
It passed all checks and the files are on the laptop, in `runs_new/pe_plan/step_4D_1/`. Main numbers at strength 0.5 (test fields): the 46 averages keep 99.5% of the missing term; a least-squares rebuild from them is off by 4.7 (correlation 0.998, best case with no pressure error); the trained constrained correction is off by 84.6; answering "zero everywhere" would be off by 69.5. I have not interpreted this. 4D-2 has not been started.

## 2026-12-27 - Step 4D-2 finished
All 17 runs passed the checks. Even when the correction network is shown the true answer (oracle run), it does not learn it (relative error 0.92; 1.0 means no better than zero). My guess, not yet tested: its learning rate is too small. This matters for 4D-3, where the new shape weights use a 100 times larger rate, so a win there could come from the rate and not from the shapes. I suggest testing this before 4D-3.

## 2026-12-27 - Step 4D-X built: cross-attention with physics (not yet run on the server)
**Why.** An earlier R-PET project got about 8.5% lower test error by adding a physics hint where a query point looks at the sensors (cross-attention). PE-RPET had the hint only where sensors talk to each other (self-attention). The cross hint was off in every run so far.

**What it does.** A small, coarse version of the Darcy equation says how strongly each sensor influences each point. That score is added before the network decides which sensors to listen to. It is the old code, unchanged, with the old settings. It adds no trainable weights. It is different from the equation correction, which adds a missing term to the equation itself.

**Six models.** Plain PET and constrained R-PET, each with no hint, a geometry-only hint (constant permeability) and a sensor-permeability hint.

**Three experiments.** X1 looks at the frozen checkpoint. X2 trains (pilot of 12 first, then 48 in total). X3 (optional) uses fewer sensors.

**Please keep in mind.**
- The old gain came mostly from geometry: geometry-only gave 8.05%, sensor permeability 8.53%.
- The old runs used a self-attention strength 4 times larger, no physics loss and 150 epochs. The gain may not repeat here.
- In X1 the hint will probably make the frozen model look worse. The old pilot showed that too, until training adapted.

**Checked.** 64 laptop checks pass with a tiny stand-in model. Nothing is verified on the GPU. Commands and time estimates: `code/darcy_pe/STEP4DX_run_guide.md`. Steps 4D-3 to 4D-6 and the learning-rate check are on hold, not dropped.

**Fix, same day.** The first server collection of Step 4D-X2 crashed on the reused XA/XD runs, which have no saved parameter count. The collector is fixed (65 laptop checks pass). No retraining is needed; only run `collect` again.

**Step 4D-X2 pilot results, same day.** All 12 runs passed the checks (results commit cccbb53). Error 0.5, seed 0 only. Test pressure error: no hint 0.01303 (PET) and 0.01304 (R-PET); geometry hint 0.01211 and 0.01212; sensor hint 0.01188 and 0.01189. Learned f is about 1.012 in all of them. The R-PET correction still does not resemble the true missing term (correlation about 0.30). These are raw numbers; no model was selected and the full X2 run has not been started.
