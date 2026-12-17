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
