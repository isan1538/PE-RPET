# Step 4D-X run guide

Math and design: `STEP4DX_design.md`. Server: `cs-227162`, clone `~/PE-RPET`, environment `~/RPET/RPET/.venv-gpu`
(the launchers activate it and stop if it is missing).

## 1. On the laptop: commit and push (PowerShell)

```powershell
git -C "D:\TXU\2027 Spring\PE-RPET" add code/darcy_pe MEMORY.md "To Ehsan.md"
```

```powershell
git -C "D:\TXU\2027 Spring\PE-RPET" commit -m "PE plan Step 4D-X: physics-guided cross-attention pipelines"
```

```powershell
git -C "D:\TXU\2027 Spring\PE-RPET" push origin main
```

## 2. On the server: pull and start a tmux session

```bash
cd ~/PE-RPET
git pull --rebase
git log --oneline -1
tmux new -s x4d          # later: tmux attach -t x4d ; leave with Ctrl-b then d
source ~/RPET/RPET/.venv-gpu/bin/activate
cd ~/PE-RPET/code/darcy_pe
```

Check the GPUs before starting: `nvidia-smi`. Use `GPU=0` or `GPU=1` for the free one.

## 3. X1 (no training)

```bash
bash run_step4dx_1.sh preflight
GPU=0 bash run_step4dx_1.sh all
bash run_step4dx_1.sh collect
```

## 4. X2 pilot (strength 0.5 only)

```bash
bash run_step4dx_2.sh preflight
bash run_step4dx_2.sh verify      # includes the epoch-1 replay of Step 4C-C
bash run_step4dx_2.sh list        # XA and XD should show "reusable"
GPU=0 bash run_step4dx_2.sh pilot
SUBSET=pilot bash run_step4dx_2.sh collect
```

Two GPUs: run `GPU=0 PART=0/2 bash run_step4dx_2.sh pilot` and `GPU=1 PART=1/2 bash run_step4dx_2.sh pilot` in two tmux windows
(run `verify` once first).

`pilot` never starts the other runs. **Stop here and look at the pilot before `all`.**

## 5. X2 full (only after you decide)

```bash
GPU=0 bash run_step4dx_2.sh all
bash run_step4dx_2.sh collect
```

## 6. X3 sparse sensors (optional, only when authorised)

```bash
bash run_step4dx_3.sh preflight
GPU=0 bash run_step4dx_3.sh all
bash run_step4dx_3.sh collect
```

Run X3 after the X2 pilot so that its 1000-sensor XC/XF runs are reused.

## 7. Watch, resume

```bash
bash run_step4dx_2.sh status
watch -n 30 nvidia-smi
tail -f ~/PE-RPET/runs_new/pe_plan/step_4D_X2/_launch/*.log
```

If a run stops (crash, reboot, Ctrl-c), run **the same command again**. Finished runs are skipped and a half-finished run
continues from its last complete epoch. If a folder is incomplete with no saved state, the launcher stops and tells you; use
`RESTART=1` (the old folder is kept, renamed). If the code changes, verification is repeated and old half-finished runs are not
continued.

## 8. Send the results back

Collection writes `runs_new/pe_plan/_collected/pe_plan_step_4D_X<k>_<host>_<time>.tar.gz` (no checkpoints, no datasets). On
the server:

```bash
cd ~/PE-RPET
git add -f runs_new/pe_plan/_collected/pe_plan_step_4D_X*.tar.gz
git add -f runs_new/pe_plan/step_4D_X*/summary* runs_new/pe_plan/step_4D_X*/verify/*.csv runs_new/pe_plan/step_4D_X*/verify/status.json
git commit -m "PE plan Step 4D-X results"
git pull --rebase
git push origin main
```

Then tell Claude "pushed, pull it". If an archive is over 100 MB, GitHub refuses it: say so and copy it another way.

## 9. Time estimates

**Estimates, not measurements for this code.** Measured base: Step 4C-C runs took 40-95 minutes each on the A6000 (37-78 s per
epoch, depending on how busy the GPU was; peak 12.3 GB). Cross-attention overhead is **estimated** from the old R-PET runs,
where an epoch went from 68 s to 125 s (x 1.8) with the bias on. Here the physics pass adds other work, so assume x 1.3-1.8.

| Job | New runs | One GPU (estimated) | Two GPUs (estimated) |
|---|---|---|---|
| X1 | 24 evaluations | 0.5-1.5 h | - |
| X2 pilot | 8 (+ 4 reused) | 7-23 h | 4-12 h |
| X2 rest of `all` | 24 (+ 12 reused) | 21-68 h | 11-34 h |
| X3 | 32 (+ 8 reused) | 25-80 h | 13-40 h |

The first finished epoch of the first cross run prints its time; use that for a better estimate. Memory: the coarse solve adds a
576 x 576 system per field, small next to the 12 GB already used (estimated).
