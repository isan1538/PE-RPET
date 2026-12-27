# Step 4D run guide

Nothing here has run on the GPU yet. Run one stage at a time.

## A. Laptop (PowerShell): commit and push the code

```powershell
cd "D:\TXU\2027 Spring\PE-RPET"
```
```powershell
git add "code/darcy_pe/STEP4D_*.md" "code/darcy_pe/step4d_*.py" "code/darcy_pe/collect_step4d*.py" "code/darcy_pe/run_step4d_*.sh" code/darcy_pe/test_step4d.py MEMORY.md "To Ehsan.md"
```
```powershell
git commit -m "PE plan Step 4D: implementation (not yet run on GPU)"
```
```powershell
git push
```

## B. Server: get the code

```bash
cd ~/PE-RPET
git pull --rebase
git log --oneline -1        # must show the same commit as the laptop
source ~/RPET/RPET/.venv-gpu/bin/activate     # the launchers also do this themselves
mkdir -p runs_new/pe_plan
```
Do not pull new code in the middle of a stage: verification and results are tied to the code hashes.

## C. Stage commands (from ~/PE-RPET)

Every launcher takes `list | preflight | verify | one | all | status | collect`.

### 4D-1 (no training)
```bash
bash code/darcy_pe/run_step4d_1.sh preflight
GPU=0 bash code/darcy_pe/run_step4d_1.sh all
bash code/darcy_pe/run_step4d_1.sh collect
```

### 4D-2 (frozen pressure)
```bash
bash code/darcy_pe/run_step4d_2.sh list
GPU=0 bash code/darcy_pe/run_step4d_2.sh verify
GPU=0 bash code/darcy_pe/run_step4d_2.sh one        # first run only, to see how long it takes
GPU=0 bash code/darcy_pe/run_step4d_2.sh all
bash code/darcy_pe/run_step4d_2.sh collect
```

### 4D-3 (structured bases)
```bash
GPU=0 bash code/darcy_pe/run_step4d_3.sh verify
GPU=0 bash code/darcy_pe/run_step4d_3.sh analytical # no training; review before 'all'
GPU=0 bash code/darcy_pe/run_step4d_3.sh all
bash code/darcy_pe/run_step4d_3.sh collect
```

### 4D-4 (weights; BASIS chosen by you)
```bash
BASIS=fourier STUDY=pde bash code/darcy_pe/run_step4d_4.sh list
GPU=0 BASIS=fourier STUDY=pde bash code/darcy_pe/run_step4d_4.sh diagnostic   # gradient calibration, no training
GPU=0 BASIS=fourier STUDY=pde bash code/darcy_pe/run_step4d_4.sh all
BASIS=fourier STUDY=pde bash code/darcy_pe/run_step4d_4.sh collect
# regularisation study, at the physics weight you approve:
GPU=0 BASIS=fourier STUDY=reg W_PDE=3.5e-4 bash code/darcy_pe/run_step4d_4.sh all
BASIS=fourier STUDY=reg W_PDE=3.5e-4 bash code/darcy_pe/run_step4d_4.sh collect
```
`fourier` and `3.5e-4` are placeholders, not recommendations. BASIS is one of neural, unres, fourier, legendre, bspline.

### 4D-5 (sensor counts)
```bash
GPU=0 BASIS=fourier W_PDE=3.5e-4 W_REG=1e-4 bash code/darcy_pe/run_step4d_5.sh diagnostic  # frozen PET, no training
GPU=0 BASIS=fourier W_PDE=3.5e-4 W_REG=1e-4 bash code/darcy_pe/run_step4d_5.sh all
BASIS=fourier W_PDE=3.5e-4 W_REG=1e-4 bash code/darcy_pe/run_step4d_5.sh collect
```

### 4D-6 (other mechanisms; needs approval)
```bash
bash code/darcy_pe/run_step4d_6.sh analytical      # solver tests
bash code/darcy_pe/run_step4d_6.sh data-test       # amplitude table + 4 fields per split; review it
APPROVE_AMPLITUDES=1 bash code/darcy_pe/run_step4d_6.sh data
GPU=0 APPROVE_6=1 BASIS=fourier W_PDE=3.5e-4 W_REG=1e-4 MECH=C2 bash code/darcy_pe/run_step4d_6.sh all
BASIS=fourier W_PDE=3.5e-4 W_REG=1e-4 MECH=C2 bash code/darcy_pe/run_step4d_6.sh collect
```

## D. Background, two GPUs, progress, stop, resume

Background, one GPU:
```bash
GPU=0 nohup bash code/darcy_pe/run_step4d_3.sh all > runs_new/pe_plan/nohup_4D3.log 2>&1 &
tail -f runs_new/pe_plan/nohup_4D3.log
```
Two GPUs: run `verify` once first (and `analytical` for 4D-3, `diagnostic` for 4D-5), then:
```bash
GPU=0 PART=0/2 nohup bash code/darcy_pe/run_step4d_3.sh all > runs_new/pe_plan/nohup_4D3_gpu0.log 2>&1 &
GPU=1 PART=1/2 nohup bash code/darcy_pe/run_step4d_3.sh all > runs_new/pe_plan/nohup_4D3_gpu1.log 2>&1 &
```
`PART=i/n` counts from 0 (Step 4C counted from 1): 0/2 takes runs 1,3,5..., 1/2 takes 2,4,6...

Progress:
```bash
bash code/darcy_pe/run_step4d_3.sh status
watch -n 30 nvidia-smi
```
Stop (all your Step 4D processes):
```bash
pkill -f 'step4d_(drive|train|oracle)'
```
Resume: run the same command again. Finished runs are skipped; a half-done run continues from its last full epoch.
`RESTART=1` moves a broken run folder aside (kept) and starts it again.

## E. Return results

Server (example for stage 1; change the number; 4D-4 uses `summary_pde` / `summary_reg`):
```bash
cd ~/PE-RPET
git add -f runs_new/pe_plan/step_4D_1/summary runs_new/pe_plan/_collected/pe_plan_step_4D_1_*.tar.gz
git commit -m "PE plan Step 4D-1 results"
git pull --rebase && git push
```
Laptop:
```powershell
git -C "D:\TXU\2027 Spring\PE-RPET" pull --rebase
```

## F. Time and storage (estimates)

Based on Step 4C-C on one A6000: about 80 minutes per joint run (observed range 40-94). Model checkpoint about 5.5 MB.

| Stage | Runs in matrix | One GPU | Two GPUs | Server disk | Archive |
|---|---|---|---|---|---|
| 4D-1 | 0 | not measured (23 s on laptop without inference) | - | small | small |
| 4D-2 | 17 | not measured; time the first run | - | under 0.1 GB | tens of MB at most |
| 4D-3 | 12 | about 16 h | 8 h | 0.15 GB | about 30 MB |
| 4D-4 pde | 24 (up to 4 reused) | up to 32 h | 16 h | 0.3 GB | about 60 MB |
| 4D-4 reg | 12 (up to 2 reused) | up to 16 h | 8 h | 0.15 GB | about 30 MB |
| 4D-5 | 30 (up to 6 reused) | 32-40 h | 16-20 h | 0.4 GB | about 75 MB |
| 4D-6 | 12 per mechanism | about 16 h each | 8 h each | 0.15 GB each + 2.4 GB data | about 30 MB each |

4D-6 data generation: about 30 minutes of CPU for all ten cases (scaled from the laptop test).
GitHub refuses files over 100 MB.
