# Person 3 runbook: re-run everything and make the final tables

Goal: one clean, repeated run of every policy on the same GPU, with timing (p95/p99/max), peak GPU memory, run records, mask error and FLIP, then the final tables and figures and the predicted-vs-measured check.

Total time: about 2.5 h if the setup already exists in the account you use, about 3.5 h if you set it up from scratch.

## Quick morning run (Annika, Cannon, about 40 min)

This runs G = 4 and computes FLIP for every method by reusing the Nov 22 runs, then pushes the results. Only about 3 minutes need the GPU.

```bash
salloc -p gpu_test --gres=gpu:1 -t 0-01:30 --mem=32G -c 4
module load Mambaforge/23.11.0-fasrc01 && mamba activate binarydepth
cd ~/reframe-layer-caching && git pull && cd ~/implicit-depth
cp ~/reframe-layer-caching/experiments/person3/*.sh ~/reframe-layer-caching/experiments/person3/*.py .
bash morning.sh
```

It warns if the GPU isn't the same MIG 3g.20gb slice as Nov 22. The results land in the repo at `results/person3/<date>/`. The full re-run with 3 repeats of everything (below) is for the report.

## Files

From this kit (copy into `~/implicit-depth` on Cannon):

| File | What it does |
|---|---|
| `record_final.sh` | The whole experiment set: 11 policies x 3 repeats, correctness checks, mask error, composites for FLIP. Resumable. |
| `time_parts_mem.py` | Runs `time_parts.py` unchanged and saves peak GPU memory to `mem.json`. |
| `evaluate.py` | Final tables, prediction check, FLIP, memory, figures. |
| `seed_from_p2.sh` | Reuses Person 2's Nov 22 runs so only missing runs execute. |
| `morning.sh` | The quick run above: seed, pipe3d-4, FLIP for all, tables, push. |
| `RUNBOOK.md` | This file. |

From the team repo (copy into `~/implicit-depth`): `experiments/time_parts.py`, `experiments/age_error.py`, `experiments/patch_pipeline.py`, `experiments/patch_skipunused.py`, `experiments/patch_pipe3d.py`. The script also uses `results/baseline/compare_runs.py` in place.

## Step 0. Pick the account (decide first)

Cannon home folders are per user. Annika's account already has the environment, data and every patch applied.

- **Easiest:** run in the account where it's already set up (ask Annika or Ziqi), or ask them for their patched `~/implicit-depth` code. Skip to Step 2.
- **Your own account:** do Step 1 first (about 1 hour).

## Step 1. Setup in your own account (skip if already set up)

Follow `results/baseline/SETUP.md` sections 0 to 5 exactly. The short version:

```bash
salloc -p gpu_test --gres=gpu:1 -t 0-03:00 --mem=32G -c 4
module load Mambaforge/23.11.0-fasrc01
cd ~ && git clone https://github.com/khadijairfan2345/reframe-layer-caching
git clone https://github.com/nianticlabs/implicit-depth.git && cd implicit-depth
wget -P weights https://storage.googleapis.com/niantic-lon-static/research/implicit-depth/models/implicit_depth_temporal_hypersim.ckpt
wget https://storage.googleapis.com/niantic-lon-static/research/implicit-depth/example_data.zip && unzip -q example_data.zip
grep -v "^  - default" binarydepth_env.yml > binarydepth_env_fixed.yml
mamba env create -f binarydepth_env_fixed.yml
mamba activate binarydepth
mamba install -n binarydepth "mkl=2024.0" -c conda-forge -y
pip install flip_evaluator
python -m inference.make_config_and_txt_file --input-sequence-dir example_data/scans/garden_chair --save-dir example_data/scans/config
python ./data_scripts/generate_test_tuples.py --data_config example_data/scans/config/config.yaml --num_workers 4
```

Then copy ReFrame's 4 files and apply the base fixes, in this order (SETUP.md section 5):

```bash
R=~/reframe-layer-caching/samples/IC
cp $R/options.py options.py; cp $R/bd_model.py experiment_modules/bd_model.py
cp $R/networks.py modules/networks.py; cp $R/inference.py inference/inference.py
B=~/reframe-layer-caching/results/baseline
python $B/patch_timing.py; python $B/patch_fix0.py
python $B/patch_fixes.py     # may stop with a count error after Bug 1: expected, see SETUP.md section 5
python $B/patch_fixes2.py
```

## Step 2. Copy files and apply the policy patches

```bash
cd ~/reframe-layer-caching && git pull && cd ~/implicit-depth
cp ~/reframe-layer-caching/experiments/{time_parts.py,age_error.py,patch_pipeline.py,patch_skipunused.py,patch_pipe3d.py} .
cp ~/reframe-layer-caching/experiments/person3/{record_final.sh,time_parts_mem.py,evaluate.py,seed_from_p2.sh} .
python patch_pipeline.py      # each patch prints "already patched" if it was applied before: fine
python patch_skipunused.py
python patch_pipe3d.py
```

## Step 3. Run the experiment set (about 1.5 h of GPU time)

```bash
salloc -p gpu_test --gres=gpu:1 -t 0-03:00 --mem=32G -c 4      # if you don't already have a session
module load Mambaforge/23.11.0-fasrc01 && mamba activate binarydepth && cd ~/implicit-depth
bash record_final.sh
```

- Everything lands in `~/p3_results/final/`. Watch progress with `tail -f ~/p3_results/final/progress.log`.
- **If the session expires:** start a new session and run `bash record_final.sh` again. Finished runs are skipped.
- **Try it small first:** `REPS=1 bash record_final.sh` does one repeat of everything (about 25 min); running it again without `REPS=1` adds repeats 2 and 3.
- Use the same MIG slice type for all runs. `run_records.csv` records the GPU of every run, so you can check.

What it runs: No Cache, Every-5/10/20, Delta-L, pipe-5, Every-5 + skip, pipe3d-3/4/5/10, each 3 times, interleaved (repeat 1 of everything, then repeat 2, then repeat 3). Then:
- `checks.txt`: No Cache r1 vs r2 should be 0.0 (deterministic), and Every-5 + skip vs Every-5 should be 0.0.
- `pipe3d_selftest.txt`: the pieces must equal a one-shot refresh (max abs diff 0 or about 1e-6).
- `<policy>_accuracy_per_frame.csv`: mask pixels changed vs No Cache.
- `example_data/composited/p3_<policy>/`: composite JPGs for FLIP.

**Check `checks.txt` and `pipe3d_selftest.txt` before using any numbers.** If either isn't 0, stop and tell the team.

## Step 4. Final tables and figures (FLIP takes 15 to 30 min on CPU)

```bash
python evaluate.py --runs ~/p3_results/final --flip-root example_data/composited --out ~/p3_results/final/final
```

Outputs in `~/p3_results/final/final/`:
- `final_table.md/.csv`: every policy, with mean/p50/p95/p99/max, jitter, % of frames over 33 ms, mask error, FLIP and peak GPU memory.
- `predicted_vs_measured.md/.csv`: the main Person 3 check. The worst-frame prediction is compared with p99, so a single noisy frame doesn't decide it; max is shown too.
- `repeat_spread.md/.csv`: how much the 3 repeats disagree.
- `constants.txt`: the three measured inputs of the runtime model.
- `fig_latency_trace.png`, `fig_tradeoff.png` (FLIP on the y-axis once every method has FLIP), `fig_predicted_vs_measured.png`, `flip_<policy>.csv`.

Without FLIP (for example on your laptop): drop `--flip-root`.

## Step 5. Bring the results home

From your laptop:

```bash
scp -r <you>@login.rc.fas.harvard.edu:~/p3_results/final ./p3_results_final
```

Send the `final/` folder to the team, or add it to the repo as `results/person3/` when you're ready.

## What goes in the report

- **Results table:** `final_table.md`, with pipe3d-5 vs Every-5 + skip as the headline row pair.
- **Prediction check:** `predicted_vs_measured.md` plus its figure. Say that averages are within X ms and p99 within Y ms, and explain any miss. pipe-5's uneven first piece is the known one.
- **Repeatability:** a sentence from `repeat_spread.md`.
- **Trade-off:** `fig_tradeoff.png` with FLIP. Note that FLIP is computed on JPEG composites, so all methods share a small noise floor.
- **Setup:** GPU slice, torch/CUDA version and commits from `machine.txt`.

## If something goes wrong

| Problem | Fix |
|---|---|
| `FAILED (see X.log)` | Read the end of `~/p3_results/final/X.log`. Then delete `X_part_times.csv` if it exists and rerun the script. |
| pipe3d or skip runs fail right away | A policy patch didn't apply. Rerun `patch_pipeline.py`, `patch_skipunused.py` and `patch_pipe3d.py` in that order and read their messages. |
| `No module named flip_evaluator` | `pip install flip_evaluator` inside `binarydepth`. |
| Times are much higher than the old ones | A different GPU slice. Compare ratios, and keep every policy from the same session set. |
| `import torch` fails with `iJIT_NotifyEvent` | Run the MKL fix in Step 1. |
