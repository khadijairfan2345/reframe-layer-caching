#!/bin/bash
# record_final.sh - Person 3: the full experiment set for the final report.
#
# Run on Cannon, inside a GPU session, from ~/implicit-depth, with binarydepth active:
#     bash record_final.sh
# Needs next to it: time_parts.py, time_parts_mem.py, age_error.py, and the policy patches already applied
# (patch_pipeline.py, patch_skipunused.py, patch_pipe3d.py). See RUNBOOK.md.
#
# RESUMABLE: results go to one fixed folder ($R). A run whose part_times.csv is already there is skipped,
# so if the session expires, start a new session and run the same command again.
#
# Order: repeat 1 of every policy, then repeat 2, then repeat 3, so slow drift on the GPU is spread
# over all policies instead of landing on one. Expect ~1.5 h for REPS=3 (about 2 min per run).

R=${R:-$HOME/p3_results/final}; mkdir -p "$R"
REPS=${REPS:-3}
ARGS="--config configs/models/implicit_depth.yaml --load_weights_from_checkpoint weights/implicit_depth_temporal_hypersim.ckpt --data_config example_data/scans/config/config.yaml --rendered_depth_map_load_dir example_data/renders --dataset_path example_data/scans"
export CUDA_VISIBLE_DEVICES=0
GPU=$(nvidia-smi -L | tail -1 | sed 's/.*UUID: //; s/)//')

# ---- 0. machine / software record (appended once per session) ----
{ echo "===== $(date)"; hostname; nvidia-smi -L; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
  echo "team repo: $(cd ~/reframe-layer-caching && git rev-parse HEAD)"
  echo "implicit-depth: $(git rev-parse HEAD 2>/dev/null)"; } >> "$R/machine.txt" 2>&1
[ -f "$R/run_records.csv" ] || echo "run,policy_args,env,start,seconds,status,gpu,host" > "$R/run_records.csv"

run () {   # run NAME [time_parts args...]   (env vars set by the caller are recorded)
  name=$1; shift; out=out_p3_$name
  if [ -s "$R/${name}_part_times.csv" ]; then echo "--- $name already done, skipping"; return; fi
  echo "=== $name  ($(date +%H:%M:%S))" | tee -a "$R/progress.log"
  start=$(date +%s); status=ok
  python time_parts_mem.py $ARGS --output_base_path $out "$@" > "$R/$name.log" 2>&1 || status=FAILED
  [ "$status" = FAILED ] && echo "    FAILED (see $name.log)" | tee -a "$R/progress.log"
  cp $out/part_times.csv "$R/${name}_part_times.csv" 2>/dev/null
  cp $out/mem.json "$R/${name}_mem.json" 2>/dev/null
  f=$(find $out -name frame_times.csv | head -1); [ -n "$f" ] && cp "$f" "$R/${name}_frame_times.csv"
  echo "$name,\"$*\",\"SKIP=${REFRAME_SKIP_UNUSED:-0}\",$(date -d @$start +%F_%T),$(( $(date +%s) - start )),$status,$GPU,$(hostname)" >> "$R/run_records.csv"
}

# ---- 1. timing: every policy, REPS repeats, interleaved ----
for k in $(seq 1 $REPS); do
  run nocache_r$k
  run every5_r$k       --use_reframe --reframe_cache_policy N-5
  run every10_r$k      --use_reframe --reframe_cache_policy N-10
  run every20_r$k      --use_reframe --reframe_cache_policy N-20
  run deltaL_r$k       --use_reframe --reframe_cache_policy delta-0.25
  run pipe5_r$k        --use_reframe --reframe_cache_policy pipe-5
  export REFRAME_SKIP_UNUSED=1; run every5_skip_r$k --use_reframe --reframe_cache_policy N-5; unset REFRAME_SKIP_UNUSED
  run pipe3d3_r$k      --use_reframe --reframe_cache_policy pipe3d-3
  run pipe3d4_r$k      --use_reframe --reframe_cache_policy pipe3d-4
  run pipe3d5_r$k      --use_reframe --reframe_cache_policy pipe3d-5
  run pipe3d10_r$k     --use_reframe --reframe_cache_policy pipe3d-10
done

# ---- 2. correctness checks (cheap) ----
C=~/reframe-layer-caching/results/baseline/compare_runs.py
M=render/garden_chair
{ echo "No Cache r1 vs r2 (determinism, expect 0.0):"; python $C out_p3_nocache_r1/$M out_p3_nocache_r2/$M
  echo "Every-5+skip vs Every-5 (skip changes nothing, expect 0.0):"; python $C out_p3_every5_r1/$M out_p3_every5_skip_r1/$M
} > "$R/checks.txt" 2>&1
if ! grep -q "pipe3d selftest" "$R/pipe3d_selftest.txt" 2>/dev/null; then
  P3_SELFTEST=1 python time_parts.py $ARGS --output_base_path out_p3_pipe3d5_selftest \
      --use_reframe --reframe_cache_policy pipe3d-5 > "$R/pipe3d5_selftest.log" 2>&1
  grep "pipe3d selftest" "$R/pipe3d5_selftest.log" | head -20 > "$R/pipe3d_selftest.txt"
fi
cat "$R/checks.txt" "$R/pipe3d_selftest.txt"

# ---- 3. accuracy vs No Cache (mask pixels changed), from repeat 1's masks ----
for spec in every5:5 every10:10 every20:20 deltaL:1 pipe5:5 every5_skip:5 pipe3d3:3 pipe3d4:4 pipe3d5:5 pipe3d10:10; do
  p=${spec%%:*}; n=${spec##*:}
  [ -s "$R/${p}_accuracy_per_frame.csv" ] && continue
  python age_error.py out_p3_nocache_r1 out_p3_${p}_r1:$n > "$R/${p}_accuracy.txt" 2>&1 \
    && mv age_error_per_frame.csv "$R/${p}_accuracy_per_frame.csv"
done

# ---- 4. composites for FLIP (one JPG per frame per policy) ----
for p in nocache every5 every10 every20 deltaL pipe5 every5_skip pipe3d3 pipe3d4 pipe3d5 pipe3d10; do
  d=example_data/composited/p3_$p
  [ -d "$d" ] && [ "$(ls $d | grep -c jpg)" -gt 100 ] && continue
  python -m inference.composite --predicted-masks-dir out_p3_${p}_r1/$M/ --renders-dir example_data/renders \
      --vdr-dir example_data/scans/garden_chair --out-dir $d > "$R/composite_$p.log" 2>&1 \
      || echo "    composite $p FAILED" | tee -a "$R/progress.log"
done

echo "=== done ($(date +%H:%M:%S)) -> $R" | tee -a "$R/progress.log"
echo "Next: python evaluate.py --runs $R --flip-root example_data/composited --out $R/final"
