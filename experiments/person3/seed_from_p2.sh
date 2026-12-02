#!/bin/bash
# seed_from_p2.sh - reuse Person 2's Nov 22 runs, so record_final.sh only runs what is still missing.
#
# Run on Cannon from ~/implicit-depth (where the out_p2_* folders are), after `git pull` in the team repo:
#     bash seed_from_p2.sh
# It does three things, and never overwrites anything already in ~/p3_results/final:
#   1. copies Person 2's timing CSVs from the team repo into ~/p3_results/final under record_final.sh's names
#   2. links each out_p3_<run> folder to the matching out_p2_<run> folder (masks), so accuracy and
#      composites can be made from the existing outputs without re-running them
#   3. copies the pipe3d self-test result, so it isn't re-run
# After this, `REPS=1 bash record_final.sh` runs only pipe3d-4 on the GPU (about 3 minutes).

R=${R:-$HOME/p3_results/final}; mkdir -p "$R"
P2=~/reframe-layer-caching/results/person2
A=$P2/20261122_1716; B=$P2/20261122_1814_3d

seed () {   # seed NEW_RUN_NAME SOURCE_CSV OLD_OUT_DIR
  new=$1; src=$2; old=$3
  if [ ! -s "$R/${new}_part_times.csv" ] && [ -s "$src" ]; then cp "$src" "$R/${new}_part_times.csv"; echo "timing  $new  <- $(basename $src)"; fi
  if [ ! -e "out_p3_$new" ] && [ -d "$old" ]; then ln -s "$old" "out_p3_$new"; echo "masks   out_p3_$new -> $old"; fi
  if [ ! -d "$old" ]; then echo "  (no $old here: accuracy/FLIP for $new will be skipped)"; fi
}

seed nocache_r1      $A/nocache_part_times.csv      out_p2_nocache
seed every5_r1       $A/every5_r1_part_times.csv    out_p2_every5_r1
seed every5_r2       $A/every5_r2_part_times.csv    out_p2_every5_r2
seed every5_r3       $A/every5_r3_part_times.csv    out_p2_every5_r3
seed every10_r1      $A/every10_part_times.csv      out_p2_every10
seed every20_r1      $A/every20_part_times.csv      out_p2_every20
seed deltaL_r1       $A/deltaL_part_times.csv       out_p2_deltaL
seed pipe5_r1        $A/pipe5_r1_part_times.csv     out_p2_pipe5_r1
seed pipe5_r2        $A/pipe5_r2_part_times.csv     out_p2_pipe5_r2
seed every5_skip_r1  $B/every5_skip_part_times.csv  out_p2_every5_skip
seed pipe3d3_r1      $B/pipe3d3_r1_part_times.csv   out_p2_pipe3d3_r1
seed pipe3d5_r1      $B/pipe3d5_r1_part_times.csv   out_p2_pipe3d5_r1
seed pipe3d5_r2      $B/pipe3d5_r2_part_times.csv   out_p2_pipe3d5_r2
seed pipe3d10_r1     $B/pipe3d10_r1_part_times.csv  out_p2_pipe3d10_r1

[ -s "$R/pipe3d_selftest.txt" ] || cp $B/pipe3d_selftest.txt "$R/pipe3d_selftest.txt" 2>/dev/null
[ -f "$R/run_records.csv" ] || echo "run,policy_args,env,start,seconds,status,gpu,host" > "$R/run_records.csv"
echo "seeded from Person 2 runs of 2026-11-22 (A100 MIG 3g.20gb), $(date)" >> "$R/machine.txt"
echo "done -> $R"
