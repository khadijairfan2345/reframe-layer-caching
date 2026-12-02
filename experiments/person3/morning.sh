#!/bin/bash
# morning.sh - the quick Person 3 run for Annika on Cannon: G = 4, mask error and FLIP for every method,
# final tables and figures, then push the results to the team repo. About 40 min; only ~3 min needs the GPU.
#
#   salloc -p gpu_test --gres=gpu:1 -t 0-01:30 --mem=32G -c 4
#   module load Mambaforge/23.11.0-fasrc01 && mamba activate binarydepth
#   cd ~/reframe-layer-caching && git pull && cd ~/implicit-depth
#   cp ~/reframe-layer-caching/experiments/person3/*.{sh,py} .
#   bash morning.sh
#
# Use the same MIG slice type as on Nov 22 (A100 MIG 3g.20gb), so the new G = 4 time is comparable.

set -u
cd ~/implicit-depth || exit 1
R=$HOME/p3_results/final
nvidia-smi -L | tee /dev/stderr | grep -q "3g.20gb" || echo "WARNING: not a 3g.20gb MIG slice; the G = 4 time won't match the other runs exactly"

# 0. the three policy patches (print "already patched" if done)
python patch_pipeline.py; python patch_skipunused.py; python patch_pipe3d.py

# 1. reuse the Nov 22 runs, then run only what is missing (pipe3d-4), plus accuracy and composites for all
bash seed_from_p2.sh
REPS=1 bash record_final.sh

# 2. tables, prediction check, FLIP for every method, figures
python evaluate.py --runs "$R" --flip-root example_data/composited --out "$R/final" | tee "$R/evaluate.log"

# 3. push the small result files (no masks, no images, no logs) to the team repo
D=~/reframe-layer-caching/results/person3/$(date +%Y%m%d)
mkdir -p "$D"
cp "$R"/*.csv "$R"/*.txt "$D"/ 2>/dev/null
cp "$R"/*_mem.json "$D"/ 2>/dev/null
cp -r "$R/final" "$D"/
cd ~/reframe-layer-caching
git add results/person3
git commit -m "Person 3 morning run: pipe3d-4, FLIP for every method, final tables and figures"
git pull --rebase && git push
echo "pushed -> results/person3/$(date +%Y%m%d)"
