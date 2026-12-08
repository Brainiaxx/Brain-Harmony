#!/bin/bash

#SBATCH --job-name=probe-abide
#SBATCH --output=logs/probe.%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --partition=acltr
#SBATCH --exclude=cn[3-6,8,12,14-17],desktop[1,3-9,12,15],asus1,asus2,dgx1
#SBATCH --mail-type=BEGIN,FAIL,END

# Linear probe for seeds 0, 42 and 173:
#   fmri        Schaefer-400 correlations from the preprocessed time series
#   t1          cropped T1, averaged in 8-voxel blocks
#   fmri_embed  mean of the fMRI encoder tokens
#   t1_embed    mean of the T1 encoder tokens
#   joint       those two means joined into one vector
#
#   sbatch scripts/probe_abide.sbatch

echo "Running on $(hostname):"

module load Anaconda3
source activate brainharmonix

export PYTHONPATH="$PWD"
mkdir -p logs experiments/probes

status=0
for seed in 0 42 173; do
    for stage in fmri t1 fmri_embed t1_embed joint; do
        echo "=== stage=${stage} seed=${seed} ==="
        python scripts/probe_abide_embeddings.py \
            --stage "${stage}" \
            --seed "${seed}" \
            --out "experiments/probes/${stage}_seed${seed}.json" \
            || status=1
        echo
    done
done

exit "${status}"
