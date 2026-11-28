#!/bin/bash

#SBATCH --job-name=split-abide-and-tr    # Job name
#SBATCH --output=logs/split.%j.out      # Name of output file (%j expands to jobId)
#SBATCH --cpus-per-task=4        # Schedule 8 cores (includes hyperthreading)
#SBATCH --time=08:00:00          # Run time (hh:mm:ss) - run for one hour max
#SBATCH --gres=gpu
#SBATCH --partition=scavenge    # Run on either the Red or Brown queue
#SBATCH --mail-type=BEGIN,FAIL,END

echo "Running on $(hostname):"

module load Anaconda3
source activate brainharmonix

python scripts/03_prepare_preproc_abide_splits.py

python scripts/04_create_preproc_abide_tr_file.py
