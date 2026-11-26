#!/bin/bash

#SBATCH --job-name=download-and-preprocess-abide    # Job name
#SBATCH --output=logs/download.%j.out      # Name of output file (%j expands to jobId)
#SBATCH --cpus-per-task=4        # Schedule 8 cores (includes hyperthreading)
#SBATCH --time=02:00:00          # Run time (hh:mm:ss) - run for one hour max
#SBATCH --gres=gpu
#SBATCH --partition=scavenge    # Run on either the Red or Brown queue
#SBATCH --mail-type=BEGIN,FAIL,END

echo "Running on $(hostname):"

module load Anaconda3
source activate brainharmonix

python scripts/01_download_preproc_abide.py
