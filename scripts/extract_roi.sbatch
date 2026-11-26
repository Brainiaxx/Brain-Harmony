#!/bin/bash

#SBATCH --job-name=extract-abide-roi    # Job name
#SBATCH --output=logs/extract.%j.out      # Name of output file (%j expands to jobId)
#SBATCH --cpus-per-task=4        # Schedule 8 cores (includes hyperthreading)
#SBATCH --time=02:00:00          # Run time (hh:mm:ss) - run for one hour max
#SBATCH --gres=gpu
#SBATCH --partition=scavenge    # Run on either the Red or Brown queue
#SBATCH --mail-type=BEGIN,FAIL,END

echo "Running on $(hostname):"

module load Anaconda3
source activate brainharmonix

# pip install SimpleITK==2.5.8 nilearn==0.11.1 requests==2.32.3 lxml==5.4.0

python scripts/02_extract_preproc_abide_roi.py
