#!/bin/bash
#SBATCH --job-name=localadapt
#SBATCH --output=misc/localadapt_output_%A_%a.out
#SBATCH --error=misc/localadapt_error_%A_%a.err
#SBATCH --time=35:00:00  # 60 mins
#SBATCH --account=pi-jnovembre
#SBATCH --partition=jnovembre
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

module load gcc

g++ -O3 ../../src/clinesim_v7.cpp -I ../../src/Eigen/ -o clinesim_v7






bash run_sim_grid_stretched_exp.sh



bash run_sim_grid_weibull.sh


