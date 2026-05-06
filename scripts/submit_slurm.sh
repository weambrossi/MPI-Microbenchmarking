#!/bin/bash
# submit_slurm.sh - Run the experiment sweep across multiple compute nodes.
#
# Submit with:
#   sbatch scripts/submit_slurm.sh
#
# This requests 4 nodes / 16 total tasks from the defq partition for up to
# 30 minutes.  Running across multiple physical nodes is what makes the
# cross-node MPI numbers (interconnect latency, network bandwidth) real;
# running mpirun on the login node alone uses shared memory.

#SBATCH --job-name=mpi_bench
#SBATCH --partition=defq
#SBATCH --time=00:30:00
#SBATCH --nodes=4
#SBATCH --ntasks=16
#SBATCH --output=results/slurm-%j.out

cd "${SLURM_SUBMIT_DIR}"
./scripts/run_experiments.sh
