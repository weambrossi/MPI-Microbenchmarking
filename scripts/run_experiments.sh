#!/bin/bash
# run_experiments.sh - Build mpi_bench and run the full experiment sweep.
#
# Usage:
#   chmod +x scripts/run_experiments.sh
#   ./scripts/run_experiments.sh
#
# Output:
#   results/<benchmark>_np<N>_run<K>.csv

set -euo pipefail

# ---------------------------------------------------------------- knobs
RUNS=3                          # how many trials per (benchmark, np)
PP_NP=2                         # latency / bandwidth use 2 processes
COLL_NPS=(2 4 8 16)             # bcast / allreduce sweep these process counts
# ----------------------------------------------------------------------

# Always run from the project root, even if invoked from elsewhere.
cd "$(dirname "$0")/.."

echo "==> building mpi_bench"
make

mkdir -p results

run_one() {
    local bench="$1" np="$2" run="$3"
    local out="results/${bench}_np${np}_run${run}.csv"
    echo "==> mpirun -np ${np} ./mpi_bench --benchmark ${bench} -> ${out}"
    mpirun -np "${np}" ./mpi_bench --benchmark "${bench}" --output "${out}"
}

for run in $(seq 1 "${RUNS}"); do
    echo "###### trial ${run} of ${RUNS} ######"

    # Point-to-point benchmarks: 2 processes only.
    run_one latency   "${PP_NP}" "${run}"
    run_one bandwidth "${PP_NP}" "${run}"

    # Collective benchmarks: sweep process counts.
    for np in "${COLL_NPS[@]}"; do
        run_one bcast     "${np}" "${run}"
        run_one allreduce "${np}" "${run}"
    done
done

echo "==> done.  results in results/"
