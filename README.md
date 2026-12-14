# MPI Microbenchmarks

By Ethan Ambrossi and Joud Bitar. CPSC 375: High-Performance Computing, Trinity College, 2026.

A small, self-contained benchmark suite for measuring how an MPI installation
performs on the four communication primitives that almost every distributed
program depends on:

- point-to-point latency
- point-to-point bandwidth
- broadcast (`MPI_Bcast`)
- all-reduce (`MPI_Allreduce`)

This is an HPC term project. It is inspired by the OSU Micro-Benchmarks and
the Intel MPI Benchmarks, but everything is intentionally compressed into a
single C file so that a student can read it, run it, and explain every line
in a 10-minute oral presentation.

---

## 1. What this project measures

`mpi_bench` measures the **cost of MPI communication** under varying message
sizes and process counts. It does not try to speed up a particular
application. Instead, it characterises the building blocks that distributed
applications use, so you can reason about whether your real program is
likely to scale on this cluster.

For every benchmark we sweep message size from 0 bytes up to 4 MiB in
powers of two, repeat each measurement many times, and record:

```
benchmark, processes, message_size_bytes, iterations,
time_seconds, latency_us, bandwidth_MBps
```

A separate plotting script summarises the CSVs as line plots.

## 2. Why MPI communication matters in HPC

In an HPC program you often have lots of CPUs but they are spread across
many physical machines. They can only cooperate by exchanging messages over
a network. Even when computation is parallelised perfectly, the program is
only as fast as those exchanges allow:

- launching a message has a fixed startup cost (latency)
- moving large messages takes time proportional to size (bandwidth)
- collective operations require *every* rank to participate, so a slow
  rank holds everyone else up

If you don't measure these costs, you can't tell whether your code is
"slow because of computation" or "slow because of the network."

## 3. What latency means

**Latency** is the startup cost of sending one message between two
processes. It dominates when messages are tiny: even a 1-byte message has
to traverse the MPI library, the OS kernel, the network interface, the
wire, and back up again on the other side.

We measure latency with a **ping-pong** loop. Rank 0 sends a message to
rank 1, then waits for rank 1 to send the same-size message back. The
total elapsed time over many iterations is the *round-trip* time, so:

```
one_way_latency = elapsed_time / (2 * iterations)
```

We report it in microseconds.

## 4. What bandwidth means

**Bandwidth** is the sustained data transfer rate that MPI can achieve
between two processes once messages are large enough that startup cost
no longer dominates. We measure it by streaming many messages from rank 0
to rank 1, then dividing total bytes sent by elapsed time:

```
bandwidth_MBps = (message_size * iterations) / elapsed / (1024 * 1024)
```

For tiny messages, bandwidth looks low because per-message overhead
dominates. For large messages, bandwidth approaches the network or memory
limit.

## 5. What broadcast means

A **broadcast** is a one-to-many operation: one *root* process sends the
same buffer to every other process in the communicator. Many programs
need this — sending input data, configuration, or boundary conditions to
every worker.

`MPI_Bcast` lets the implementation choose an efficient algorithm
(linear, binomial tree, scatter-allgather, ...) depending on message size
and process count. We just call it many times and record the average
operation time.

## 6. What all-reduce means

An **all-reduce** combines a value from every process and gives the
combined result back to every process. With `MPI_SUM`, every rank
contributes a vector and every rank receives the global sum.

This pattern shows up everywhere: summing local energies in a simulation,
averaging gradients in distributed deep learning, accumulating dot
products in a linear solver. All-reduce is usually more expensive than
broadcast because data flows in both directions and the operation
cannot finish until every rank has both contributed and received.

## 7. Why message size matters

Small messages are dominated by **latency** — the time per message is
roughly constant regardless of size. Large messages are dominated by
**bandwidth** — the time per message grows linearly with size. Somewhere
in between, the curve transitions, and MPI implementations often switch
internal algorithms (eager vs rendezvous protocol, different collective
algorithms) at specific size thresholds. That's why the resulting plots
sometimes have visible kinks rather than a smooth curve.

## 8. Why process count matters

Point-to-point benchmarks (latency, bandwidth) only ever involve two
ranks. Their numbers don't depend on how many other processes were
launched. Collectives (`MPI_Bcast`, `MPI_Allreduce`) involve **all** of
them, so cost generally grows with process count. A good MPI
implementation uses tree-based algorithms so the growth is closer to
`O(log P)` than `O(P)`, but synchronisation still costs something.

## 9. How warm-up iterations work

The very first call to an MPI primitive is often slower than the rest:
buffers get allocated lazily, network connections get established,
cache lines get pulled in. If we included those calls in our timing the
result would be dominated by one-time setup costs.

Before timing any benchmark we run several **warm-up** iterations whose
results are thrown away:

```
warmup = max(10, iterations / 10)
```

The same loop body is executed during warm-up, so caches and buffers
end up in the steady-state condition we actually want to measure.

## 10. Why timing excludes allocation and printing

`MPI_Wtime()` records wall-clock time. Anything we put inside the timed
loop ends up in the result. Allocating buffers, printing to the screen,
writing to disk — those activities can take milliseconds, which would
swamp the microsecond cost we're trying to observe.

Therefore in `mpi_bench.c`:

- buffers are allocated once *before* the timed loop and freed *after*
- only the MPI primitive is inside the timed loop
- CSV writing happens after the loop, on rank 0 only

## 11. Why collectives report the maximum elapsed time across ranks

A point-to-point operation has only two participants, so it is fair to
report rank 0's elapsed time. A collective is different: every rank
participates, and the operation is **only complete when the slowest rank
finishes**. If one rank is held up by OS noise or load imbalance, that
rank's time is what the rest of the program waits on.

So for `MPI_Bcast` and `MPI_Allreduce` we time on every rank, then call
`MPI_Reduce` with `MPI_MAX` to send the worst time to rank 0. Rank 0
divides by the iteration count and reports that as the average operation
time.

## 12. How to compile

```
make
```

This invokes `mpicc -Wall -Wextra -O2 -std=c11 -o mpi_bench mpi_bench.c -lm`.
To remove the binary:

```
make clean
```

## 13. How to run each benchmark manually

Latency uses ranks 0 and 1 only. Launching it with more processes is
allowed; the extra ranks idle and rank 0 prints a stderr note. Bandwidth
behaves the same way. Broadcast and all-reduce use every rank.

```
mpirun -np 2 ./mpi_bench --benchmark latency
mpirun -np 2 ./mpi_bench --benchmark bandwidth --output results/bandwidth.csv
mpirun -np 4 ./mpi_bench --benchmark bcast     --output results/bcast.csv
mpirun -np 4 ./mpi_bench --benchmark allreduce --output results/allreduce.csv
mpirun -np 4 ./mpi_bench --benchmark all       --output results/all.csv
```

Optional flags:

```
--min-size    smallest message size in bytes (default 0)
--max-size    largest  message size in bytes (default 4194304)
--iterations  fixed iteration count for every size (default: adaptive)
```

If `--output` is omitted, the CSV is written to stdout.

## 14. How to run the full experiment script

```
chmod +x scripts/run_experiments.sh
./scripts/run_experiments.sh
```

The script builds `mpi_bench` first, then runs each benchmark three times
per process count and saves files like `results/bcast_np8_run2.csv`. The
top of the script has knobs (`RUNS`, `PP_NP`, `COLL_NPS`) you can edit.

## 15. How to submit the SLURM script

This project lives on a Bright Cluster. The login node is `pine` and the
compute nodes are `node01..node32`, managed by SLURM in partition `defq`.
The MPI implementation is **MVAPICH2 2.3.7** built with **GCC 14.2.0**.

If you run `mpirun` directly on `pine`, every MPI rank lives on the same
machine and most of the traffic ends up going through **shared memory**.
That is fast and cheap, but it is *not* what most distributed programs
actually look like — the numbers you collect that way undercount the real
cost of MPI on this cluster.

To measure cross-node MPI behaviour, submit through SLURM. That places
ranks on multiple physical nodes so messages have to traverse the cluster
interconnect:

```
sbatch scripts/submit_slurm.sh
```

The included batch script requests 4 nodes, 16 total tasks, and up to
30 minutes of wall time, and it runs `scripts/run_experiments.sh` on
that allocation. SLURM output goes to `results/slurm-<jobid>.out`.

For a quick interactive cross-node run you can also use `srun` directly:

```
srun -N 4 -n 16 ./mpi_bench --benchmark allreduce --output results/allreduce_np16_xnode.csv
```

Comparing the same benchmark **on the login node** (intra-node, shared
memory) vs **across SLURM-allocated nodes** (inter-node, real network)
is one of the most interesting things you can talk about in the
presentation: the gap between the two is exactly the cost of going across
the network.

## 16. How to generate plots

```
python3 scripts/plot_results.py results/
```

This reads every CSV under `results/`, averages across runs, and writes
six PNG files to `results/plots/`:

- `latency_vs_message_size.png`
- `bandwidth_vs_message_size.png`
- `bcast_vs_message_size.png`
- `allreduce_vs_message_size.png`
- `bcast_scaling.png` (one line per fixed message size, x = process count)
- `allreduce_scaling.png` (same)

The script needs only `pandas` and `matplotlib`. If a benchmark has no
data, that plot is skipped instead of crashing the rest.

## 17. How to interpret the expected results

A typical result set should look like:

- **Latency**: nearly flat for very small messages because the per-message
  startup cost dominates; eventually rises once the message is large
  enough that data movement dominates.
- **Bandwidth**: low for tiny messages (overhead-dominated), rises rapidly
  as message size grows, then plateaus when the link or memory subsystem
  reaches its sustained capacity.
- **Bcast**: rises monotonically with message size and grows with process
  count, but should grow slower than linearly thanks to tree algorithms.
- **Allreduce**: similar shape to broadcast but consistently more
  expensive, since data flows both ways and every rank must complete the
  reduction before the operation returns.
- **Scaling plots**: as `P` grows, the per-call cost of collectives
  increases. For small messages this is mostly synchronisation cost; for
  large messages it is dominated by the volume of data being moved.

CSV format example:

```
benchmark,processes,message_size_bytes,iterations,time_seconds,latency_us,bandwidth_MBps
latency,2,1024,10000,0.012345678,0.617,0.000000
bandwidth,2,65536,5000,0.123456789,0.000000,2654.321
bcast,8,1024,10000,0.045678901,4.568,0.000000
allreduce,8,1024,10000,0.078901234,7.890,0.000000
```

## 18. Limitations

- Results are **system-dependent**: numbers from `pine`'s shared-memory
  fabric and from cross-node InfiniBand traffic are different problems.
- **Cluster load**: other users sharing nodes or the network will move
  the numbers. Run the script multiple times.
- **Process placement**: SLURM may pack ranks differently across nodes
  on different submissions; this changes the latency/bandwidth profile.
- **MPI implementation matters**: MVAPICH2's tuning thresholds will differ
  from Open MPI's or Intel MPI's, so curves will not match those tools'
  documentation exactly.
- **Measurement noise**: very small messages are sensitive to OS noise
  and clock resolution.
- **Educational scope**: this is not a replacement for OSU MB or IMB. It
  is a teaching tool that produces real but small-scope results.
