# Presentation Outline — MPI Microbenchmarks (10 minutes, ~10 slides)

Pacing target: about 1 minute per slide. Slides 5-9 are where most of the
content lives; slides 1-4 set up the problem and slide 10 wraps up.

---

## Slide 1 — Project Goal

- Build a small MPI benchmark suite that measures the *cost of communication*
  on this cluster.
- Four primitives: latency, bandwidth, broadcast, all-reduce.
- Output: CSV files + plots that we can interpret in plain English.
- Single C file (`mpi_bench.c`) so every line is explainable.

## Slide 2 — Why Communication Matters in HPC

- HPC programs scale across many physical nodes; cooperation only happens
  by sending messages over a network.
- Even with perfectly parallel computation, communication overhead can
  cap scalability.
- "How fast is MPI on this machine?" is a load-bearing question for
  anyone porting or tuning a parallel application.

## Slide 3 — Benchmarks Implemented

- **Latency** — point-to-point startup cost (ping-pong between rank 0/1).
- **Bandwidth** — sustained transfer rate (streaming send rank 0 → rank 1).
- **Broadcast** — `MPI_Bcast`, one root → all ranks.
- **All-reduce** — `MPI_Allreduce` with `MPI_SUM`, every rank in and out.

## Slide 4 — Methodology

- Sweep message sizes 0 B … 4 MiB in powers of two.
- Sweep process counts: 2 (point-to-point); 2, 4, 8, 16 (collectives).
- Adaptive iteration count (more iterations for tiny messages).
- Warm-up loop before timing; allocation and printing outside the timed
  region.
- `MPI_Wtime` for timing; `MPI_Barrier` before timed regions.
- Collectives report the **maximum elapsed time across ranks** —
  the operation isn't done until the slowest rank is done.
- Experiments run **across SLURM-allocated compute nodes** (`sbatch
  scripts/submit_slurm.sh`) so the numbers reflect cross-node MPI traffic
  and not just shared-memory loopback on the login node.

## Slide 5 — Latency Benchmark

- Ping-pong: rank 0 sends N bytes, rank 1 receives + sends back, rank 0
  receives.
- Repeat thousands of times, divide elapsed time by `2 * iterations` to
  get one-way latency in µs.
- For tiny messages, latency is essentially constant — that constant is
  the MPI/OS/NIC startup cost.

## Slide 6 — Bandwidth Benchmark

- Streaming: rank 0 calls `MPI_Send` repeatedly; rank 1 calls `MPI_Recv`
  repeatedly.
- `bandwidth_MBps = (size * iters) / elapsed / (1024 * 1024)`.
- Tiny messages → low bandwidth (overhead-dominated). Large messages →
  bandwidth approaches the link/memory ceiling and plateaus.

## Slide 7 — Broadcast Benchmark

- `MPI_Bcast` from rank 0 to every other rank.
- One-to-many: cost grows with both size and process count, but a good
  MPI uses tree algorithms so it grows roughly logarithmically in P.
- Demonstrates *one-sided* collective cost.

## Slide 8 — All-Reduce Benchmark

- `MPI_Allreduce` with `MPI_SUM` over `MPI_DOUBLE` arrays.
- Every rank contributes data, every rank receives the global sum.
- More expensive than broadcast: data moves both ways AND a global
  synchronisation barrier is implied.
- Drives scalability ceilings in many real applications (linear solvers,
  ML training, particle simulations).

## Slide 9 — Results and Interpretation

(Insert plots here.)

- `latency_vs_message_size.png` → flat in the small-message regime, rises
  in the large-message regime; the flat value is the "latency floor" of
  this cluster.
- `bandwidth_vs_message_size.png` → S-curve climbing into a plateau;
  the plateau is the achievable peak bandwidth.
- `bcast_vs_message_size.png` and `allreduce_vs_message_size.png` →
  monotonic in size; one line per process count; allreduce sits above
  bcast at every size.
- `bcast_scaling.png` and `allreduce_scaling.png` → how cost grows with
  P at fixed message sizes; tree algorithms keep the curve flatter than
  linear.
- Optional comparison: same benchmark on the login node vs across nodes
  shows the cost of leaving shared memory.

## Slide 10 — Conclusion

- **Small messages are dominated by latency** — there is a fixed
  overhead per `MPI_Send` you cannot escape.
- **Large messages are dominated by bandwidth** — the cost is linear in
  size, capped by the network/memory ceiling.
- **Collectives add synchronisation cost** that grows with process
  count; all-reduce is consistently the most expensive of the four.
- These curves are exactly the inputs you need when reasoning about
  whether a real distributed application will scale on this cluster.
