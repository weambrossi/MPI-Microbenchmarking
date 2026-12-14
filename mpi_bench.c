/*
 * mpi_bench.c - MPI Microbenchmarks
 * Ethan Ambrossi and Joud Bitar
 *
 * Measures four MPI communication primitives:
 *   - point-to-point latency (ping-pong)
 *   - point-to-point bandwidth (streaming)
 *   - MPI_Bcast
 *   - MPI_Allreduce (sum of doubles)
 *
 * Build:  make
 * Run:    mpirun -np N ./mpi_bench --benchmark <name> [--output FILE]
 *                                  [--min-size B] [--max-size B]
 *                                  [--iterations N]
 */

#include <mpi.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

/* ------------------------------------------------------------------ */
/* CSV header — single source of truth                                */
/* ------------------------------------------------------------------ */
static const char *CSV_HEADER =
    "benchmark,processes,message_size_bytes,iterations,"
    "time_seconds,latency_us,bandwidth_MBps\n";

/* ------------------------------------------------------------------ */
/* Default message-size sweep: powers of two from 0 to 4 MiB          */
/* ------------------------------------------------------------------ */
static const size_t DEFAULT_SIZES[] = {
    0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024,
    2048, 4096, 8192, 16384, 32768, 65536, 131072,
    262144, 524288, 1048576, 2097152, 4194304
};
static const int DEFAULT_SIZES_N =
    (int)(sizeof(DEFAULT_SIZES) / sizeof(DEFAULT_SIZES[0]));

/* ------------------------------------------------------------------ */
/* CLI options                                                        */
/* ------------------------------------------------------------------ */
typedef struct {
    const char *benchmark;     /* "latency"|"bandwidth"|"bcast"|"allreduce"|"all" */
    const char *output;        /* NULL => stdout */
    size_t      min_size;      /* default 0      */
    size_t      max_size;      /* default 4 MiB  */
    int         iterations;    /* 0 => adaptive  */
} bench_opts_t;

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: mpirun -np N %s --benchmark <name> [options]\n"
        "  --benchmark   latency | bandwidth | bcast | allreduce | all\n"
        "  --output      path/to/file.csv  (default: stdout)\n"
        "  --min-size    bytes             (default: 0)\n"
        "  --max-size    bytes             (default: 4194304)\n"
        "  --iterations  N                 (default: adaptive per size)\n",
        prog);
}

/* parse_args: returns 0 on success, nonzero to abort. */
static int parse_args(int argc, char **argv, bench_opts_t *opts) {
    opts->benchmark  = NULL;
    opts->output     = NULL;
    opts->min_size   = 0;
    opts->max_size   = 4 * 1024 * 1024;
    opts->iterations = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--benchmark") == 0 && i + 1 < argc) {
            opts->benchmark = argv[++i];
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            opts->output = argv[++i];
        } else if (strcmp(argv[i], "--min-size") == 0 && i + 1 < argc) {
            opts->min_size = (size_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--max-size") == 0 && i + 1 < argc) {
            opts->max_size = (size_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
            opts->iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 1;
        } else {
            fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
        }
    }

    if (!opts->benchmark) {
        fprintf(stderr, "Missing required --benchmark\n");
        usage(argv[0]);
        return 1;
    }
    if (strcmp(opts->benchmark, "latency")   != 0 &&
        strcmp(opts->benchmark, "bandwidth") != 0 &&
        strcmp(opts->benchmark, "bcast")     != 0 &&
        strcmp(opts->benchmark, "allreduce") != 0 &&
        strcmp(opts->benchmark, "all")       != 0) {
        fprintf(stderr, "Invalid --benchmark: %s\n", opts->benchmark);
        usage(argv[0]);
        return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Iteration policy                                                   */
/* ------------------------------------------------------------------ */
static int iterations_for_size(size_t bytes, int override) {
    if (override > 0) return override;
    if (bytes <= 1024)         return 10000;
    if (bytes <= 65536)        return 5000;
    if (bytes <= 1048576)      return 1000;
    return 100;
}

static int warmup_for(int iters) {
    int w = iters / 10;
    return (w > 10) ? w : 10;
}

/* Filter the default size list to [min, max].  Caller frees. */
static size_t *make_size_list(size_t min, size_t max, int *out_count) {
    size_t *list = (size_t *)malloc(sizeof(size_t) * DEFAULT_SIZES_N);
    int n = 0;
    for (int i = 0; i < DEFAULT_SIZES_N; i++) {
        size_t s = DEFAULT_SIZES[i];
        if (s >= min && s <= max) list[n++] = s;
    }
    *out_count = n;
    return list;
}

/* ------------------------------------------------------------------ */
/* CSV output (rank 0 only — fp may be NULL on other ranks)           */
/* ------------------------------------------------------------------ */
static void write_csv_header(FILE *fp) {
    if (fp) fputs(CSV_HEADER, fp);
}

static void write_csv_row(FILE *fp, const char *bench, int procs,
                          size_t bytes, int iters, double secs,
                          double lat_us, double bw_MBps) {
    if (!fp) return;
    fprintf(fp, "%s,%d,%zu,%d,%.9f,%.6f,%.6f\n",
            bench, procs, bytes, iters, secs, lat_us, bw_MBps);
    fflush(fp);
}

/* ------------------------------------------------------------------ */
/* Benchmark 1: point-to-point latency (ping-pong)                    */
/* ------------------------------------------------------------------ */
static void run_latency(MPI_Comm comm, const bench_opts_t *opts, FILE *out) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (size > 2 && rank == 0) {
        fprintf(stderr,
            "[note] latency uses only ranks 0 and 1; %d processes were "
            "launched, the rest will idle in this benchmark.\n", size);
    }
    if (size < 2) {
        if (rank == 0)
            fprintf(stderr, "[error] latency needs at least 2 ranks.\n");
        return;
    }

    int n_sizes = 0;
    size_t *sizes = make_size_list(opts->min_size, opts->max_size, &n_sizes);

    for (int s = 0; s < n_sizes; s++) {
        size_t msg = sizes[s];
        int iters  = iterations_for_size(msg, opts->iterations);
        int warm   = warmup_for(iters);

        /* Always allocate at least 1 byte so the buffer pointer is valid. */
        size_t alloc = (msg == 0) ? 1 : msg;
        char *buf = (char *)malloc(alloc);
        if (!buf) { fprintf(stderr, "malloc failed\n"); MPI_Abort(comm, 1); }
        memset(buf, 0, alloc);

        if (rank == 0 || rank == 1) {
            /* warm-up */
            for (int i = 0; i < warm; i++) {
                if (rank == 0) {
                    MPI_Send(buf, (int)msg, MPI_BYTE, 1, 0, comm);
                    MPI_Recv(buf, (int)msg, MPI_BYTE, 1, 0, comm,
                             MPI_STATUS_IGNORE);
                } else {
                    MPI_Recv(buf, (int)msg, MPI_BYTE, 0, 0, comm,
                             MPI_STATUS_IGNORE);
                    MPI_Send(buf, (int)msg, MPI_BYTE, 0, 0, comm);
                }
            }

            MPI_Barrier(comm);
            double t0 = MPI_Wtime();
            for (int i = 0; i < iters; i++) {
                if (rank == 0) {
                    MPI_Send(buf, (int)msg, MPI_BYTE, 1, 0, comm);
                    MPI_Recv(buf, (int)msg, MPI_BYTE, 1, 0, comm,
                             MPI_STATUS_IGNORE);
                } else {
                    MPI_Recv(buf, (int)msg, MPI_BYTE, 0, 0, comm,
                             MPI_STATUS_IGNORE);
                    MPI_Send(buf, (int)msg, MPI_BYTE, 0, 0, comm);
                }
            }
            double elapsed = MPI_Wtime() - t0;

            if (rank == 0) {
                /* one-way latency = round-trip / (2 * iters) */
                double lat_us = (elapsed / (2.0 * iters)) * 1.0e6;
                write_csv_row(out, "latency", size, msg, iters,
                              elapsed, lat_us, 0.0);
            }
        } else {
            /* Idle ranks still need the barrier so things stay ordered. */
            MPI_Barrier(comm);
        }

        free(buf);
    }

    free(sizes);
}

/* ------------------------------------------------------------------ */
/* Benchmark 2: point-to-point bandwidth (streaming send)             */
/* ------------------------------------------------------------------ */
static void run_bandwidth(MPI_Comm comm, const bench_opts_t *opts, FILE *out) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    if (size > 2 && rank == 0) {
        fprintf(stderr,
            "[note] bandwidth uses only ranks 0 and 1; %d processes were "
            "launched, the rest will idle in this benchmark.\n", size);
    }
    if (size < 2) {
        if (rank == 0)
            fprintf(stderr, "[error] bandwidth needs at least 2 ranks.\n");
        return;
    }

    int n_sizes = 0;
    size_t *sizes = make_size_list(opts->min_size, opts->max_size, &n_sizes);

    for (int s = 0; s < n_sizes; s++) {
        size_t msg = sizes[s];
        if (msg == 0) continue;                 /* no bandwidth at 0 bytes */

        int iters = iterations_for_size(msg, opts->iterations);
        int warm  = warmup_for(iters);

        char *buf = (char *)malloc(msg);
        if (!buf) { fprintf(stderr, "malloc failed\n"); MPI_Abort(comm, 1); }
        memset(buf, 0, msg);

        if (rank == 0 || rank == 1) {
            /* warm-up */
            for (int i = 0; i < warm; i++) {
                if (rank == 0)
                    MPI_Send(buf, (int)msg, MPI_BYTE, 1, 0, comm);
                else
                    MPI_Recv(buf, (int)msg, MPI_BYTE, 0, 0, comm,
                             MPI_STATUS_IGNORE);
            }

            MPI_Barrier(comm);
            double t0 = MPI_Wtime();
            for (int i = 0; i < iters; i++) {
                if (rank == 0)
                    MPI_Send(buf, (int)msg, MPI_BYTE, 1, 0, comm);
                else
                    MPI_Recv(buf, (int)msg, MPI_BYTE, 0, 0, comm,
                             MPI_STATUS_IGNORE);
            }
            double elapsed = MPI_Wtime() - t0;

            if (rank == 0) {
                double total_bytes = (double)msg * (double)iters;
                double bw_MBps = (elapsed > 0.0)
                    ? (total_bytes / elapsed) / (1024.0 * 1024.0)
                    : 0.0;
                write_csv_row(out, "bandwidth", size, msg, iters,
                              elapsed, 0.0, bw_MBps);
            }
        } else {
            MPI_Barrier(comm);
        }

        free(buf);
    }

    free(sizes);
}

/* ------------------------------------------------------------------ */
/* Benchmark 3: MPI_Bcast                                             */
/* ------------------------------------------------------------------ */
static void run_bcast(MPI_Comm comm, const bench_opts_t *opts, FILE *out) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int n_sizes = 0;
    size_t *sizes = make_size_list(opts->min_size, opts->max_size, &n_sizes);

    for (int s = 0; s < n_sizes; s++) {
        size_t msg = sizes[s];
        int iters  = iterations_for_size(msg, opts->iterations);
        int warm   = warmup_for(iters);

        size_t alloc = (msg == 0) ? 1 : msg;
        char *buf = (char *)malloc(alloc);
        if (!buf) { fprintf(stderr, "malloc failed\n"); MPI_Abort(comm, 1); }
        memset(buf, 0, alloc);

        for (int i = 0; i < warm; i++)
            MPI_Bcast(buf, (int)msg, MPI_BYTE, 0, comm);

        MPI_Barrier(comm);
        double t0 = MPI_Wtime();
        for (int i = 0; i < iters; i++)
            MPI_Bcast(buf, (int)msg, MPI_BYTE, 0, comm);
        double elapsed = MPI_Wtime() - t0;

        /* A collective is only finished when every rank is done — so the
         * slowest rank's elapsed time is the operation's true cost. */
        double max_elapsed = 0.0;
        MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

        if (rank == 0) {
            double lat_us = (max_elapsed / iters) * 1.0e6;
            write_csv_row(out, "bcast", size, msg, iters,
                          max_elapsed, lat_us, 0.0);
        }

        free(buf);
    }

    free(sizes);
}

/* ------------------------------------------------------------------ */
/* Benchmark 4: MPI_Allreduce (sum of doubles)                        */
/* ------------------------------------------------------------------ */
static void run_allreduce(MPI_Comm comm, const bench_opts_t *opts, FILE *out) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int n_sizes = 0;
    size_t *sizes = make_size_list(opts->min_size, opts->max_size, &n_sizes);

    for (int s = 0; s < n_sizes; s++) {
        size_t msg = sizes[s];
        if (msg == 0) continue;     /* skip 0-byte allreduce */

        int count = (int)(msg / sizeof(double));
        if (count < 1) count = 1;

        int iters = iterations_for_size(msg, opts->iterations);
        int warm  = warmup_for(iters);

        double *sendbuf = (double *)malloc(sizeof(double) * count);
        double *recvbuf = (double *)malloc(sizeof(double) * count);
        if (!sendbuf || !recvbuf) {
            fprintf(stderr, "malloc failed\n"); MPI_Abort(comm, 1);
        }
        for (int i = 0; i < count; i++) sendbuf[i] = (double)rank + 1.0;

        for (int i = 0; i < warm; i++)
            MPI_Allreduce(sendbuf, recvbuf, count, MPI_DOUBLE, MPI_SUM, comm);

        MPI_Barrier(comm);
        double t0 = MPI_Wtime();
        for (int i = 0; i < iters; i++)
            MPI_Allreduce(sendbuf, recvbuf, count, MPI_DOUBLE, MPI_SUM, comm);
        double elapsed = MPI_Wtime() - t0;

        double max_elapsed = 0.0;
        MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

        /* Single correctness check, outside the timed region. */
        double expected = (double)size * ((double)size + 1.0) / 2.0;
        if (fabs(recvbuf[0] - expected) > 1e-6 * expected) {
            fprintf(stderr,
                "[warn] rank %d allreduce mismatch at size=%zu: "
                "got %.6f, expected %.6f\n",
                rank, msg, recvbuf[0], expected);
        }

        if (rank == 0) {
            double lat_us = (max_elapsed / iters) * 1.0e6;
            write_csv_row(out, "allreduce", size, msg, iters,
                          max_elapsed, lat_us, 0.0);
        }

        free(sendbuf);
        free(recvbuf);
    }

    free(sizes);
}

/* ------------------------------------------------------------------ */
/* main                                                               */
/* ------------------------------------------------------------------ */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    bench_opts_t opts;
    if (parse_args(argc, argv, &opts) != 0) {
        MPI_Finalize();
        return 1;
    }

    FILE *out = NULL;
    if (rank == 0) {
        if (opts.output) {
            out = fopen(opts.output, "w");
            if (!out) {
                fprintf(stderr, "Cannot open output file: %s\n", opts.output);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        } else {
            out = stdout;
        }
        write_csv_header(out);
    }

    if (strcmp(opts.benchmark, "latency") == 0) {
        run_latency(MPI_COMM_WORLD, &opts, out);
    } else if (strcmp(opts.benchmark, "bandwidth") == 0) {
        run_bandwidth(MPI_COMM_WORLD, &opts, out);
    } else if (strcmp(opts.benchmark, "bcast") == 0) {
        run_bcast(MPI_COMM_WORLD, &opts, out);
    } else if (strcmp(opts.benchmark, "allreduce") == 0) {
        run_allreduce(MPI_COMM_WORLD, &opts, out);
    } else if (strcmp(opts.benchmark, "all") == 0) {
        run_latency  (MPI_COMM_WORLD, &opts, out);
        run_bandwidth(MPI_COMM_WORLD, &opts, out);
        run_bcast    (MPI_COMM_WORLD, &opts, out);
        run_allreduce(MPI_COMM_WORLD, &opts, out);
    }

    if (rank == 0 && out && out != stdout) fclose(out);

    MPI_Finalize();
    return 0;
}
