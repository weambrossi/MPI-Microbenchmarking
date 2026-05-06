#!/usr/bin/env python3
"""
plot_results.py - Read CSVs from results/ and produce summary plots.

Usage:
    python3 scripts/plot_results.py [results_dir]

Defaults to results/ if no directory is provided.  Plots are written to
<results_dir>/plots/.  Missing data is skipped, not fatal.
"""

import glob
import os
import sys

import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless / no DISPLAY
import matplotlib.pyplot as plt


SCALING_SIZES = [8, 1024, 65536, 1048576]


def load(results_dir):
    """Concatenate every CSV in results_dir into one DataFrame."""
    files = sorted(glob.glob(os.path.join(results_dir, "*.csv")))
    if not files:
        print(f"no CSVs found in {results_dir}", file=sys.stderr)
        sys.exit(1)
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f))
        except Exception as e:
            print(f"skip {f}: {e}", file=sys.stderr)
    df = pd.concat(frames, ignore_index=True)
    # Average across runs for the same (benchmark, processes, size).
    df = df.groupby(
        ["benchmark", "processes", "message_size_bytes"], as_index=False
    ).mean(numeric_only=True)
    return df


def safe_plot(name, fn):
    """Run a plot function; on any error, skip it instead of crashing."""
    try:
        fn()
        print(f"  wrote {name}")
    except Exception as e:
        print(f"  skip {name}: {e}", file=sys.stderr)


def plot_latency_vs_size(df, out_dir):
    sub = df[df["benchmark"] == "latency"]
    if sub.empty:
        raise RuntimeError("no latency rows")
    sub = sub[sub["message_size_bytes"] > 0]   # log-x can't show 0
    plt.figure(figsize=(8, 5))
    for np_ in sorted(sub["processes"].unique()):
        s = sub[sub["processes"] == np_].sort_values("message_size_bytes")
        plt.plot(s["message_size_bytes"], s["latency_us"],
                 marker="o", label=f"np={np_}")
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Message size (bytes)")
    plt.ylabel("One-way latency (µs)")
    plt.title("Point-to-point latency (ping-pong)")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "latency_vs_message_size.png"), dpi=120)
    plt.close()


def plot_bandwidth_vs_size(df, out_dir):
    sub = df[df["benchmark"] == "bandwidth"]
    if sub.empty:
        raise RuntimeError("no bandwidth rows")
    sub = sub[sub["message_size_bytes"] > 0]
    plt.figure(figsize=(8, 5))
    for np_ in sorted(sub["processes"].unique()):
        s = sub[sub["processes"] == np_].sort_values("message_size_bytes")
        plt.plot(s["message_size_bytes"], s["bandwidth_MBps"],
                 marker="o", label=f"np={np_}")
    plt.xscale("log", base=2)
    plt.xlabel("Message size (bytes)")
    plt.ylabel("Bandwidth (MB/s)")
    plt.title("Point-to-point bandwidth (streaming)")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "bandwidth_vs_message_size.png"), dpi=120)
    plt.close()


def plot_collective_vs_size(df, bench, out_dir, fname):
    sub = df[df["benchmark"] == bench]
    if sub.empty:
        raise RuntimeError(f"no {bench} rows")
    sub = sub[sub["message_size_bytes"] > 0]
    plt.figure(figsize=(8, 5))
    for np_ in sorted(sub["processes"].unique()):
        s = sub[sub["processes"] == np_].sort_values("message_size_bytes")
        plt.plot(s["message_size_bytes"], s["latency_us"],
                 marker="o", label=f"np={np_}")
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Message size (bytes)")
    plt.ylabel(f"Average {bench} time (µs)")
    plt.title(f"{bench} time vs message size")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.legend(title="processes")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, fname), dpi=120)
    plt.close()


def plot_collective_scaling(df, bench, out_dir, fname):
    sub = df[df["benchmark"] == bench]
    if sub.empty:
        raise RuntimeError(f"no {bench} rows")
    plt.figure(figsize=(8, 5))
    plotted = 0
    for sz in SCALING_SIZES:
        s = sub[sub["message_size_bytes"] == sz].sort_values("processes")
        if s.empty:
            continue
        plt.plot(s["processes"], s["latency_us"],
                 marker="o", label=f"{sz} B")
        plotted += 1
    if plotted == 0:
        raise RuntimeError(f"no scaling-size data for {bench}")
    plt.xlabel("Process count")
    plt.ylabel(f"Average {bench} time (µs)")
    plt.title(f"{bench} scaling vs process count")
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.legend(title="message size")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, fname), dpi=120)
    plt.close()


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    out_dir = os.path.join(results_dir, "plots")
    os.makedirs(out_dir, exist_ok=True)

    df = load(results_dir)
    print(f"loaded {len(df)} averaged rows from {results_dir}/")

    safe_plot("latency_vs_message_size.png",
              lambda: plot_latency_vs_size(df, out_dir))
    safe_plot("bandwidth_vs_message_size.png",
              lambda: plot_bandwidth_vs_size(df, out_dir))
    safe_plot("bcast_vs_message_size.png",
              lambda: plot_collective_vs_size(df, "bcast", out_dir,
                                              "bcast_vs_message_size.png"))
    safe_plot("allreduce_vs_message_size.png",
              lambda: plot_collective_vs_size(df, "allreduce", out_dir,
                                              "allreduce_vs_message_size.png"))
    safe_plot("bcast_scaling.png",
              lambda: plot_collective_scaling(df, "bcast", out_dir,
                                              "bcast_scaling.png"))
    safe_plot("allreduce_scaling.png",
              lambda: plot_collective_scaling(df, "allreduce", out_dir,
                                              "allreduce_scaling.png"))

    print(f"plots in {out_dir}/")


if __name__ == "__main__":
    main()
