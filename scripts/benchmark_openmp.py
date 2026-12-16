
import os
import csv
import subprocess
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

BUILD = ROOT / "build"
DATA = ROOT / "data" / "noisy" / "benchmarks"
OUTPUT = ROOT / "results" / "images" / "benchmarks"
REPORT = ROOT / "results" / "benchmarks"

ALGORITHMS = ["bilateral", "anisotropic"]

SIZES = [
    (181, 217),
    (512, 512),
    (1024, 1024),
    (2048, 2048)
]

THREADS = [1, 2, 4, 6, 8, 12]

REPETITIONS = 3


def load_baselines():

    baselines = {}

    with open(
        REPORT / "sequential_summary.csv",
        newline="",
        encoding="utf-8"
    ) as file:

        for row in csv.DictReader(file):

            key = (
                row["algorithm"],
                int(row["width"]),
                int(row["height"])
            )

            baselines[key] = float(row["median_ms"])

    return baselines


def run_benchmark(
    algorithm, width, height, threads
):

    executable = BUILD / f"{algorithm}_omp.exe"

    source = DATA / f"image_{width}x{height}.pgm"

    destination = OUTPUT / (
        f"{algorithm}_omp_{width}x{height}"
        f"_t{threads}.pgm"
    )

    env = os.environ.copy()

    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_DYNAMIC"] = "FALSE"

    command = [
        str(executable),
        str(source),
        str(destination)
    ]

    start = time.perf_counter()

    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True
    )

    wall_time = (time.perf_counter() - start) * 1000

    if "Processing: PASS" not in result.stdout:
        raise RuntimeError("Processing failed")

    reported_threads = None
    runtime = None

    for line in result.stdout.splitlines():

        if line.startswith("Runtime:"):

            runtime = float(
                line.split(":")[1].strip().split()[0]
            )

        if line.startswith("Max threads:"):

            reported_threads = int(
                line.split(":")[1].strip()
            )

    if runtime is None:
        raise RuntimeError("Runtime not found")

    if reported_threads != threads:
        raise RuntimeError("Thread configuration mismatch")

    # Validate against sequential reference
    reference_path = OUTPUT / (
        f"{algorithm}_seq_{width}x{height}.pgm"
    )

    with Image.open(reference_path) as image:
        reference = np.array(image)

    with Image.open(destination) as image:
        processed = np.array(image)

    if not np.array_equal(reference, processed):
        raise RuntimeError(
            f"Validation failed: {algorithm}, "
            f"{width}x{height}, threads={threads}"
        )

    return runtime, wall_time


def save_csv(path, records):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    baselines = load_baselines()

    raw_records = []
    summary_records = []

    print("===== OPENMP BENCHMARK =====")

    for algorithm in ALGORITHMS:

        print(f"\nAlgorithm: {algorithm}")

        for width, height in SIZES:

            baseline = baselines[
                (algorithm, width, height)
            ]

            for threads in THREADS:

                runtimes = []
                wall_times = []

                for repetition in range(
                    1, REPETITIONS + 1
                ):

                    runtime, wall_time = run_benchmark(
                        algorithm,
                        width,
                        height,
                        threads
                    )

                    runtimes.append(runtime)
                    wall_times.append(wall_time)

                    raw_records.append({
                        "algorithm": algorithm,
                        "version": "omp",
                        "width": width,
                        "height": height,
                        "pixels": width * height,
                        "threads": threads,
                        "repetition": repetition,
                        "runtime_ms": runtime,
                        "wall_time_ms": wall_time,
                        "validation": "PASS"
                    })

                    print(
                        f"{width}x{height} | "
                        f"Threads: {threads:2} | "
                        f"Run {repetition}/{REPETITIONS} | "
                        f"Runtime: {runtime:.4f} ms",
                        flush=True
                    )

                median = statistics.median(runtimes)

                speedup = baseline / median

                efficiency = (
                    speedup / threads
                ) * 100

                summary_records.append({
                    "algorithm": algorithm,
                    "version": "omp",
                    "width": width,
                    "height": height,
                    "pixels": width * height,
                    "threads": threads,
                    "repetitions": REPETITIONS,
                    "mean_ms": statistics.mean(runtimes),
                    "median_ms": median,
                    "min_ms": min(runtimes),
                    "max_ms": max(runtimes),
                    "stddev_ms": statistics.stdev(runtimes),
                    "median_wall_ms": statistics.median(
                        wall_times
                    ),
                    "baseline_ms": baseline,
                    "speedup": speedup,
                    "efficiency_percent": efficiency,
                    "validation": "PASS"
                })

                print(
                    f"Median: {median:.4f} ms | "
                    f"Speedup: {speedup:.2f}x | "
                    f"Efficiency: {efficiency:.2f}%"
                )

                save_csv(
                    REPORT / "openmp_raw.csv",
                    raw_records
                )

                save_csv(
                    REPORT / "openmp_summary.csv",
                    summary_records
                )

    print("\n===== BEST CONFIGURATIONS =====")

    for algorithm in ALGORITHMS:

        for width, height in SIZES:

            candidates = [
                row for row in summary_records
                if row["algorithm"] == algorithm
                and row["width"] == width
                and row["height"] == height
            ]

            best = min(
                candidates,
                key=lambda row: row["median_ms"]
            )

            print(
                f"{algorithm:12} | "
                f"{width}x{height} | "
                f"Threads: {best['threads']:2} | "
                f"Median: {best['median_ms']:.4f} ms | "
                f"Speedup: {best['speedup']:.2f}x | "
                f"Efficiency: "
                f"{best['efficiency_percent']:.2f}%"
            )

    print("\n===== BENCHMARK SUMMARY =====")

    print(f"Total executions: {len(raw_records)}")
    print(f"Configurations: {len(summary_records)}")
    print(f"Successful validations: {len(raw_records)}")
    print("OpenMP benchmark: PASS")


if __name__ == "__main__":
    main()
