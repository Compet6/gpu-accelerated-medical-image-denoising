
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

BLOCK_SIZES = [8, 16, 32]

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

            baselines[key] = {
                "runtime": float(row["median_ms"]),
                "wall": float(row["median_wall_ms"])
            }

    return baselines


def load_openmp_results():

    best_results = {}

    with open(
        REPORT / "openmp_summary.csv",
        newline="",
        encoding="utf-8"
    ) as file:

        for row in csv.DictReader(file):

            key = (
                row["algorithm"],
                int(row["width"]),
                int(row["height"])
            )

            runtime = float(row["median_ms"])

            if (
                key not in best_results
                or runtime < best_results[key]
            ):
                best_results[key] = runtime

    return best_results


def load_image(path):

    with Image.open(path) as image:
        return np.array(image)


def run_benchmark(
    algorithm, width, height, block_size
):

    executable = BUILD / f"{algorithm}_cuda.exe"

    source = DATA / f"image_{width}x{height}.pgm"

    destination = OUTPUT / (
        f"{algorithm}_cuda_{width}x{height}"
        f"_b{block_size}.pgm"
    )

    command = [
        str(executable),
        str(source),
        str(destination),
        str(block_size)
    ]

    start = time.perf_counter()

    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True
    )

    wall_time = (time.perf_counter() - start) * 1000

    if "Processing: PASS" not in result.stdout:
        raise RuntimeError("CUDA processing failed")

    labels = {
        "Runtime": "runtime_ms",
        "Kernel": "kernel_ms",
        "Host to Device": "h2d_ms",
        "Device to Host": "d2h_ms"
    }

    metrics = {}

    for line in result.stdout.splitlines():

        for label, key in labels.items():

            if line.startswith(label + ":"):

                metrics[key] = float(
                    line.split(":", 1)[1]
                    .strip().split()[0]
                )

    if len(metrics) != len(labels):
        raise RuntimeError("Missing CUDA timing metrics")

    metrics["wall_time_ms"] = wall_time

    # Validate against sequential reference
    reference_path = OUTPUT / (
        f"{algorithm}_seq_{width}x{height}.pgm"
    )

    reference = load_image(reference_path)
    processed = load_image(destination)

    if reference.shape != processed.shape:
        raise RuntimeError("Image shape mismatch")

    difference = np.abs(
        reference.astype(np.int16) -
        processed.astype(np.int16)
    )

    metrics["max_difference"] = int(
        difference.max()
    )

    metrics["different_pixels"] = int(
        np.count_nonzero(difference)
    )

    if metrics["max_difference"] > 1:

        raise RuntimeError(
            f"Validation failed: {algorithm}, "
            f"{width}x{height}, "
            f"block={block_size}"
        )

    metrics["validation"] = "PASS"

    return metrics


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
    openmp_results = load_openmp_results()

    raw_records = []
    summary_records = []

    print("===== CUDA BENCHMARK =====")

    for algorithm in ALGORITHMS:

        print(f"\nAlgorithm: {algorithm}")

        for width, height in SIZES:

            key = (algorithm, width, height)

            baseline = baselines[key]["runtime"]
            baseline_wall = baselines[key]["wall"]

            best_openmp = openmp_results[key]

            for block_size in BLOCK_SIZES:

                runs = []

                for repetition in range(
                    1, REPETITIONS + 1
                ):

                    metrics = run_benchmark(
                        algorithm,
                        width,
                        height,
                        block_size
                    )

                    runs.append(metrics)

                    raw_records.append({
                        "algorithm": algorithm,
                        "version": "cuda",
                        "width": width,
                        "height": height,
                        "pixels": width * height,
                        "block_size": block_size,
                        "threads_per_block": block_size ** 2,
                        "repetition": repetition,
                        **metrics
                    })

                    print(
                        f"{width}x{height} | "
                        f"Block: {block_size}x{block_size} | "
                        f"Run {repetition}/{REPETITIONS} | "
                        f"Runtime: "
                        f"{metrics['runtime_ms']:.4f} ms",
                        flush=True
                    )

                runtimes = [
                    r["runtime_ms"] for r in runs
                ]

                median = statistics.median(runtimes)

                median_kernel = statistics.median(
                    r["kernel_ms"] for r in runs
                )

                median_h2d = statistics.median(
                    r["h2d_ms"] for r in runs
                )

                median_d2h = statistics.median(
                    r["d2h_ms"] for r in runs
                )

                median_wall = statistics.median(
                    r["wall_time_ms"] for r in runs
                )

                speedup = baseline / median

                speedup_openmp = best_openmp / median

                wall_speedup = (
                    baseline_wall / median_wall
                )

                transfer_percent = statistics.median(
                    (
                        r["h2d_ms"] + r["d2h_ms"]
                    ) / r["runtime_ms"] * 100
                    for r in runs
                )

                throughput = (
                    width * height
                ) / (median * 1000)

                summary_records.append({
                    "algorithm": algorithm,
                    "version": "cuda",
                    "width": width,
                    "height": height,
                    "pixels": width * height,
                    "block_size": block_size,
                    "threads_per_block": block_size ** 2,
                    "repetitions": REPETITIONS,
                    "mean_ms": statistics.mean(runtimes),
                    "median_ms": median,
                    "min_ms": min(runtimes),
                    "max_ms": max(runtimes),
                    "stddev_ms": statistics.stdev(runtimes),
                    "median_kernel_ms": median_kernel,
                    "median_h2d_ms": median_h2d,
                    "median_d2h_ms": median_d2h,
                    "median_wall_ms": median_wall,
                    "baseline_ms": baseline,
                    "best_openmp_ms": best_openmp,
                    "speedup": speedup,
                    "speedup_vs_openmp": speedup_openmp,
                    "wall_speedup": wall_speedup,
                    "transfer_percent": transfer_percent,
                    "megapixels_per_second": throughput,
                    "max_difference": max(
                        r["max_difference"] for r in runs
                    ),
                    "validation": "PASS"
                })

                print(
                    f"Median: {median:.4f} ms | "
                    f"Kernel: {median_kernel:.4f} ms | "
                    f"Speedup: {speedup:.2f}x | "
                    f"Transfer: {transfer_percent:.2f}%"
                )

                save_csv(
                    REPORT / "cuda_raw.csv",
                    raw_records
                )

                save_csv(
                    REPORT / "cuda_summary.csv",
                    summary_records
                )

    print("\n===== BEST CUDA CONFIGURATIONS =====")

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
                f"Block: {best['block_size']}x"
                f"{best['block_size']} | "
                f"Median: {best['median_ms']:.4f} ms | "
                f"Speedup: {best['speedup']:.2f}x | "
                f"vs OpenMP: "
                f"{best['speedup_vs_openmp']:.2f}x | "
                f"Transfer: "
                f"{best['transfer_percent']:.2f}%"
            )

    print("\n===== BENCHMARK SUMMARY =====")

    print(f"Total executions: {len(raw_records)}")
    print(f"Configurations: {len(summary_records)}")
    print(f"Successful validations: {len(raw_records)}")

    print("CUDA benchmark: PASS")


if __name__ == "__main__":
    main()
