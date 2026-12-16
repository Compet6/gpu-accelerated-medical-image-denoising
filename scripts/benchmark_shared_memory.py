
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
OUTPUT = ROOT / "results" / "images" / "shared_memory"
REFERENCE = ROOT / "results" / "images" / "benchmarks"
REPORT = ROOT / "results" / "benchmarks"

SIZES = [
    (181, 217),
    (512, 512),
    (1024, 1024),
    (2048, 2048)
]

BLOCK_SIZES = [8, 16, 32]

REPETITIONS = 6

VERSIONS = {
    "global": "bilateral_cuda.exe",
    "shared": "bilateral_shared.exe"
}


def load_image(path):

    with Image.open(path) as image:
        return np.array(image.convert("L"))


def run_benchmark(
    version, width, height, block_size, reference
):

    executable = BUILD / VERSIONS[version]

    source = DATA / f"image_{width}x{height}.pgm"

    destination = OUTPUT / (
        f"bilateral_{version}_{width}x{height}"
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

    wall_time = (
        time.perf_counter() - start
    ) * 1000

    if "Processing: PASS" not in result.stdout:
        raise RuntimeError("Processing failed")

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
        raise RuntimeError("Missing timing metrics")

    metrics["wall_time_ms"] = wall_time

    # Validate image against sequential reference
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
            f"Validation failed: {version}, "
            f"{width}x{height}, "
            f"block={block_size}"
        )

    metrics["validation"] = "PASS"

    return metrics


def median_metric(records, key):

    return statistics.median(
        row[key] for row in records
    )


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

    raw_records = []
    summary_records = []

    print("===== SHARED MEMORY BENCHMARK =====")

    for width, height in SIZES:

        reference_path = REFERENCE / (
            f"bilateral_seq_{width}x{height}.pgm"
        )

        reference = load_image(reference_path)

        for block_size in BLOCK_SIZES:

            print(
                f"\nImage: {width}x{height} | "
                f"Block: {block_size}x{block_size}"
            )

            runs = {
                "global": [],
                "shared": []
            }

            for repetition in range(
                1, REPETITIONS + 1
            ):

                # Alternate execution order
                order = (
                    ["global", "shared"]
                    if repetition % 2 == 1
                    else ["shared", "global"]
                )

                for version in order:

                    metrics = run_benchmark(
                        version,
                        width,
                        height,
                        block_size,
                        reference
                    )

                    runs[version].append(metrics)

                    raw_records.append({
                        "algorithm": "bilateral",
                        "version": version,
                        "width": width,
                        "height": height,
                        "pixels": width * height,
                        "block_size": block_size,
                        "threads_per_block":
                            block_size ** 2,
                        "shared_memory_bytes":
                            (block_size + 6) ** 2
                            if version == "shared"
                            else 0,
                        "repetition": repetition,
                        **metrics
                    })

                    print(
                        f"{version:6} | "
                        f"Run {repetition}/{REPETITIONS} | "
                        f"Runtime: "
                        f"{metrics['runtime_ms']:.4f} ms | "
                        f"Kernel: "
                        f"{metrics['kernel_ms']:.4f} ms",
                        flush=True
                    )

            global_runtime = median_metric(
                runs["global"], "runtime_ms"
            )

            shared_runtime = median_metric(
                runs["shared"], "runtime_ms"
            )

            global_kernel = median_metric(
                runs["global"], "kernel_ms"
            )

            shared_kernel = median_metric(
                runs["shared"], "kernel_ms"
            )

            global_wall = median_metric(
                runs["global"], "wall_time_ms"
            )

            shared_wall = median_metric(
                runs["shared"], "wall_time_ms"
            )

            runtime_speedup = (
                global_runtime / shared_runtime
            )

            kernel_speedup = (
                global_kernel / shared_kernel
            )

            runtime_improvement = (
                1 - shared_runtime / global_runtime
            ) * 100

            kernel_improvement = (
                1 - shared_kernel / global_kernel
            ) * 100

            winner = (
                "shared"
                if shared_runtime < global_runtime
                else "global"
                if global_runtime < shared_runtime
                else "tie"
            )

            summary_records.append({
                "algorithm": "bilateral",
                "width": width,
                "height": height,
                "pixels": width * height,
                "block_size": block_size,
                "threads_per_block": block_size ** 2,
                "shared_memory_bytes":
                    (block_size + 6) ** 2,
                "repetitions": REPETITIONS,

                "global_runtime_ms": global_runtime,
                "shared_runtime_ms": shared_runtime,

                "global_kernel_ms": global_kernel,
                "shared_kernel_ms": shared_kernel,

                "global_wall_ms": global_wall,
                "shared_wall_ms": shared_wall,

                "global_h2d_ms": median_metric(
                    runs["global"], "h2d_ms"
                ),

                "shared_h2d_ms": median_metric(
                    runs["shared"], "h2d_ms"
                ),

                "global_d2h_ms": median_metric(
                    runs["global"], "d2h_ms"
                ),

                "shared_d2h_ms": median_metric(
                    runs["shared"], "d2h_ms"
                ),

                "global_stddev_ms": statistics.stdev(
                    r["runtime_ms"]
                    for r in runs["global"]
                ),

                "shared_stddev_ms": statistics.stdev(
                    r["runtime_ms"]
                    for r in runs["shared"]
                ),

                "runtime_speedup": runtime_speedup,
                "kernel_speedup": kernel_speedup,

                "runtime_improvement_percent":
                    runtime_improvement,

                "kernel_improvement_percent":
                    kernel_improvement,

                "global_max_difference": max(
                    r["max_difference"]
                    for r in runs["global"]
                ),

                "shared_max_difference": max(
                    r["max_difference"]
                    for r in runs["shared"]
                ),

                "winner": winner,
                "validation": "PASS"
            })

            print(
                f"Runtime improvement: "
                f"{runtime_improvement:.2f}%"
            )

            print(
                f"Kernel improvement: "
                f"{kernel_improvement:.2f}%"
            )

            print(f"Winner: {winner.upper()}")

            save_csv(
                REPORT / "shared_memory_raw.csv",
                raw_records
            )

            save_csv(
                REPORT / "shared_memory_summary.csv",
                summary_records
            )

    print("\n===== SHARED MEMORY SUMMARY =====")

    for row in summary_records:

        print(
            f"{row['width']}x{row['height']} | "
            f"Block: {row['block_size']}x"
            f"{row['block_size']} | "
            f"Global: "
            f"{row['global_runtime_ms']:.4f} ms | "
            f"Shared: "
            f"{row['shared_runtime_ms']:.4f} ms | "
            f"Runtime improvement: "
            f"{row['runtime_improvement_percent']:.2f}% | "
            f"Kernel improvement: "
            f"{row['kernel_improvement_percent']:.2f}% | "
            f"Winner: {row['winner'].upper()}"
        )

    shared_wins = sum(
        row["winner"] == "shared"
        for row in summary_records
    )

    global_wins = sum(
        row["winner"] == "global"
        for row in summary_records
    )

    ties = sum(
        row["winner"] == "tie"
        for row in summary_records
    )

    print("\n===== BENCHMARK SUMMARY =====")

    print(f"Total executions: {len(raw_records)}")

    print(
        f"Configurations compared: "
        f"{len(summary_records)}"
    )

    print(f"Shared memory wins: {shared_wins}")
    print(f"Global memory wins: {global_wins}")
    print(f"Ties: {ties}")

    print(
        f"Successful validations: "
        f"{len(raw_records)}"
    )

    print("Shared memory benchmark: PASS")


if __name__ == "__main__":
    main()
