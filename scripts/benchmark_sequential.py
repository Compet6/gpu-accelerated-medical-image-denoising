
import csv
import subprocess
import statistics
import time
from pathlib import Path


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

REPETITIONS = 3


def run_benchmark(algorithm, width, height):

    executable = BUILD / f"{algorithm}_seq.exe"

    source = DATA / f"image_{width}x{height}.pgm"

    destination = OUTPUT / (
        f"{algorithm}_seq_{width}x{height}.pgm"
    )

    command = [
        str(executable),
        str(source),
        str(destination)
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
        raise RuntimeError("Processing failed")

    for line in result.stdout.splitlines():

        if line.startswith("Runtime:"):

            runtime = float(
                line.split(":")[1].strip().split()[0]
            )

            return runtime, wall_time

    raise RuntimeError("Runtime not found")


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

    print("===== SEQUENTIAL BENCHMARK =====")

    for algorithm in ALGORITHMS:

        print(f"\nAlgorithm: {algorithm}")

        for width, height in SIZES:

            runtimes = []
            wall_times = []

            for repetition in range(1, REPETITIONS + 1):

                runtime, wall_time = run_benchmark(
                    algorithm,
                    width,
                    height
                )

                runtimes.append(runtime)
                wall_times.append(wall_time)

                raw_records.append({
                    "algorithm": algorithm,
                    "version": "seq",
                    "width": width,
                    "height": height,
                    "pixels": width * height,
                    "threads": 1,
                    "repetition": repetition,
                    "runtime_ms": runtime,
                    "wall_time_ms": wall_time
                })

                print(
                    f"{width}x{height} | "
                    f"Run {repetition}/{REPETITIONS} | "
                    f"Runtime: {runtime:.4f} ms",
                    flush=True
                )

            summary = {
                "algorithm": algorithm,
                "version": "seq",
                "width": width,
                "height": height,
                "pixels": width * height,
                "threads": 1,
                "repetitions": REPETITIONS,
                "mean_ms": statistics.mean(runtimes),
                "median_ms": statistics.median(runtimes),
                "min_ms": min(runtimes),
                "max_ms": max(runtimes),
                "stddev_ms": statistics.stdev(runtimes),
                "median_wall_ms": statistics.median(wall_times)
            }

            summary_records.append(summary)

            print(
                f"Median: {summary['median_ms']:.4f} ms"
            )

            save_csv(
                REPORT / "sequential_raw.csv",
                raw_records
            )

            save_csv(
                REPORT / "sequential_summary.csv",
                summary_records
            )

    print("\n===== BENCHMARK SUMMARY =====")

    for record in summary_records:

        print(
            f"{record['algorithm']:12} | "
            f"{record['width']}x{record['height']} | "
            f"Median: {record['median_ms']:.4f} ms"
        )

    print(f"\nTotal executions: {len(raw_records)}")
    print(f"Configurations: {len(summary_records)}")
    print("Sequential benchmark: PASS")


if __name__ == "__main__":
    main()
