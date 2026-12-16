
import os
import csv
import subprocess
import statistics
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

BUILD = ROOT / "build"

SOURCE = (
    ROOT / "data" / "noisy" /
    "slice_90_sigma20.pgm"
)

DATA = (
    ROOT / "data" / "noisy" / "weak_scaling"
)

OUTPUT = (
    ROOT / "results" / "images" / "weak_scaling"
)

REPORT = ROOT / "results" / "benchmarks"

ALGORITHMS = ["bilateral", "anisotropic"]

THREADS = [1, 2, 4, 6, 8, 12]

REPETITIONS = 3


def load_image(path):

    with Image.open(path) as image:
        return np.array(image.convert("L"))


def prepare_images():

    original = load_image(SOURCE)

    height, width = original.shape

    for threads in THREADS:

        target_width = width * threads

        extended = np.pad(
            original,
            (
                (0, 0),
                (0, target_width - width)
            ),
            mode="reflect"
        )

        destination = DATA / f"image_t{threads}.pgm"

        Image.fromarray(extended).save(destination)

        print(
            f"Threads: {threads:2} | "
            f"Image: {target_width}x{height} | "
            f"Pixels: {extended.size:,}"
        )


def run_program(
    algorithm, version, threads, destination
):

    executable = BUILD / f"{algorithm}_{version}.exe"

    source = DATA / f"image_t{threads}.pgm"

    env = os.environ.copy()

    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_DYNAMIC"] = "FALSE"

    result = subprocess.run(
        [
            str(executable),
            str(source),
            str(destination)
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True
    )

    if "Processing: PASS" not in result.stdout:
        raise RuntimeError("Processing failed")

    if version == "omp":

        reported = [
            int(line.split(":")[1].strip())
            for line in result.stdout.splitlines()
            if line.startswith("Max threads:")
        ]

        if reported != [threads]:
            raise RuntimeError(
                "Thread configuration mismatch"
            )

    for line in result.stdout.splitlines():

        if line.startswith("Runtime:"):

            return float(
                line.split(":")[1].strip().split()[0]
            )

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

    DATA.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    print("===== WEAK SCALING DATASET =====")

    prepare_images()

    raw_records = []
    summary_records = []

    print("\n===== WEAK SCALING BENCHMARK =====")

    for algorithm in ALGORITHMS:

        print(f"\nAlgorithm: {algorithm}")

        baseline = None

        for threads in THREADS:

            reference_path = OUTPUT / (
                f"{algorithm}_seq_t{threads}.pgm"
            )

            destination = OUTPUT / (
                f"{algorithm}_omp_t{threads}.pgm"
            )

            # Generate sequential reference
            run_program(
                algorithm,
                "seq",
                threads,
                reference_path
            )

            reference = load_image(reference_path)

            height, width = reference.shape

            runtimes = []

            for repetition in range(
                1, REPETITIONS + 1
            ):

                runtime = run_program(
                    algorithm,
                    "omp",
                    threads,
                    destination
                )

                processed = load_image(destination)

                if not np.array_equal(
                    reference, processed
                ):
                    raise RuntimeError(
                        "Validation failed"
                    )

                runtimes.append(runtime)

                raw_records.append({
                    "algorithm": algorithm,
                    "threads": threads,
                    "width": width,
                    "height": height,
                    "pixels": width * height,
                    "pixels_per_thread":
                        width * height / threads,
                    "repetition": repetition,
                    "runtime_ms": runtime,
                    "validation": "PASS"
                })

                print(
                    f"Threads: {threads:2} | "
                    f"Run {repetition}/{REPETITIONS} | "
                    f"Runtime: {runtime:.4f} ms",
                    flush=True
                )

            median = statistics.median(runtimes)

            if threads == 1:
                baseline = median

            efficiency = baseline / median * 100

            summary_records.append({
                "algorithm": algorithm,
                "threads": threads,
                "width": width,
                "height": height,
                "pixels": width * height,
                "pixels_per_thread":
                    width * height / threads,
                "repetitions": REPETITIONS,
                "mean_ms": statistics.mean(runtimes),
                "median_ms": median,
                "stddev_ms":
                    statistics.stdev(runtimes),
                "baseline_ms": baseline,
                "weak_efficiency_percent": efficiency,
                "validation": "PASS"
            })

            print(
                f"Median: {median:.4f} ms | "
                f"Weak efficiency: {efficiency:.2f}%"
            )

            save_csv(
                REPORT / "weak_scaling_raw.csv",
                raw_records
            )

            save_csv(
                REPORT / "weak_scaling_summary.csv",
                summary_records
            )

    print("\n===== WEAK SCALING SUMMARY =====")

    for row in summary_records:

        print(
            f"{row['algorithm']:12} | "
            f"Threads: {row['threads']:2} | "
            f"Median: {row['median_ms']:.4f} ms | "
            f"Efficiency: "
            f"{row['weak_efficiency_percent']:.2f}%"
        )

    print(f"\nMeasured executions: {len(raw_records)}")
    print(f"Configurations: {len(summary_records)}")
    print("Weak scaling benchmark: PASS")


if __name__ == "__main__":
    main()
