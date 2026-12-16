
import os
import csv
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
    mean_squared_error
)

from skimage.feature import canny


ROOT = Path(__file__).resolve().parents[1]

BUILD = ROOT / "build"
ORIGINAL = ROOT / "data" / "original"
NOISY = ROOT / "data" / "noisy"

OUTPUT = ROOT / "results" / "images" / "validation"
REPORT = ROOT / "results" / "benchmarks"

SLICES = [70, 90, 110]
NOISE_LEVELS = [10, 20, 30]

ALGORITHMS = ["bilateral", "anisotropic"]
VERSIONS = ["seq", "omp", "cuda"]


def load_image(path):
    return np.array(Image.open(path).convert("L"))


def edge_f1(reference, processed):

    reference_edges = canny(
        reference.astype(float) / 255.0,
        sigma=1.0,
        low_threshold=0.1,
        high_threshold=0.2
    )

    processed_edges = canny(
        processed.astype(float) / 255.0,
        sigma=1.0,
        low_threshold=0.1,
        high_threshold=0.2
    )

    tp = np.count_nonzero(
        reference_edges & processed_edges
    )

    fp = np.count_nonzero(
        ~reference_edges & processed_edges
    )

    fn = np.count_nonzero(
        reference_edges & ~processed_edges
    )

    denominator = 2 * tp + fp + fn

    if denominator == 0:
        return 1.0

    return 2 * tp / denominator


def quality_metrics(reference, processed):

    return {
        "psnr": peak_signal_noise_ratio(
            reference,
            processed,
            data_range=255
        ),

        "ssim": structural_similarity(
            reference,
            processed,
            data_range=255
        ),

        "mse": mean_squared_error(
            reference,
            processed
        ),

        "edge_f1": edge_f1(
            reference,
            processed
        )
    }


def run_program(algorithm, version, source, destination):

    executable = BUILD / f"{algorithm}_{version}.exe"

    command = [
        str(executable),
        str(source),
        str(destination)
    ]

    if version == "cuda":
        command.append("16")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "6"
    env["OMP_DYNAMIC"] = "FALSE"

    subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True
    )


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    records = []

    passed = 0
    failed = 0
    executions = 0

    for index in SLICES:

        original = load_image(
            ORIGINAL / f"slice_{index}.pgm"
        )

        for sigma in NOISE_LEVELS:

            source = NOISY / f"slice_{index}_sigma{sigma}.pgm"

            noisy = load_image(source)

            records.append({
                "slice": index,
                "sigma": sigma,
                "algorithm": "none",
                "version": "noisy",
                **quality_metrics(original, noisy),
                "max_difference": "",
                "different_pixels": "",
                "validation": "BASELINE"
            })

            for algorithm in ALGORITHMS:

                sequential = None

                for version in VERSIONS:

                    destination = OUTPUT / (
                        f"{algorithm}_{version}_"
                        f"{index}_sigma{sigma}.pgm"
                    )

                    run_program(
                        algorithm,
                        version,
                        source,
                        destination
                    )

                    executions += 1

                    processed = load_image(destination)

                    if processed.shape != original.shape:
                        raise ValueError("Image shape mismatch")

                    if version == "seq":

                        sequential = processed

                        max_difference = 0
                        different_pixels = 0
                        validation = "REFERENCE"

                    else:

                        difference = np.abs(
                            sequential.astype(int) -
                            processed.astype(int)
                        )

                        max_difference = int(
                            difference.max()
                        )

                        different_pixels = int(
                            np.count_nonzero(difference)
                        )

                        tolerance = (
                            0 if version == "omp" else 1
                        )

                        if max_difference <= tolerance:
                            validation = "PASS"
                            passed += 1
                        else:
                            validation = "FAIL"
                            failed += 1

                    metrics = quality_metrics(
                        original,
                        processed
                    )

                    records.append({
                        "slice": index,
                        "sigma": sigma,
                        "algorithm": algorithm,
                        "version": version,
                        **metrics,
                        "max_difference": max_difference,
                        "different_pixels": different_pixels,
                        "validation": validation
                    })

                    print(
                        f"Slice={index} "
                        f"Sigma={sigma} "
                        f"{algorithm}/{version} "
                        f"PSNR={metrics['psnr']:.4f} "
                        f"SSIM={metrics['ssim']:.4f} "
                        f"Validation={validation}"
                    )

    csv_path = REPORT / "quality_validation.csv"

    with open(
        csv_path,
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

    print("\n===== VALIDATION SUMMARY =====")
    print(f"Total executions: {executions}")
    print(f"Parallel comparisons: {passed + failed}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"CSV records: {len(records)}")

    print(f"Report: {csv_path}")

    if failed == 0:
        print("Overall validation: PASS")
    else:
        print("Overall validation: FAIL")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
