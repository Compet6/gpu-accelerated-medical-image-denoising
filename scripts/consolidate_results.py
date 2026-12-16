
import csv
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results" / "benchmarks"

ALGORITHMS = ["bilateral", "anisotropic"]

NOISE_LEVELS = [10, 20, 30]

SIZES = [
    (181, 217),
    (512, 512),
    (1024, 1024),
    (2048, 2048)
]


def load_csv(filename):

    path = REPORT / filename

    with open(
        path,
        newline="",
        encoding="utf-8"
    ) as file:

        return list(csv.DictReader(file))


def save_csv(filename, records):

    path = REPORT / filename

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

    print(f"Saved: {filename}")


def select_rows(records, algorithm, width, height):

    return [
        row for row in records
        if row["algorithm"] == algorithm
        and int(row["width"]) == width
        and int(row["height"]) == height
    ]


def consolidate_performance():

    sequential = load_csv("sequential_summary.csv")
    openmp = load_csv("openmp_summary.csv")
    cuda = load_csv("cuda_summary.csv")

    records = []

    for algorithm in ALGORITHMS:

        for width, height in SIZES:

            seq = select_rows(
                sequential, algorithm, width, height
            )[0]

            omp = min(
                select_rows(
                    openmp, algorithm, width, height
                ),
                key=lambda row: float(row["median_ms"])
            )

            gpu = min(
                select_rows(
                    cuda, algorithm, width, height
                ),
                key=lambda row: float(row["median_ms"])
            )

            seq_time = float(seq["median_ms"])
            omp_time = float(omp["median_ms"])
            gpu_time = float(gpu["median_ms"])

            seq_wall = float(seq["median_wall_ms"])
            omp_wall = float(omp["median_wall_ms"])
            gpu_wall = float(gpu["median_wall_ms"])

            pixels = width * height

            records.append({
                "algorithm": algorithm,
                "width": width,
                "height": height,
                "pixels": pixels,

                "sequential_ms": seq_time,
                "openmp_ms": omp_time,
                "cuda_ms": gpu_time,

                "best_openmp_threads":
                    int(omp["threads"]),

                "best_cuda_block":
                    int(gpu["block_size"]),

                "openmp_speedup":
                    seq_time / omp_time,

                "cuda_speedup":
                    seq_time / gpu_time,

                "cuda_vs_openmp_speedup":
                    omp_time / gpu_time,

                "openmp_efficiency_percent":
                    float(omp["efficiency_percent"]),

                "cuda_kernel_ms":
                    float(gpu["median_kernel_ms"]),

                "cuda_h2d_ms":
                    float(gpu["median_h2d_ms"]),

                "cuda_d2h_ms":
                    float(gpu["median_d2h_ms"]),

                "cuda_transfer_percent":
                    float(gpu["transfer_percent"]),

                "sequential_wall_ms": seq_wall,
                "openmp_wall_ms": omp_wall,
                "cuda_wall_ms": gpu_wall,

                "openmp_wall_speedup":
                    seq_wall / omp_wall,

                "cuda_wall_speedup":
                    seq_wall / gpu_wall,

                "cuda_vs_openmp_wall_speedup":
                    omp_wall / gpu_wall,

                "sequential_throughput_mpps":
                    pixels / (seq_time * 1000),

                "openmp_throughput_mpps":
                    pixels / (omp_time * 1000),

                "cuda_throughput_mpps":
                    pixels / (gpu_time * 1000)
            })

    save_csv("final_performance.csv", records)

    return records


def consolidate_quality():

    quality = load_csv("quality_validation.csv")

    records = []

    metrics = [
        "psnr",
        "ssim",
        "mse",
        "edge_f1"
    ]

    for sigma in NOISE_LEVELS:

        groups = [
            ("none", "noisy"),
            ("bilateral", "seq"),
            ("anisotropic", "seq")
        ]

        for algorithm, version in groups:

            selected = [
                row for row in quality
                if int(row["sigma"]) == sigma
                and row["algorithm"] == algorithm
                and row["version"] == version
            ]

            if len(selected) != 3:
                raise RuntimeError(
                    "Unexpected number of quality records"
                )

            record = {
                "sigma": sigma,
                "algorithm": algorithm,
                "version": version,
                "samples": len(selected)
            }

            for metric in metrics:

                record[f"mean_{metric}"] = (
                    statistics.mean(
                        float(row[metric])
                        for row in selected
                    )
                )

            records.append(record)

    save_csv("final_quality.csv", records)

    return records


def consolidate_shared_memory():

    shared = load_csv(
        "shared_memory_summary.csv"
    )

    records = []

    for row in shared:

        records.append({
            "width": int(row["width"]),
            "height": int(row["height"]),
            "block_size": int(row["block_size"]),

            "shared_memory_bytes":
                int(row["shared_memory_bytes"]),

            "global_runtime_ms":
                float(row["global_runtime_ms"]),

            "shared_runtime_ms":
                float(row["shared_runtime_ms"]),

            "global_kernel_ms":
                float(row["global_kernel_ms"]),

            "shared_kernel_ms":
                float(row["shared_kernel_ms"]),

            "global_wall_ms":
                float(row["global_wall_ms"]),

            "shared_wall_ms":
                float(row["shared_wall_ms"]),

            "runtime_speedup":
                float(row["runtime_speedup"]),

            "kernel_speedup":
                float(row["kernel_speedup"]),

            "runtime_improvement_percent":
                float(
                    row["runtime_improvement_percent"]
                ),

            "kernel_improvement_percent":
                float(
                    row["kernel_improvement_percent"]
                ),

            "winner": row["winner"],
            "validation": row["validation"]
        })

    save_csv("final_shared_memory.csv", records)

    return records


def verify_experiment_counts():

    expected = {
        "quality_validation.csv": 63,
        "sequential_raw.csv": 24,
        "sequential_summary.csv": 8,
        "openmp_raw.csv": 144,
        "openmp_summary.csv": 48,
        "cuda_raw.csv": 72,
        "cuda_summary.csv": 24,
        "weak_scaling_raw.csv": 36,
        "weak_scaling_summary.csv": 12,
        "shared_memory_raw.csv": 144,
        "shared_memory_summary.csv": 12
    }

    print("===== VERIFYING EXPERIMENTS =====")

    for filename, count in expected.items():

        records = load_csv(filename)

        if len(records) != count:

            raise RuntimeError(
                f"{filename}: expected {count}, "
                f"found {len(records)}"
            )

        if any(
            row.get("validation") == "FAIL"
            for row in records
        ):
            raise RuntimeError(
                f"Failed validation in {filename}"
            )

        print(
            f"{filename}: {count} records | PASS"
        )


def main():

    verify_experiment_counts()

    print("\n===== CONSOLIDATING RESULTS =====")

    performance = consolidate_performance()
    quality = consolidate_quality()
    shared = consolidate_shared_memory()

    print("\n===== FINAL PERFORMANCE =====")

    for row in performance:

        print(
            f"{row['algorithm']:12} | "
            f"{row['width']}x{row['height']} | "
            f"SEQ: {row['sequential_ms']:.4f} ms | "
            f"OMP: {row['openmp_ms']:.4f} ms | "
            f"CUDA: {row['cuda_ms']:.4f} ms | "
            f"CUDA Speedup: "
            f"{row['cuda_speedup']:.2f}x | "
            f"Wall Speedup: "
            f"{row['cuda_wall_speedup']:.2f}x"
        )

    print("\n===== FINAL QUALITY =====")

    for row in quality:

        print(
            f"Sigma: {row['sigma']:2} | "
            f"{row['algorithm']:12} | "
            f"PSNR: {row['mean_psnr']:.4f} | "
            f"SSIM: {row['mean_ssim']:.4f} | "
            f"MSE: {row['mean_mse']:.4f} | "
            f"Edge F1: {row['mean_edge_f1']:.4f}"
        )

    print("\n===== CONSOLIDATION SUMMARY =====")

    print("Verified original CSV files: 11")
    print("Performance measurements: 420")
    print(f"Performance records: {len(performance)}")
    print(f"Quality records: {len(quality)}")
    print(f"Shared memory records: {len(shared)}")
    print("New consolidated CSV files: 3")
    print("Consolidation: PASS")


if __name__ == "__main__":
    main()
