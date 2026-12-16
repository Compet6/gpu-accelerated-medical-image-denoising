
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

REPORT = ROOT / "results" / "benchmarks"
PLOTS = ROOT / "results" / "plots"

ORIGINAL = ROOT / "data" / "original"
NOISY = ROOT / "data" / "noisy"

VALIDATION = (
    ROOT / "results" / "images" / "validation"
)

ALGORITHMS = ["bilateral", "anisotropic"]

NAMES = {
    "bilateral": "Bilateral Filter",
    "anisotropic": "Anisotropic Diffusion"
}

SIZES = [
    (181, 217),
    (512, 512),
    (1024, 1024),
    (2048, 2048)
]

SIZE_LABELS = [
    f"{w}x{h}" for w, h in SIZES
]

THREADS = [1, 2, 4, 6, 8, 12]

NOISE_LEVELS = [10, 20, 30]

GENERATED = []


plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25
})


def load_csv(filename):

    with open(
        REPORT / filename,
        newline="",
        encoding="utf-8"
    ) as file:

        return list(csv.DictReader(file))


def save_plot(fig, filename):

    destination = PLOTS / filename

    fig.tight_layout()

    fig.savefig(
        destination,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    GENERATED.append(filename)

    print(f"Saved: {filename}")


def select_algorithm(records, algorithm):

    return [
        row for row in records
        if row["algorithm"] == algorithm
    ]


def select_size(records, width, height):

    return [
        row for row in records
        if int(row["width"]) == width
        and int(row["height"]) == height
    ]


def ordered_performance(records, algorithm):

    selected = select_algorithm(
        records, algorithm
    )

    return [
        select_size(selected, width, height)[0]
        for width, height in SIZES
    ]


def values(records, key):

    return [
        float(row[key])
        for row in records
    ]


def line_plot(
    x,
    series,
    title,
    xlabel,
    ylabel,
    filename,
    logarithmic=False,
    ideal=None
):

    fig, ax = plt.subplots()

    for label, data in series.items():

        ax.plot(
            x,
            data,
            marker="o",
            linewidth=2,
            label=label
        )

    if ideal is not None:

        ax.plot(
            x,
            ideal,
            linestyle="--",
            color="gray",
            label="Ideal"
        )

    if logarithmic:
        ax.set_yscale("log")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.set_xticks(x)

    ax.legend()

    save_plot(fig, filename)


def plot_performance(records):

    for algorithm in ALGORITHMS:

        rows = ordered_performance(
            records, algorithm
        )

        # Runtime comparison
        line_plot(
            SIZE_LABELS,
            {
                "Sequential": values(
                    rows, "sequential_ms"
                ),
                "OpenMP": values(
                    rows, "openmp_ms"
                ),
                "CUDA": values(
                    rows, "cuda_ms"
                )
            },
            f"{NAMES[algorithm]} - Runtime",
            "Image Resolution",
            "Runtime (ms, log scale)",
            f"runtime_{algorithm}.png",
            logarithmic=True
        )

        # Speedup comparison
        line_plot(
            SIZE_LABELS,
            {
                "OpenMP Internal": values(
                    rows, "openmp_speedup"
                ),
                "CUDA Internal": values(
                    rows, "cuda_speedup"
                ),
                "OpenMP End-to-End": values(
                    rows, "openmp_wall_speedup"
                ),
                "CUDA End-to-End": values(
                    rows, "cuda_wall_speedup"
                )
            },
            f"{NAMES[algorithm]} - Speedup",
            "Image Resolution",
            "Speedup (log scale)",
            f"speedup_{algorithm}.png",
            logarithmic=True
        )


def plot_strong_scaling(records):

    for algorithm in ALGORITHMS:

        selected = select_algorithm(
            records, algorithm
        )

        speedup_series = {}
        efficiency_series = {}

        for width, height in SIZES:

            rows = select_size(
                selected, width, height
            )

            rows.sort(
                key=lambda row: int(row["threads"])
            )

            label = f"{width}x{height}"

            speedup_series[label] = values(
                rows, "speedup"
            )

            efficiency_series[label] = values(
                rows, "efficiency_percent"
            )

        line_plot(
            THREADS,
            speedup_series,
            f"{NAMES[algorithm]} - Strong Scaling",
            "OpenMP Threads",
            "Speedup",
            f"strong_scaling_{algorithm}.png",
            ideal=THREADS
        )

        line_plot(
            THREADS,
            efficiency_series,
            f"{NAMES[algorithm]} - Parallel Efficiency",
            "OpenMP Threads",
            "Efficiency (%)",
            f"efficiency_{algorithm}.png",
            ideal=[100] * len(THREADS)
        )


def plot_weak_scaling(records):

    series = {}

    for algorithm in ALGORITHMS:

        rows = select_algorithm(
            records, algorithm
        )

        rows.sort(
            key=lambda row: int(row["threads"])
        )

        series[NAMES[algorithm]] = values(
            rows, "weak_efficiency_percent"
        )

    line_plot(
        THREADS,
        series,
        "OpenMP Weak Scaling Efficiency",
        "OpenMP Threads",
        "Weak Scaling Efficiency (%)",
        "weak_scaling.png",
        ideal=[100] * len(THREADS)
    )


def plot_quality(records):

    metrics = {
        "mean_psnr": (
            "PSNR Comparison",
            "PSNR (dB)",
            "quality_psnr.png"
        ),

        "mean_ssim": (
            "SSIM Comparison",
            "SSIM",
            "quality_ssim.png"
        ),

        "mean_mse": (
            "Mean Squared Error Comparison",
            "MSE",
            "quality_mse.png"
        ),

        "mean_edge_f1": (
            "Edge Detection F1 Score",
            "F1 Score",
            "quality_edge_f1.png"
        )
    }

    groups = {
        "none": "Noisy Image",
        "bilateral": "Bilateral Filter",
        "anisotropic": "Anisotropic Diffusion"
    }

    x = np.arange(len(NOISE_LEVELS))
    bar_width = 0.25

    for metric, config in metrics.items():

        title, ylabel, filename = config

        fig, ax = plt.subplots()

        for index, (algorithm, label) in enumerate(
            groups.items()
        ):

            rows = select_algorithm(
                records, algorithm
            )

            rows.sort(
                key=lambda row: int(row["sigma"])
            )

            bars = ax.bar(
                x + (index - 1) * bar_width,
                values(rows, metric),
                width=bar_width,
                label=label
            )

            ax.bar_label(
                bars,
                fmt="%.2f",
                fontsize=8,
                padding=3
            )

        ax.set_title(title)
        ax.set_xlabel("Gaussian Noise Sigma")
        ax.set_ylabel(ylabel)

        ax.set_xticks(
            x,
            NOISE_LEVELS
        )

        if metric in ["mean_ssim", "mean_edge_f1"]:
            ax.set_ylim(0, 1.1)
        else:
            ax.set_ylim(
                0, ax.get_ylim()[1] * 1.12
            )

        ax.legend()
        ax.grid(axis="x", visible=False)

        save_plot(fig, filename)


def plot_shared_memory(records):

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    x = np.arange(len(SIZES))

    bar_width = 0.25

    for index, block_size in enumerate([8, 16, 32]):

        improvements = []

        for width, height in SIZES:

            rows = select_size(
                records, width, height
            )

            row = next(
                row for row in rows
                if int(row["block_size"]) == block_size
            )

            improvements.append(
                float(
                    row["kernel_improvement_percent"]
                )
            )

        bars = ax.bar(
            x + (index - 1) * bar_width,
            improvements,
            width=bar_width,
            label=f"{block_size}x{block_size}"
        )

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            fontsize=9,
            padding=3
        )

    ax.axhline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_title(
        "Shared Memory vs Global Memory - Kernel Improvement"
    )

    ax.set_xlabel("Image Resolution")
    ax.set_ylabel("Kernel Time Reduction (%)")

    ax.set_xticks(x, SIZE_LABELS)

    ax.margins(y=0.15)
    ax.legend()

    save_plot(
        fig,
        "shared_memory_comparison.png"
    )


def plot_transfers(records):

    series = {}

    for algorithm in ALGORITHMS:

        rows = ordered_performance(
            records, algorithm
        )

        series[NAMES[algorithm]] = values(
            rows, "cuda_transfer_percent"
        )

    line_plot(
        SIZE_LABELS,
        series,
        "CUDA Memory Transfer Overhead",
        "Image Resolution",
        "Percentage of Internal Runtime (%)",
        "cuda_transfers.png"
    )


def plot_throughput(records):

    series = {}

    for algorithm in ALGORITHMS:

        rows = ordered_performance(
            records, algorithm
        )

        for label, key in [
            ("SEQ", "sequential_throughput_mpps"),
            ("OMP", "openmp_throughput_mpps"),
            ("CUDA", "cuda_throughput_mpps")
        ]:

            series[
                f"{NAMES[algorithm]} - {label}"
            ] = values(rows, key)

    line_plot(
        SIZE_LABELS,
        series,
        "Image Processing Throughput",
        "Image Resolution",
        "Megapixels per Second (log scale)",
        "throughput.png",
        logarithmic=True
    )


def load_image(path):

    with Image.open(path) as image:
        return np.array(image.convert("L"))


def plot_medical_images():

    slice_number = 90

    original = load_image(
        ORIGINAL / f"slice_{slice_number}.pgm"
    )

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(13, 10)
    )

    titles = [
        "Original",
        "Noisy",
        "Bilateral Filter",
        "Anisotropic Diffusion"
    ]

    for row_index, sigma in enumerate(NOISE_LEVELS):

        noisy = load_image(
            NOISY /
            f"slice_{slice_number}_sigma{sigma}.pgm"
        )

        bilateral = load_image(
            VALIDATION /
            f"bilateral_seq_{slice_number}_sigma{sigma}.pgm"
        )

        anisotropic = load_image(
            VALIDATION /
            f"anisotropic_seq_{slice_number}_sigma{sigma}.pgm"
        )

        images = [
            original,
            noisy,
            bilateral,
            anisotropic
        ]

        for column, image in enumerate(images):

            ax = axes[row_index, column]

            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255
            )

            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)

            if row_index == 0:
                ax.set_title(titles[column])

            if column == 0:
                ax.set_ylabel(
                    f"Sigma = {sigma}",
                    fontsize=12
                )

    fig.suptitle(
        "Medical Image Denoising Comparison - Slice 90",
        fontsize=16
    )

    save_plot(
        fig,
        "medical_image_comparison.png"
    )


def main():

    PLOTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("===== GENERATING FINAL PLOTS =====")

    performance = load_csv(
        "final_performance.csv"
    )

    quality = load_csv(
        "final_quality.csv"
    )

    openmp = load_csv(
        "openmp_summary.csv"
    )

    weak = load_csv(
        "weak_scaling_summary.csv"
    )

    shared = load_csv(
        "final_shared_memory.csv"
    )

    plot_performance(performance)

    plot_strong_scaling(openmp)

    plot_weak_scaling(weak)

    plot_quality(quality)

    plot_shared_memory(shared)

    plot_transfers(performance)

    plot_throughput(performance)

    plot_medical_images()

    print("\n===== PLOT GENERATION SUMMARY =====")

    print(f"Generated plots: {len(GENERATED)}")

    print(f"Output directory: {PLOTS}")

    if len(GENERATED) != 17:
        raise RuntimeError(
            "Unexpected number of generated plots"
        )

    print("Plot generation: PASS")


if __name__ == "__main__":
    main()
