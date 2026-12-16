
import gzip
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Project directories
ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_DIR = ROOT / "data" / "original"
NOISY_DIR = ROOT / "data" / "noisy"
PLOTS_DIR = ROOT / "results" / "plots"

DATASET = ORIGINAL_DIR / "t1_icbm_normal_1mm_pn0_rf0.rawb.gz"

# BrainWeb dimensions: Z, Y, X
SHAPE = (181, 217, 181)

SLICE_INDICES = [70, 90, 110]
NOISE_LEVELS = [10, 20, 30]

# Reproducible random noise
rng = np.random.default_rng(42)


def load_volume():
    with gzip.open(DATASET, "rb") as file:
        data = np.frombuffer(file.read(), dtype=np.uint8)

    expected_size = np.prod(SHAPE)

    if data.size != expected_size:
        raise ValueError(
            f"Expected {expected_size} bytes, "
            f"received {data.size}"
        )

    return data.reshape(SHAPE)


def save_pgm(path, image):
    height, width = image.shape

    with open(path, "wb") as file:
        header = f"P5\n{width} {height}\n255\n"
        file.write(header.encode("ascii"))
        file.write(image.tobytes())


def add_noise(image, sigma):
    noise = rng.normal(0, sigma, image.shape)

    noisy = image.astype(np.float32) + noise

    return np.clip(
        np.rint(noisy), 0, 255
    ).astype(np.uint8)


def main():
    NOISY_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    volume = load_volume()

    print(f"Volume shape: {volume.shape}")
    print(f"Total voxels: {volume.size}")

    for index in SLICE_INDICES:
        original = volume[index]

        save_pgm(
            ORIGINAL_DIR / f"slice_{index}.pgm",
            original
        )

        print(f"Original slice {index}: saved")

        images = [original]
        titles = ["Original"]

        for sigma in NOISE_LEVELS:
            noisy = add_noise(original, sigma)

            save_pgm(
                NOISY_DIR / f"slice_{index}_sigma{sigma}.pgm",
                noisy
            )

            images.append(noisy)
            titles.append(f"Noise sigma={sigma}")

            print(f"Slice {index}, sigma={sigma}: saved")

        if index == 90:
            fig, axes = plt.subplots(1, 4, figsize=(14, 4))

            for ax, image, title in zip(axes, images, titles):
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
                ax.set_title(title)
                ax.axis("off")

            plt.tight_layout()

            plt.savefig(
                PLOTS_DIR / "dataset_preview.png",
                dpi=150
            )

            plt.close(fig)

    print("Dataset preparation: PASS")


if __name__ == "__main__":
    main()
