
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data" / "noisy" /
    "slice_90_sigma20.pgm"
)

OUTPUT = (
    ROOT / "data" / "noisy" / "benchmarks"
)

SIZES = [
    (181, 217),
    (512, 512),
    (1024, 1024),
    (2048, 2048)
]


def save_pgm(path, image):

    height, width = image.shape

    with open(path, "wb") as file:

        header = f"P5\n{width} {height}\n255\n"

        file.write(header.encode("ascii"))
        file.write(image.tobytes())


def generate_image(source, width, height):

    original_height, original_width = source.shape

    extra_height = max(0, height - original_height)
    extra_width = max(0, width - original_width)

    extended = np.pad(
        source,
        (
            (0, extra_height),
            (0, extra_width)
        ),
        mode="reflect"
    )

    return extended[:height, :width].copy()


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    source = np.array(
        Image.open(SOURCE).convert("L"),
        dtype=np.uint8
    )

    print("===== BENCHMARK DATASET =====")

    for width, height in SIZES:

        image = generate_image(
            source,
            width,
            height
        )

        filename = f"image_{width}x{height}.pgm"

        destination = OUTPUT / filename

        save_pgm(destination, image)

        assert image.shape == (height, width)

        print(
            f"Image: {width}x{height} | "
            f"Pixels: {image.size:,} | "
            f"Saved: {filename}"
        )

    print("\nTotal benchmark images:", len(SIZES))
    print("Benchmark preparation: PASS")


if __name__ == "__main__":
    main()
