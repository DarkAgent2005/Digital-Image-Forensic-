import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


def generate_pixel_hash(image_path: str | Path) -> str:
    """Return a SHA-256 hash of the decoded image pixels."""
    with Image.open(image_path) as image:
        pixel_data = np.asarray(image)
    return hashlib.sha256(pixel_data.tobytes()).hexdigest()


def analyze_histogram(image_path: str | Path) -> tuple[str, np.ndarray]:
    """Return Aditya's grayscale histogram summary and the histogram values."""
    with Image.open(image_path) as image:
        grayscale_data = np.asarray(image.convert("L"))

    histogram, _ = np.histogram(grayscale_data, bins=256, range=(0, 256))
    summary = (
        "Histogram analysis:\n"
        f"Max value: {np.max(histogram)}\n"
        f"Min value: {np.min(histogram)}\n"
        f"Mean value: {np.mean(histogram):.2f}"
    )
    return summary, histogram
