import contextlib
import io
import os
import tempfile
import uuid
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from flask import Flask, render_template, request, send_from_directory
from matplotlib import pyplot as plt
from werkzeug.utils import secure_filename

import foreimg
import image_analysis


BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "web_results"
RESULT_DIR.mkdir(exist_ok=True)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg"}
MAX_UPLOAD_SIZE = 16 * 1024 * 1024

ANALYSES = {
    "exif": ("EXIF metadata", "exif"),
    "histogram": ("Histogram analysis", "histogram"),
    "hash": ("Pixel-wise SHA-256 hash", "hash"),
    "jpeg_ghost": ("JPEG Ghost", "jpeg_ghost"),
    "noise": ("Noise inconsistencies", "noise1"),
    "median_noise": ("Median-filter noise residue", "noise2"),
    "ela": ("Error Level Analysis", "ela"),
    "cfa": ("CFA/demosaicing artifacts", "cfa"),
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE


def allowed_image(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def run_analysis(image_path, analysis, quality, block_size):
    output = io.StringIO()
    result_name = f"{uuid.uuid4().hex}.png"
    result_path = RESULT_DIR / result_name

    with contextlib.redirect_stdout(output):
        if analysis == "exif":
            foreimg.exif_check(str(image_path))
        elif analysis == "hash":
            print(f"Pixel-wise hash: {image_analysis.generate_pixel_hash(image_path)}")
        else:
            original_show = plt.show
            plt.show = lambda: plt.savefig(result_path, bbox_inches="tight")
            try:
                if analysis == "histogram":
                    histogram_text, histogram = image_analysis.analyze_histogram(
                        image_path
                    )
                    print(histogram_text)
                    plt.figure(figsize=(10, 4.5))
                    plt.bar(
                        np.arange(256), histogram, width=1, color="#78914a"
                    )
                    plt.title("Grayscale histogram")
                    plt.xlabel("Pixel intensity")
                    plt.ylabel("Pixel count")
                    plt.xlim(0, 255)
                    plt.tight_layout()
                    plt.show()
                elif analysis == "jpeg_ghost":
                    foreimg.jpeg_ghost(str(image_path), quality)
                elif analysis == "noise1":
                    foreimg.noise_inconsistencies(str(image_path), block_size)
                elif analysis == "noise2":
                    foreimg.median_noise_inconsistencies(str(image_path), block_size)
                elif analysis == "ela":
                    foreimg.ela(str(image_path), quality, block_size)
                elif analysis == "cfa":
                    foreimg.cfa_tamper_detection(str(image_path))
            finally:
                plt.show = original_show
                plt.close("all")

    return output.getvalue().strip(), result_name if result_path.exists() else None


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result = None
    if request.method == "POST":
        upload = request.files.get("image")
        analysis = request.form.get("analysis", "exif")
        if not upload or not upload.filename:
            error = "Choose a JPEG image to analyze."
        elif not allowed_image(upload.filename):
            error = "Only .jpg and .jpeg files are supported."
        elif analysis not in ANALYSES:
            error = "Choose a valid analysis method."
        else:
            quality = request.form.get("quality", type=int)
            block_size = request.form.get("block_size", type=int)
            filename = secure_filename(upload.filename)
            with tempfile.TemporaryDirectory() as temp_dir:
                image_path = Path(temp_dir) / filename
                upload.save(image_path)
                try:
                    text, result_image = run_analysis(
                        image_path, analysis, quality, block_size
                    )
                    result = {
                        "name": ANALYSES[analysis][0],
                        "text": text or "Analysis completed.",
                        "image": result_image,
                    }
                except (OSError, TypeError, ValueError, RuntimeError) as exc:
                    error = f"Analysis failed: {exc}"

    return render_template("index.html", analyses=ANALYSES, error=error, result=result)


@app.route("/results/<path:filename>")
def results(filename):
    return send_from_directory(RESULT_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True)
