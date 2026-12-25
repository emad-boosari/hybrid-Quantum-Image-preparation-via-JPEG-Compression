"""Block-major JPEG-inspired compression, without quantization or level shift."""
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ORDER = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
])


def dct8_matrix():
    """Orthonormal DCT-II matrix shared by classical and quantum transforms."""
    i = np.arange(8)
    matrix = 0.5 * np.cos(np.pi * i[:, None] * (2*i + 1) / 16)
    matrix[0] = 1 / np.sqrt(8)
    return matrix


def grayscale(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            return np.array(source.convert("L"))
    if isinstance(image, Image.Image):
        return np.array(image.convert("L"))
    a = np.asarray(image)
    if a.dtype.kind not in "iuf" or not a.size or not np.all((0 <= a) & (a <= 255)):
        raise ValueError("Expected nonempty pixels in [0, 255]")
    a = np.rint(a).astype(np.uint8)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        return np.array(Image.fromarray(a).convert("L"))
    if a.ndim != 2:
        raise ValueError("Expected grayscale, RGB or RGBA")
    return a


def blocks(image):
    h, w = image.shape
    padded = np.pad(image, ((0, -h % 8), (0, -w % 8)), mode="edge")
    return padded.reshape((h+7)//8, 8, -1, 8).swapaxes(1, 2).reshape(-1, 8, 8).astype(float)


def pixels(values, shape):
    h, w = shape
    rows, cols = (h+7)//8, (w+7)//8
    a = values.reshape(-1, 8, 8)[:rows*cols]
    a = a.reshape(rows, cols, 8, 8).swapaxes(1, 2).reshape(rows*8, cols*8)
    return np.clip(np.rint(a[:h, :w]), 0, 255).astype(np.uint8)


def transform(data):
    d = dct8_matrix()
    return (d @ data @ d.T).reshape(-1, 64)[:, ORDER]


def reconstruct(coefficients):
    d = dct8_matrix()
    full = np.zeros((len(coefficients), 64))
    full[:, ORDER[:coefficients.shape[1]]] = coefficients
    return d.T @ full.reshape(-1, 8, 8) @ d


def jpeg_baseline(image):
    with BytesIO() as buf:
        Image.fromarray(image).save(buf, "JPEG", quality=50)
        buf.seek(0)
        with Image.open(buf) as source:
            return np.array(source)
