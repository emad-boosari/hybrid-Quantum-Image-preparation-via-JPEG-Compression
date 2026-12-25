"""Run v6 classical comparisons and analytical resource estimates."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from jqpie import JQPIE
from jqpie.analysis import estimate, reductions
from jqpie.classical import blocks, grayscale, jpeg_baseline, transform
from jqpie.metrics import psnr, ssim


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(root, out):
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in
                   {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"})
    if not paths:
        raise ValueError(f"No images found under {root}")
    out.mkdir(exist_ok=True, parents=True)
    rows, distributions = [], []
    for path in paths:
        name = path.relative_to(root).as_posix()
        a = grayscale(path)
        jpeg = jpeg_baseline(a)
        jp, js = psnr(a, jpeg), ssim(a, jpeg)
        # Pillow exposes the QF50 luminance table in row-major order.
        from io import BytesIO
        from jqpie.classical import ORDER
        with BytesIO() as buf:
            Image.fromarray(a).save(buf, "JPEG", quality=50)
            buf.seek(0)
            with Image.open(buf) as encoded:
                table = np.array(encoded.quantization[0])[ORDER]
        quantized = np.rint(transform(blocks(a)-128) / table)
        freq = np.mean(quantized != 0, axis=0)
        distributions.append(dict(file=name, **{f"k{i}": v for i, v in enumerate(freq)}))
        for r in range(2, 6):
            x = JQPIE(a, r)
            dp, ds = x.psnr-jp, x.ssim-js
            rows.append(dict(file=name, category=path.parent.name, **x.summary(),
                             jpeg_psnr=jp, jpeg_ssim=js, delta_psnr=dp,
                             delta_ssim=ds, within_tolerance=dp >= -0.5 and ds >= -0.01))
    save(out/"images.csv", rows)
    save(out/"nonzero_frequency.csv", distributions)
    summary = []
    for r in range(2, 6):
        group = [row for row in rows if row["r"] == r]
        valid = [row["delta_psnr"] for row in group if np.isfinite(row["delta_psnr"])]
        means = {k: np.mean([row[k] for row in group]) for k in
                 ("fidelity", "trace_distance", "delta_ssim", "within_tolerance")}
        summary.append(dict(r=r, images=len(group), finite_psnr=len(valid),
                            delta_psnr=np.mean(valid) if valid else np.nan, **means))
        print(summary[-1])
    save(out/"summary.csv", summary)
    save(out/"model.csv", [dict(n=n, r=r, **estimate(n, r)) for n in range(6, 25)
                           for r in (None, 2, 3, 4, 5)])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, key, label in zip(axes, ["fidelity", "delta_psnr", "delta_ssim"],
                              ["Mean fidelity", "Mean ΔPSNR (dB)", "Mean ΔSSIM"]):
        ax.plot(range(2, 6), [row[key] for row in summary], "o-")
        ax.set(xlabel="r", ylabel=label, xticks=range(2, 6))
    fig.suptitle(f"JQPIE vs JPEG QF 50 • {len(paths)} images")
    fig.savefig(out/"quality.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots()
    for r in range(2, 6):
        ns = range(8, 25)
        ax.plot(ns, [reductions(n, r)["cx"] for n in ns], label=f"r={r}")
    ax.set(xlabel="Image register qubits", ylabel="Estimated CNOT reduction (%)")
    ax.legend()
    fig.savefig(out/"resources.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/v6"))
    args = parser.parse_args()
    run(args.data, args.out)
