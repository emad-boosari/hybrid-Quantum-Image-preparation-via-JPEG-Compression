"""Rebuild manuscript Figures 2, 3, 6 and 7 from the numerical reference."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from benchmark import LEVELS, save
from reproduce import REFERENCE, read, validate

COLORS = ("#994822", "#00738c", "#774caa", "#277d48")
MARKERS = "os^D"
GROUPS = ("misc", "aerials", "textures", "Kodak")
SAMPLES = ("misc/4.2.03.tiff", "misc/5.3.01.tiff", "textures/1.4.05.tiff",
           "aerials/2.1.11.tiff", "Kodak/kodim01.png", "misc/4.2.07.tiff",
           "misc/4.2.05.tiff", "textures/1.4.01.tiff", "aerials/2.2.08.tiff",
           "Kodak/kodim15.png")


def manual_histogram(root, names, table):
    """Notebook S=1 transform, pooled by counts before normalization."""
    from jqpie.classical import ORDER, blocks, dct8_matrix, grayscale

    matrix = dct8_matrix().astype(np.float32)
    q = np.asarray(table, dtype=np.float32).reshape(8, 8)
    counts = np.zeros(64, dtype=np.int64)
    for name in names:
        image = grayscale(root/name)
        h, w = image.shape
        padded = np.pad(image, ((0, -h % 8), (0, -w % 8)), mode="reflect")
        data = blocks(padded).astype(np.float32) - 128
        quantized = np.rint((matrix @ data @ matrix.T) / q)
        counts += np.count_nonzero(quantized.reshape(-1, 64), axis=0)[ORDER]
    return [dict(index=i, count=int(c), probability=c/counts.sum())
            for i, c in enumerate(counts)]


def compression(rows):
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    shapes = {(256, 256): "o", (512, 512): "s", (1024, 1024): "^", (2250, 2250): "d"}
    start, labels = 0, []
    # Each image has the same JPEG ratio at every truncation level.
    for group, color in zip(("aerials", "textures", "misc", "Kodak"),
                            ("#08738b", "#bb510c", "#7054b8", "#248251")):
        data = sorted((float(t["CR_JPEG"]), int(t["height"]), int(t["width"]))
                      for t in rows if t["dataset"] == group and t["r"] == "5"
                      and np.isfinite(float(t["CR_JPEG"])))
        for i, (ratio, h, w) in enumerate(data):
            ax.scatter(start+.08+.84*i/(len(data)-1), ratio, marker=shapes.get((h, w), "x"),
                       s=19, color=color, linewidths=0.8)
        ax.text(start+0.5, 95, f"{data[0][0]:.2f}–{data[-1][0]:.2f}",
                color=color, ha="center", weight="bold")
        label = "Miscellaneous" if group == "misc" else group.capitalize()
        labels.append(f"{label} ({len(data)})")
        start += 1
        if start < 4:
            ax.axvline(start, color="#a6b8c5", lw=.8)
    ax.set(yscale="log", ylim=(1.7, 136), xlim=(-.08, 4.02),
           ylabel="Coefficient-based compression factor ($N_B / N_Q$)")
    ax.set_xticks(np.arange(4)+.5, labels)
    ticks = [2, 4, 8, 16, 32, 64]
    ax.set_yticks(ticks, labels=ticks)
    ax.grid(axis="y", alpha=.35)
    ax.set_axisbelow(True)
    sizes = [f"{h} × {w}" for h, w in shapes] + ["512 × 768 or 768 × 512"]
    ax.legend(handles=[Line2D([], [], linestyle="", marker=m, label=l, color="#28455c")
                       for m, l in zip([*shapes.values(), "x"], sizes)],
              loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=5, fontsize=9)
    return fig


def original_histogram():
    """Embed the original notebook raster, without inferring any missing counts."""
    data = plt.imread(REFERENCE/"histogram_original.png")
    height, width = data.shape[:2]
    fig = plt.figure(figsize=(width/100, height/100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(data, interpolation="none")
    ax.axis("off")
    return fig


def histogram(rows):
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    counts = np.array([int(t["count"]) for t in rows])
    prob = counts/counts.sum()
    ax.bar(np.arange(64), prob, width=.9)
    ax.axvline(31.5, lw=1)
    ax.set(xlabel="Zigzag index (0 = DC, 63 = highest frequency)",
           ylabel="Normalized frequency of nonzero coefficients",
           title="Nonzero quantized DCT coefficients (165 benchmark images, S=1)")
    print(f"Figure 3: {counts.sum()} nonzeros, first 32 account for {prob[:32].sum():.2%}")
    return fig


def quality(rows):
    fig, axes = plt.subplots(4, 2, figsize=(13, 11), layout="constrained", sharey="col")
    for i, group in enumerate(GROUPS):
        for j, metric in enumerate(("delta_PSNR", "delta_SSIM")):
            ax = axes[i, j]
            ax.axhline(0, color="0.25", lw=1)
            for r, color, marker in zip(LEVELS, COLORS, MARKERS):
                sample = sorted((t["file"], float(t[metric])) for t in rows
                                if t["dataset"] == group and int(t["r"]) == r)
                y = np.ma.masked_invalid([value for _, value in sample])
                ax.scatter(np.arange(1, len(y)+1), y, s=18, color=color,
                           marker=marker, label=f"r = {r}", alpha=.8)
            ax.grid(axis="y", alpha=.18)
            if j == 0:
                ax.set_ylabel(group.capitalize())
            if i == 0:
                ax.set_title(("ΔPSNR (dB)", "ΔSSIM")[j])
            if i == 3:
                ax.set_xlabel("Image index (sorted by filename)")
    axes[0, 0].legend(ncol=4, fontsize=8)
    return fig


def resources(rows):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for ax, metric, title in zip(axes, ("single", "cx", "depth"),
                                 ("Single-qubit gates", "CNOT gates", "Circuit depth")):
        loaders = {int(t["parameter"]): int(t[metric]) for t in rows if t["component"] == "loader"}
        iz = {int(t["parameter"]): int(t[metric]) for t in rows if t["component"] == "zigzag"}
        for r, color, marker in zip(LEVELS, COLORS, MARKERS):
            overhead = iz[r] + {"single": 66, "cx": 36, "depth": 35}[metric]
            ns = sorted(n for n in loaders if n >= 6 and n-6+r in loaders)
            savings = [100*(1-(loaders[n-6+r]+overhead)/loaders[n]) for n in ns]
            ax.plot(ns, savings, marker=marker, color=color, lw=1.5, ms=5, label=f"r = {r}")
            ax.axhline(100*(1-2**(r-6)), color=color, ls=":", lw=.9, alpha=.5)
        ax.axhline(0, color="black", lw=1)
        ax.set(title=title, xlabel="Number of qubits, n")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Resource reduction (%)")
    axes[0].legend(fontsize=9)
    return fig


def gallery(root):
    from jqpie.classical import grayscale

    fig, axes = plt.subplots(2, 5, figsize=(14, 6), layout="constrained")
    for ax, name in zip(axes.flat, SAMPLES):
        ax.imshow(grayscale(root/name), cmap="gray", vmin=0, vmax=255)
        ax.set_title(name.replace("/", "\n"), fontsize=10)
        ax.axis("off")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    parser.add_argument("--data", type=Path, help="Recompute Figure 3 from 165 verified files")
    parser.add_argument("--gallery", type=Path, help="Also render Figure 5 locally from ten images")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = read(args.input/"per_image.csv")
    if len(rows) != 660:
        parser.error("Use a full study directory with 660 rows")
    if args.data:
        names = validate(args.data)
        settings = json.loads((args.input/"settings.json").read_text(encoding="utf8"))
        hist = manual_histogram(args.data, names, settings["luminance"])
        save(args.out/"manual_histogram.csv", hist)
    else:
        hist = read(REFERENCE/"manual_histogram.csv")
    plots = {"JPEG_CR": compression(rows), "histogram": original_histogram(),
             "histogram_165": histogram(hist),
             "quality_deltas": quality(rows),
             "quantum_resource_reduction": resources(read(args.input/"compiled.csv"))}
    if args.gallery:
        if args.out.resolve().is_relative_to(REFERENCE.resolve()):
            parser.error("Keep the gallery outside the distributed reference folder")
        missing = [name for name in SAMPLES if not (args.gallery/name).is_file()]
        if missing:
            parser.error("Missing gallery files: " + ", ".join(missing))
        plots["images"] = gallery(args.gallery)
    for name, fig in plots.items():
        fig.savefig(args.out/f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
