"""Numerical tables, experiment settings and plots shared by both runners."""
from collections import defaultdict
from importlib.metadata import version
import json
import platform

import matplotlib.pyplot as plt
import numpy as np
from PIL import features

from jqpie.analysis import estimate, reductions
from benchmark import LEVELS, save

METRICS = ("fidelity", "trace_distance", "infidelity", "delta_PSNR", "delta_SSIM",
           "JPEG_PSNR", "JQPIE_PSNR", "JPEG_SSIM", "JQPIE_SSIM",
           "CR_JPEG", "CR_JQPIE", "jpeg_nonzero_fraction",
           "jqpie_to_jpeg_nonzero_ratio", "N_Q", "N_r")


def summarize(records):
    groups = defaultdict(list)
    by_image = defaultdict(list)
    for row in records:
        groups["All", row["r"]].append(row)
        if row["dataset"] != "All":
            groups[row["dataset"], row["r"]].append(row)
        by_image[row["file"]].append(row)
    summary = []
    for (group, r), rows in sorted(groups.items()):
        stats = dict(dataset=group, r=r, images=len(rows))
        for key in METRICS:
            values = np.array([row[key] for row in rows])
            valid = values[np.isfinite(values)]
            stats[key+"_mean"] = valid.mean() if valid.size else np.nan
            stats[key+"_excluded"] = values.size-valid.size
            stats[key+"_median"] = np.median(valid) if valid.size else np.nan
            stats[key+"_std"] = valid.std(ddof=1) if valid.size > 1 else np.nan
            if key.startswith("delta_"):
                stats[key+"_strict_wins"] = int((values > 0).sum())
        for key in ("within_tolerance", "both_nonworse"):
            stats[key] = sum(row[key] for row in rows)
            stats[key+"_pct"] = 100*stats[key]/len(rows)
        summary.append(stats)
    minimum = []
    for name, rows in sorted(by_image.items()):
        choices = {k: min((row["r"] for row in rows if row[k]), default="")
                   for k in ("within_tolerance", "both_nonworse")}
        minimum.append(dict(file=name, **choices))
    return summary, minimum


def resources(out):
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import StatePreparation
    from jqpie.quantum import inverse_zigzag

    rng = np.random.default_rng(42)
    measured = []
    for width in range(4, 13):
        a = rng.random(2**width)
        qc = QuantumCircuit(width)
        qc.append(StatePreparation(a / np.linalg.norm(a)), range(width))
        measured.append(counts(qc, "loader", width, transpile))
    for r in LEVELS:
        measured.append(counts(inverse_zigzag(r), "zigzag", r, transpile))
    save(out/"compiled.csv", measured)
    model = []
    for n in range(6, 25):
        for r in (None, *LEVELS):
            gains = reductions(n, r) if r else dict.fromkeys(reductions(n, 2), 0)
            model.append(dict(n=n, r=r or "QPIE", **estimate(n, r),
                              **{k+"_saving_pct": v for k, v in gains.items()}))
    save(out/"model.csv", model)


def counts(qc, component, parameter, transpile):
    compiled = transpile(qc, basis_gates=["u", "cx"], optimization_level=0, seed_transpiler=42)
    return dict(component=component, parameter=parameter, logical=qc.size(),
                single=compiled.count_ops().get("u", 0), cx=compiled.count_ops().get("cx", 0),
                depth=compiled.depth())


def plot(summary, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for group in sorted({s["dataset"] for s in summary}):
        rows = [s for s in summary if s["dataset"] == group]
        for ax, key, label in zip(axes, ("fidelity", "delta_PSNR", "delta_SSIM"),
                                  ["State fidelity", "ΔPSNR (dB)", "ΔSSIM"]):
            ax.plot(LEVELS, [s[key+"_mean"] for s in rows], marker="o", label=group,
                    lw=3 if group == "All" else 1, color="black" if group == "All" else None)
            ax.set(xticks=LEVELS, xlabel="Retention parameter r", title=label)
    for ax in axes[1:]:
        ax.axhline(0, color="gray", ls=":", lw=1)
    axes[0].legend(fontsize=8)
    fig.savefig(out/"quality.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, key, label in zip(axes, ("single", "cx", "depth_bound"),
                              ("Single-qubit gates", "CNOTs", "Depth (lower bound on savings)")):
        ns = range(8, 25)
        for r in LEVELS:
            ax.plot(ns, [reductions(n, r)[key] for n in ns], label=f"r={r}")
        ax.axhline(0, color="gray", ls=":")
        ax.set(xlabel="Image register qubits", ylabel="Estimated savings (%)", title=label)
    axes[0].legend()
    fig.savefig(out/"resources.png", dpi=160)
    plt.close(fig)


def report(records, table, out):
    import jpeglib
    summary, minimum = summarize(records)
    save(out/"summary.csv", summary)
    save(out/"minimum_r.csv", minimum)
    for row in summary:
        if row["dataset"] == "All":
            print(f"r={row['r']}  F={row['fidelity_mean']:.6f}  "
                  f"PSNR change={row['delta_PSNR_mean']:.5f} dB  "
                  f"SSIM change={row['delta_SSIM_mean']:.6f}")
    settings = dict(python=platform.python_version(), system=platform.system(),
                    versions={p: version(p) for p in ("Pillow", "numpy", "scikit-image",
                                                      "matplotlib", "jpeglib", "qiskit")},
                    jpeg_codec=features.version_codec("jpg"), decoder=jpeglib.version.get(),
                    quality=50, luminance=table, levels=LEVELS, padding="edge",
                    coefficient_tolerance=1e-10, ssim_window=7, seed=42)
    (out/"settings.json").write_text(json.dumps(settings, indent=2)+"\n", encoding="utf8")
    plot(summary, out)
