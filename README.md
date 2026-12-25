# Hybrid quantum image state preparation via JPEG-inspired blockwise DCT compression

JQPIE prepares an approximate grayscale image state by loading a short list of frequency coefficients from each 8 × 8 block. A six-qubit inverse zigzag circuit restores their positions. Two parallel inverse DCT gates then turn the coefficients into pixel amplitudes across all blocks in superposition.

The method uses the JPEG zigzag order without level shifting or quantization. Direct QPIE loads every pixel and provides a reference for checking fidelity.

## Try the examples

Use Python 3.11 or newer. From the repository root, install the package and launch JupyterLab.

```sh
python -m pip install -e ".[examples]"
python -m jupyter lab
```

1. [Prepare an 8 × 8 image](notebooks/01_first_circuit.ipynb). Compare four truncation levels, choose a fidelity threshold, inspect the native Qiskit circuit and verify its statevector.
2. [Simulate a resized photograph](notebooks/02_resized_photo.ipynb). Evaluate a full Kodak image classically, then center-crop and resize it to 32 × 32 for a ten-qubit simulation.

For scripts alone, install with `python -m pip install -e .`.

## Quick start

```python
import numpy as np
from jqpie import JQPIE, QPIE
from qiskit.quantum_info import state_fidelity

image = np.full((8, 8), 35, dtype=np.uint8)
image[1:6, 2:7] = 220
result = JQPIE(image, r=3)

print(result.summary())
print(result.psnr, result.ssim, result.fidelity)
result.show().savefig("comparison.png")

# Trigger simulation only when you need the quantum state.
overlap = state_fidelity(QPIE(image).statevector, result.statevector)
print(overlap)
result.circuit.draw(output="mpl", fold=-1).savefig("circuit.png")
```

Pass a path, Pillow image or grayscale, RGB or RGBA array with values in [0, 255]. Input is converted to 8-bit grayscale. The all-zero vector cannot be normalized. SSIM needs at least three rows and columns.

Choose `r` from 2, 3, 4 or 5 (default 5) to retain 4, 8, 16 or 32 coefficients per block. Alternatively, `JQPIE(image, min_fidelity=0.90)` chooses the smallest supported prefix that meets the threshold and raises `ValueError` if none does.

## Working with large images

Statevector storage doubles with each additional qubit. Synthesizing the loading circuit can also be expensive. Start with a small image for circuit inspection or simulation. Resizing changes the reference image, so report its dimensions with your metrics.

For full-resolution experiments, use the classical reconstruction and analytical fidelity directly. This code never constructs a circuit.

```python
from jqpie import JQPIE

full = JQPIE("data/Kodak/kodim01.png", r=5)
print(full.summary())
reconstructed = full.image
```

| Kodak 01 at r = 5 | PSNR | SSIM | Fidelity |
|---|---:|---:|---:|
| Original 768 × 512, classical and analytical | 31.99 dB | 0.94215 | 0.996986 |
| Center-cropped 32 × 32, verified with Qiskit | 34.95 dB | 0.97672 | 0.998458 |

On the resized example, the simulated and classical reconstructions agreed pixel for pixel. Ideal statevector simulation excludes hardware noise and measurement costs.

## Result reference

| Access | What you get |
|---|---|
| `.original_image`, `.image`, `.show()` | Grayscale input, classical reconstruction and a comparison figure |
| `.r`, `.k`, `.compression_ratio` | Prefix exponent, retained coefficients per block and coefficient ratio 64/K |
| `.coefficients`, `.normalization` | Signed retained coefficients by block and their joint Euclidean norm |
| `.psnr`, `.ssim` | Pixel quality in dB and local structural similarity after rounding, clipping and cropping |
| `.fidelity`, `.trace_distance` | Retained energy fraction F and √(1 − F) before pixel rounding |
| `.num_qubits`, `.loading_qubits` | Total register width and width used by state preparation |
| `.circuit`, `.draw(output="mpl", fold=-1)` | Qiskit circuit and native drawing |
| `.statevector`, `.simulated_image()` | Ideal amplitudes and the image recovered from them |
| `.summary()`, `.resources()`, `.resources(transpiled=True)` | Summary, analytical estimates and actual Qiskit compilation counts |

Blocks are edge-padded and ordered row by row. The low six bits identify a pixel within a block. Unused block addresses have zero amplitude. The statevector is normalized and block-ordered, so use `.simulated_image()` to restore scale and spatial order. Treat cached outputs as read-only.

## Reproduce the checks

```sh
python -m unittest discover -s tests
python experiments/verify.py
python experiments/benchmark.py --data data --out results/v6
```

The benchmark compares the ten included images with Pillow JPEG quality 50. It writes per-image results, summary statistics, coefficient frequencies, resource estimates and plots. Supply a larger image directory with `--data` for a broader study. The ten-image sample is a subset of the 165-image manuscript benchmark.

The analytical model assumes a factorized inverse DCT and extrapolates loading costs outside 4–12 active qubits. Qiskit compiles generic IDCT unitaries here. Even the inverse zigzag alone has some differences from the manuscript. With Qiskit 2.4.1 at optimization level zero, r = 4 gave 34 logical gates and depth 308 versus 31 and 309 in the model. At r = 5 the circuit gave 60 logical gates, 589 single-qubit gates, 443 CNOTs and depth 768 versus 57, 609, 454 and 792. All retained basis mappings passed the tests.

[MIT license](LICENSE)
