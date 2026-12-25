# JQPIE · Quantum image preparation with blockwise DCT compression

**JPEG-inspired Quantum Probability Image Encoding (JQPIE)** loads a compressed representation of a grayscale image into a quantum register. Across 165 benchmark images, keeping 32 of 64 coefficients per block yielded a mean ideal state fidelity of **0.997426**.

| What would you like to do? | Start here |
|---|---|
| Prepare an image in Python | [Library quick start](#quick-start) and [API reference](#result-reference) |
| See the quantum circuit and its output | [Three worked notebooks](#run-the-examples) |
| Check the manuscript's numerical claims | [Results](#benchmark-results) and [reproduction guide](experiments/README.md) |

JQPIE prepares an approximate grayscale image state by loading a short list of frequency coefficients from each 8 × 8 block. A six-qubit inverse zigzag circuit restores their positions. Two parallel inverse DCT gates then turn the coefficients into pixel amplitudes across all blocks in superposition.

The method uses the JPEG zigzag order without level shifting or quantization. Direct QPIE loads every pixel and provides a reference for checking fidelity.

## Run the examples

Use Python 3.11 or newer. From the repository root, install the package and launch JupyterLab.

```sh
python -m pip install -e ".[examples]"
python -m jupyter lab
```

1. [Prepare an 8 × 8 image](notebooks/01_first_circuit.ipynb). Compare four truncation levels, choose a fidelity threshold, inspect the native Qiskit circuit and verify its statevector.
2. [Simulate a resized photograph](notebooks/02_resized_photo.ipynb). Run the complete ten-qubit circuit on a 32 × 32 Kodak image.
3. [Reconstruct a full-resolution photograph](notebooks/03_full_resolution.ipynb). Initialize the ideal compressed state directly and simulate the decompression gates on 19 qubits. Compare all 768 × 512 pixels with classical JQPIE and standard JPEG.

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

For an independent Qiskit check, use `full.decompressed_statevector`. It initializes the ideal compressed amplitudes and runs the same six-qubit decompression circuit across the block register. Use `full.statevector` only when you intend to simulate the loader as well.

| Kodak 01 at r = 5 | PSNR | SSIM | Fidelity |
|---|---:|---:|---:|
| Original 768 × 512, verified with Qiskit decompression | 31.99 dB | 0.94215 | 0.996986 |
| Center-cropped 32 × 32, verified with Qiskit | 34.95 dB | 0.97672 | 0.998458 |

Both simulations matched classical JQPIE pixel for pixel. Only the resized example simulates the loading gate. Ideal statevector simulation excludes hardware noise and measurement costs.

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
| `.decompressed_statevector` | JQPIE state after simulating decompression with ideal loading |
| `.summary()`, `.resources()`, `.resources(transpiled=True)` | Summary, analytical estimates and actual Qiskit compilation counts |

Blocks are edge-padded and ordered row by row. The low six bits identify a pixel within a block. Unused block addresses have zero amplitude. The statevector is normalized and block-ordered, so use `.simulated_image()` to restore scale and spatial order. Treat cached outputs as read-only.

## Benchmark results

The [660 individual records](results/reference/per_image.csv) cover 39 miscellaneous images, 38 aerials, 64 textures and 24 Kodak photographs. Each image has equal weight. Positive differences favor JQPIE over JPEG quality 50.

| r | Coefficients per block | Mean fidelity | Mean ΔPSNR | Mean ΔSSIM |
|---:|---:|---:|---:|---:|
| 2 | 4 | 0.976611 | −7.37 dB | −0.2467 |
| 3 | 8 | 0.986364 | −5.13 dB | −0.1218 |
| 4 | 16 | 0.993015 | −2.22 dB | −0.0280 |
| 5 | 32 | 0.997426 | +2.08 dB | +0.0389 |

These are classical reconstructions and analytical state overlaps. The PSNR differences average 164 finite pairs because one texture is reconstructed exactly by both methods. Fidelity and SSIM use all 165 images. The comparison measures quality at the stated settings, without matching file sizes.

![Mean fidelity and reconstruction quality by dataset](results/reference/quality.png)

For a 64 × 64 input at r = 5, the [resource model](results/reference/model.csv) estimates **2,526 CNOTs** versus 4,083 for direct QPIE, a **38.13% reduction** including decompression. The corresponding depth reduction is at least **40.00%** under the model.

## Reproduce the experiments

Run the checks and benchmark on the available sample images.

```sh
python -m pip install -e ".[experiments]" -r experiments/requirements.txt
python -m unittest discover -s tests
python experiments/verify.py
python experiments/benchmark.py
```

For the full study, follow the [dataset instructions](experiments/README.md) and obtain the files listed in the [manifest](experiments/dataset_manifest.csv). Then run:

```sh
python experiments/reproduce.py --data data
```

This verifies all image hashes, rebuilds the tables and plots, and compares six numerical CSVs with the [reference run](results/reference). Generated results stay in `results/reproduced`. To inspect the findings without downloading images, see the [grouped statistics](results/reference/summary.csv) and [compiled circuit counts](results/reference/compiled.csv).

The analytical model assumes a factorized inverse DCT and extrapolates loading costs outside 4–12 active qubits. Qiskit compiles generic IDCT unitaries here.

### Inverse zigzag resources

Qiskit 2.4.1 with optimization level zero and the U/CX basis reproduces the manuscript's elementary gate counts and depths. Logical counts exclude barriers. The original circuits for r = 4 and r = 5 contain 36 and 65 logical gates, respectively. The manuscript lists 31 and 57.

| r | Logical gates | Single-qubit gates | CNOTs | Depth |
|---|---:|---:|---:|---:|
| 2 | 5 | 18 | 15 | 24 |
| 3 | 13 | 63 | 48 | 78 |
| 4 | 36 | 251 | 183 | 309 |
| 5 | 65 | 609 | 454 | 792 |

## Manuscript figures and tables

Regenerate the four experimental figures from the included references with one command. No dataset download is needed for this step.

```sh
python experiments/generate_figures.py
```

The script writes PDFs to `results/figures/`. For Figure 3 it exports the original saved image and separately plots the verified 165-image data. See [figure provenance and recomputation](experiments/README.md#manuscript-figures) before choosing a version.

| Manuscript item | Source or implementation | Output or inputs |
|---|---|---|
| Figure 1 · Blocks and zigzag ordering | [Classical transforms](src/jqpie/classical/__init__.py) | Conceptual illustration of `blocks` and `ORDER` |
| Figure 2 · JPEG coefficient factor | [compression](experiments/generate_figures.py) | [PDF](results/reference/figures/JPEG_CR.pdf) from [per-image counts](results/reference/per_image.csv) |
| Figure 3 · Global zigzag histogram | [manual_histogram](experiments/generate_figures.py) | [Original PDF export](results/reference/figures/histogram.pdf) · [165-image PDF](results/reference/figures/histogram_165.pdf) · [counts](results/reference/manual_histogram.csv) |
| Figure 4 · 32 × 32 preparation circuit | [prepare and decompression](src/jqpie/quantum/__init__.py) | [Resized image notebook](notebooks/02_resized_photo.ipynb), `result.circuit` |
| Figure 5 · Ten representative images | [gallery and filenames](experiments/generate_figures.py) | [Local gallery instructions](experiments/README.md#representative-images) |
| Figure 6 · Per-image quality differences | [quality](experiments/generate_figures.py) | [PDF](results/reference/figures/quality_deltas.pdf) from [660 records](results/reference/per_image.csv) |
| Figure 7 · Resource reductions | [resources](experiments/generate_figures.py) | [PDF](results/reference/figures/quantum_resource_reduction.pdf) from [compiled counts](results/reference/compiled.csv) |
| Figure 8 · Inverse zigzag for r = 2, 3 | [inverse_zigzag](src/jqpie/quantum/inverse_zigzag.py) | Six-qubit circuit prefixes for 4 and 8 positions |
| Figure 9 · Inverse zigzag for r = 4 | [inverse_zigzag](src/jqpie/quantum/inverse_zigzag.py) | Six-qubit circuit for 16 positions |
| Figure 10 · Inverse zigzag for r = 5 | [inverse_zigzag](src/jqpie/quantum/inverse_zigzag.py) | Six-qubit circuit for 32 positions |
| Table 1 · Notation | [API reference](#result-reference) | Symbol definitions in the manuscript |
| Table 2 · Decompression cost | [Resource formulas](src/jqpie/analysis/__init__.py) | [Zigzag counts](results/reference/compiled.csv) plus 66 single-qubit gates, 36 CX and depth 35. Asymptotic savings are 1 − 2^(r−6). |
| Table 3 · Reconstruction and state accuracy | [summarize](experiments/reports.py) | [Summary](results/reference/summary.csv), dataset = All |
| Table 4 · 64 × 64 resources | [estimate and reductions](src/jqpie/analysis/__init__.py) | [Model](results/reference/model.csv), n = 12 |
| Table 5 · Inverse zigzag resources | [Circuit compilation](experiments/reports.py) | [Compiled counts](results/reference/compiled.csv), component = zigzag. See the logical-count note above. |

## Citation and data

Emad Rezaei Fard Boosari, *Hybrid quantum image state preparation via JPEG-inspired blockwise DCT compression* (manuscript). See [CITATION.cff](CITATION.cff) for the software citation.

The [MIT license](LICENSE) covers the software. The sample images come from the [Kodak Lossless True Color Image Suite](https://r0k.us/graphics/kodak/) maintained by Rich Franzen and the [USC-SIPI Image Database](https://sipi.usc.edu/database/). Third-party image rights remain with their owners. See [USC-SIPI's copyright information](https://sipi.usc.edu/database/copyright.php).
