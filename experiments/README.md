# Reproducing the JQPIE experiments

The [reference tables](../results/reference) are a new run of the public implementation on the original 165 files. They are separate from the manuscript's saved Colab outputs. No image download is needed to inspect the tables or run the included Kodak example.

At r = 5, the public implementation gives a mean PSNR gain of 2.0809887 dB. The saved Colab summary displays 2.0809 dB. Both round to the manuscript's 2.08 dB. The cause of the last-digit difference is unresolved.

## 1. Install and try the sample images

From the repository root, use a Python 3.11 environment. The reference run used [these dependency versions](requirements.txt) and [these codec settings](../results/reference/settings.json).

```sh
python -m pip install -e ".[experiments]" -r experiments/requirements.txt
python experiments/benchmark.py
python experiments/verify.py
```

The benchmark computes four rows per available image and writes tables and plots to `results/sample`. For an exploratory run on your own images, pass `--data path/to/folder` and a separate `--out` folder. Use nonblack images at least 7 × 7 for the study's SSIM settings. The verification script separately checks all four statevector overlaps and reconstructions on a 16 × 16 crop.

## 2. Assemble the original inputs

Obtain the **Miscellaneous**, **Aerials** and **Textures** volumes from [USC-SIPI](https://sipi.usc.edu/database/) and the 24 PNGs from the [Kodak image suite](https://r0k.us/graphics/kodak/). Follow each provider's terms. Extract the original files without converting them. The [manifest](dataset_manifest.csv) gives every relative filename and SHA-256 digest. Directory names are case-sensitive on some platforms.

```text
data/
├── misc/       39 TIFFs
├── aerials/    38 TIFFs
├── textures/   64 TIFFs
└── Kodak/      24 PNGs, kodim01.png through kodim24.png
```

You can keep the dataset outside the repository by replacing `data` below with the parent of these four folders. Additional files are ignored. If a provider changes an archive, the check identifies missing or changed files. Different encodings of identical pixels can have different hashes. Use the exploratory benchmark for alternative inputs.

## 3. Run and verify

```sh
python experiments/reproduce.py --data data --check-data
python experiments/reproduce.py --data data
```

The second command includes the first check. It evaluates 165 images at four retention levels, compiles the resource circuits, regenerates figures and compares six CSVs in `results/reproduced` against the reference. Recheck those CSVs without rerunning the benchmark with `python experiments/reproduce.py --compare-only`.

The comparator checks row order, headers, labels and numerical values (absolute tolerance 1e-8). It exits with an error on differences and reports example fields. Compare settings first when investigating differences. JPEG library builds, floating-point rounding and transpiler versions can affect output. Figures and environment metadata are excluded from numerical comparisons.

## Reading the results

| File | Meaning |
|---|---|
| [per_image.csv](../results/reference/per_image.csv) | One row per image and r. The pair of file and r identifies the observation. |
| [summary.csv](../results/reference/summary.csv) | Equal image weights, overall and by category. Means, medians, sample standard deviations and excluded counts. |
| [minimum_r.csv](../results/reference/minimum_r.csv) | Smallest tested r meeting both tolerances or matching/exceeding JPEG on both metrics. Blank means no qualifying r. |
| [nonzero_frequency.csv](../results/reference/nonzero_frequency.csv) | Fraction of blocks with a nonzero quantized JPEG coefficient at each zigzag position. |
| [compiled.csv](../results/reference/compiled.csv) | Measured Qiskit counts. Parameter denotes qubit width for loaders and r for inverse zigzag. |
| [model.csv](../results/reference/model.csv) | Estimated preparation costs and percentage savings vs direct QPIE. Filter n = 12 for the 64 × 64 comparison. |

**Image quality.** Convert with Pillow to 8-bit grayscale and extend right/bottom edges to multiples of eight. JPEG uses quality 50 with progressive and optimized coding disabled. JQPIE applies an orthonormal DCT to unshifted blocks, keeps a zigzag prefix, inverts the transform, rounds and clips. Crop both reconstructions before PSNR and local SSIM (7 × 7 uniform window, sample covariance, range 255).

Deltas are JQPIE minus JPEG. Finite differences are averaged per image. Both reconstructions of `textures/texmos2.s512.tiff` have infinite PSNR, so the undefined difference is excluded from all four PSNR means. Strict wins require a positive difference. The nonworse criterion accepts ties. Tolerances are −0.5 dB and −0.01 SSIM. An undefined PSNR delta cannot pass either joint criterion. Joint percentages use all images.

**Coefficient statistics.** N_B counts coefficient positions after padding. N_Q counts nonzero quantized luminance coefficients read from the encoded JPEG by jpeglib. N_r counts retained JQPIE coefficients with magnitude above 1e-10. K = 2^r is the number of retained positions per block.

| CSV field | Formula | Interpretation |
|---|---|---|
| `CR_JPEG` | N_B/N_Q | JPEG coefficient compression factor used in Figure 2 |
| `CR_JQPIE` | 64/K | Reduction in amplitude-loading dimension, matching the API's `.compression_ratio` |
| `jpeg_nonzero_fraction` | N_Q/N_B | Fraction of JPEG coefficients surviving quantization |
| `jqpie_to_jpeg_nonzero_ratio` | N_r/N_Q | Relative count of nonzero coefficients |

Earlier CSVs used the last two formulas for `CR_JPEG` and `CR_JQPIE`, respectively. Regenerate older benchmark outputs before plotting. Ratios with a zero denominator are undefined (NaN) and excluded from summary statistics. None of these metrics measures compressed file size.

**State quality.** The 660 rows use classical transformations and analytical fidelity. Orthonormality makes squared overlap equal to the retained fraction of padded image energy. Trace distance is the square root of the discarded fraction, evaluated directly to avoid cancellation. The notebooks and verification script independently test the quantum circuits.

**Resources.** Random nonnegative real amplitudes use NumPy seed 42. Qiskit uses U and CX, optimization level zero and seed 42. Observed loading costs for m = 4…12 are 2^m − 1 single-qubit gates, 2^m − m − 1 CNOTs and depth 2^(m+1) − 2m − 1. The model extends these formulas to signed loads and other widths. JQPIE uses m = n − 6 + r and adds inverse zigzag plus two parallel factorized inverse DCTs (66 single-qubit gates, 36 CNOTs and depth 35 combined). Depth savings are lower bounds under the model. Generic Qiskit unitary synthesis can yield different counts.

![Estimated resource savings](../results/reference/resources.png)

## Manuscript figures

Run `python experiments/generate_figures.py` from the project root for the reference PDFs. To use your own full reproduction and independently recalculate the histogram, run:

```sh
python experiments/generate_figures.py --input results/reproduced --data data
```

- **Figure 2** plots CR_JPEG = N_B/N_Q, ordered within groups. Only one record per image is needed because the JPEG baseline is independent of r.
- **Figure 3** has two versions. The archived [original PNG](../results/reference/histogram_original.png) matches the saved notebook output byte for byte. That run reported 234 images and 17,422,121 nonzeros, with 97.22% in the first 32 positions. The script embeds it in `histogram.pdf`. The 234-file input list is unavailable. The manuscript caption specifies 165 images, so use `histogram_165.pdf` for the verified benchmark. It contains 16,599,199 nonzeros with 97.11% in the first 32 positions.
- The [165-image counts](../results/reference/manual_histogram.csv) follow the distribution notebook's reflect padding, float32 DCT, −128 level shift and rounded division by the luminance table at scale 1. Normalize the 64 pooled counts by their sum. The separate `nonzero_frequency.csv` uses actual encoded JPEG coefficients and per-image block denominators. Without `--data`, the plotting command uses the stored manual counts.
- **Figure 6** keeps filename order and leaves undefined PSNR deltas blank. **Figure 7** uses the measured loader widths 4–12 for both methods, includes decompression and shows the asymptotic limits as dotted lines.

## Representative images

The release includes Kodak 01 and 15, USC-SIPI textures 1.4.01 and 1.4.05, and aerials 2.1.11 and 2.2.08. The Kodak host describes unrestricted use as its understanding. USC-SIPI describes these texture and aerial groups as free to use. Check [USC-SIPI's notice](https://sipi.usc.edu/database/copyright.php) before publication.

For Figure 5, obtain `4.2.03.tiff`, `4.2.05.tiff`, `4.2.07.tiff` and `5.3.01.tiff` from the Miscellaneous volume for authorized use and place them in `data/misc/`. Redistribution rights for these four are unclear, so the inputs and combined gallery are excluded from the release. Run `python experiments/generate_figures.py --gallery data` to include a local `results/figures/images.pdf`.
