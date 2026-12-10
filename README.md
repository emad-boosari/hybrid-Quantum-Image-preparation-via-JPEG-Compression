# Hybrid Quantum Image Preparation via JPEG Compression

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

This repository contains the source code accompanying the paper:

**Hybrid Quantum Image Preparation via JPEG Compression**
*Emad Rezaei Fard Boosari*

## Overview

Preparing classical images as quantum states is a fundamental challenge in quantum image processing and quantum machine learning. Conventional amplitude-encoding methods such as Quantum Pixel Information Encoding (QPIE) require exponentially growing quantum resources, making large-scale image loading impractical.

This work introduces two hybrid classical–quantum image preparation methods:

* **JQPIE (JPEG-assisted QPIE)**: combines JPEG compression with quantum amplitude encoding and reconstructs the image through a coherent quantum decompression procedure.
* **QF-JQPIE (Quantization-Free JQPIE)**: removes JPEG quantization and relies on DCT-domain truncation, resulting in a fully unitary and ancilla-free preparation scheme.

The proposed methods exploit the energy compaction property of the Discrete Cosine Transform (DCT) to reduce quantum state preparation costs while preserving image quality.

## Features

* Classical JPEG preprocessing pipeline
* Zigzag-domain coefficient truncation
* Quantum state preparation using Qiskit
* Quantum inverse zigzag transformation
* Block-encoded inverse quantization (JQPIE)
* Quantum inverse DCT implementation
* Reconstruction quality evaluation using:

  * PSNR
  * SSIM
* Experiments on USC-SIPI and Kodak image datasets

## Repository Structure

```text
├── data/
│   ├── USC-SIPI/
│   └── Kodak/
│
├── notebooks/
│   ├── jpeg_analysis.ipynb
│   ├── jqpie_demo.ipynb
│   └── qf_jqpie_demo.ipynb
│
├── src/
│   ├── jpeg/
│   │   ├── blocks.py
│   │   ├── dct.py
│   │   ├── quantization.py
│   │   └── zigzag.py
│   ├── quantum/
│   │   ├── __init__.py
│   │   ├── dct.py
│   │   ├── encoding.py
│   │   ├── quantization.py
│   │   └── zigzag.py
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── jqpie.py
│   │   └── qf_jqpie.py
│   └── metrics/
│       └── quality.py
│
├── tests/
│   └── test_pipelines.py
│
├── figures/
│
├── paper/
│
├── requirements.txt
│
└── README.md
```


## Repository Structure

```text
├── data/
│   ├── USC-SIPI/
│   └── Kodak/
│
├── notebooks/
│   ├── jpeg_analysis.ipynb
│   ├── jqpie_demo.ipynb
│   └── qf_jqpie_demo.ipynb
│
├── src/
│   ├── jpeg/
│   │   ├── blocks.py
│   │   ├── dct.py
│   │   ├── quantization.py
│   │   └── zigzag.py
│   ├── quantum/
│   │   └── encoding.py
│   ├── pipeline/
│   │   ├── jqpie.py
│   │   └── qf_jqpie.py
│   └── metrics/
│       └── quality.py
│
├── tests/
│   └── test_pipelines.py
│
├── figures/
│
├── paper/
│
├── requirements.txt
│
└── README.md
```

## Requirements

* Python 3.11+
* NumPy
* SciPy
* Matplotlib
* OpenCV
* Qiskit
* Qibo

Install dependencies using

```bash
pip install -r requirements.txt
```

## Citation

If you use this work, please cite:

```bibtex
@article{boosari2026jqpie,
  title={Hybrid Quantum Image Preparation via JPEG Compression},
  author={Boosari, Emad Rezaei Fard},
  journal={Preprint},
  year={2026}
}
```

## Status

This repository is currently under active development. Additional code, datasets, documentation, and reproducibility scripts will be released after publication.
