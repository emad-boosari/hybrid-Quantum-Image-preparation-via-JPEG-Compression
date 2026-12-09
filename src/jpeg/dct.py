# src/jpeg/dct.py

"""
Discrete Cosine Transform (DCT-II) utilities.

This module implements 1D and 2D DCT-II and IDCT-II operations
using orthogonal normalization as required for JPEG and QF-JQPIE.
"""

import numpy as np
from scipy.fftpack import dct, idct


def dct8_matrix():
    """
    Construct the 8x8 orthogonal DCT-II matrix.

    Returns
    -------
    np.ndarray
        8x8 transformation matrix.
    """
    N = 8
    mat = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            if i == 0:
                mat[i, j] = 1.0 / np.sqrt(N)
            else:
                mat[i, j] = np.sqrt(2.0 / N) * np.cos(np.pi * i * (2 * j + 1) / (2.0 * N))
    return mat


def DCT8(block):
    """
    Apply 1D or 2D orthogonal DCT to an 8x8 block.

    Parameters
    ----------
    block : np.ndarray
        8x8 input block.

    Returns
    -------
    np.ndarray
        8x8 DCT coefficients.
    """
    mat = dct8_matrix()
    return mat @ block @ mat.T


def IDCT8(block):
    """
    Apply 2D inverse orthogonal DCT to an 8x8 block.

    Parameters
    ----------
    block : np.ndarray
        8x8 DCT coefficient block.

    Returns
    -------
    np.ndarray
        8x8 reconstructed spatial block.
    """
    mat = dct8_matrix()
    return mat.T @ block @ mat


def dct2_block(block):
    """Alias for DCT8."""
    return DCT8(block)


def idct2_block(block):
    """Alias for IDCT8."""
    return IDCT8(block)
