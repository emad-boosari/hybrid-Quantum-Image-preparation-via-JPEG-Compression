# src/jpeg/dct.py

"""
Discrete Cosine Transform utilities for JPEG-based
quantum image preparation.

This module implements the orthonormal 8×8 DCT used
throughout JQPIE and QF-JQPIE.
"""

import numpy as np


def dct8_matrix(dtype=np.float32):
    """
    Construct the orthonormal 8×8 DCT transform matrix.

    Returns
    -------
    np.ndarray
        8×8 orthonormal DCT matrix.
    """
    N = 8
    U = np.zeros((N, N), dtype=dtype)

    for u in range(N):
        alpha = np.sqrt(1 / N) if u == 0 else np.sqrt(2 / N)

        for x in range(N):
            U[u, x] = alpha * np.cos(
                np.pi * (2 * x + 1) * u / (2 * N)
            )

    return U


# Precompute once
DCT8 = dct8_matrix()
IDCT8 = DCT8.T


def dct2_block(block):
    """
    Apply the 2D orthonormal DCT to an 8×8 block.

    Parameters
    ----------
    block : np.ndarray
        Input 8×8 image block.

    Returns
    -------
    np.ndarray
        DCT coefficients.
    """
    return DCT8 @ block @ DCT8.T


def idct2_block(coeffs):
    """
    Apply the inverse 2D orthonormal DCT.

    Parameters
    ----------
    coeffs : np.ndarray
        8×8 DCT coefficient matrix.

    Returns
    -------
    np.ndarray
        Reconstructed image block.
    """
    return IDCT8 @ coeffs @ IDCT8.T


def is_orthonormal(atol=1e-6):
    """
    Verify orthonormality of the DCT basis.

    Returns
    -------
    bool
    """
    return np.allclose(
        DCT8 @ DCT8.T,
        np.eye(8),
        atol=atol
    )