# src/jpeg/quantization.py

"""
JPEG quantization utilities.

This module implements the standard JPEG luminance
quantization matrix together with helper functions
for quantization and inverse quantization.
"""

import numpy as np


# Standard JPEG luminance quantization matrix
Q_BASE = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68,109,103, 77],
    [24, 35, 55, 64, 81,104,113, 92],
    [49, 64, 78, 87,103,121,120,101],
    [72, 92, 95, 98,112,100,103, 99]
], dtype=np.float32)


def quantize(coefficients, q_matrix=Q_BASE):
    """
    JPEG quantization.

    Parameters
    ----------
    coefficients : np.ndarray
        8x8 DCT coefficient matrix.

    q_matrix : np.ndarray, optional
        Quantization matrix.

    Returns
    -------
    np.ndarray
        Quantized coefficients.
    """
    return np.round(coefficients / q_matrix)


def dequantize(coefficients, q_matrix=Q_BASE):
    """
    JPEG inverse quantization.

    Parameters
    ----------
    coefficients : np.ndarray
        Quantized coefficient matrix.

    q_matrix : np.ndarray, optional
        Quantization matrix.

    Returns
    -------
    np.ndarray
        Reconstructed DCT coefficients.
    """
    return coefficients * q_matrix