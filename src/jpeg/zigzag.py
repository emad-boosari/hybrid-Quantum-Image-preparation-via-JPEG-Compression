# src/jpeg/zigzag.py

"""
JPEG zigzag scan utilities.

This module implements:
    - Zigzag ordering
    - Inverse zigzag ordering
    - Coefficient truncation

used by both JQPIE and QF-JQPIE.
"""

import numpy as np


# Standard JPEG zigzag ordering
ZIGZAG_ORDER = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
]


def zigzag(block):
    """
    Convert an 8x8 block into a
    64-element zigzag ordered vector.

    Parameters
    ----------
    block : np.ndarray
        8x8 coefficient matrix.

    Returns
    -------
    np.ndarray
        Zigzag-ordered vector.
    """
    return block.flatten()[ZIGZAG_ORDER]


def inverse_zigzag(vector):
    """
    Reconstruct an 8x8 block from
    a zigzag-ordered vector.

    Parameters
    ----------
    vector : np.ndarray
        Length-64 vector.

    Returns
    -------
    np.ndarray
        8x8 coefficient matrix.
    """
    out = np.zeros(64, dtype=np.float32)
    out[ZIGZAG_ORDER] = vector
    return out.reshape(8, 8)


def truncate_coefficients(vector, keep):
    """
    Keep only the first 'keep'
    zigzag coefficients.

    Parameters
    ----------
    vector : np.ndarray
        Zigzag vector.

    keep : int
        Number of coefficients to retain.

    Returns
    -------
    np.ndarray
        Truncated vector.
    """
    out = np.zeros_like(vector)
    out[:keep] = vector[:keep]
    return out


def keep_by_r(vector, r):
    """
    JPEG-QPIE truncation rule.

    Keeps the first 2^r coefficients.

    Parameters
    ----------
    vector : np.ndarray
        Zigzag vector.

    r : int
        Truncation level.

    Returns
    -------
    np.ndarray
        Truncated vector.
    """
    return truncate_coefficients(vector, keep=2**r)


def count_nonzero_coefficients(vector):
    """
    Count retained nonzero coefficients.

    Parameters
    ----------
    vector : np.ndarray

    Returns
    -------
    int
    """
    return int(np.count_nonzero(vector))