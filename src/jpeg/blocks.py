# src/jpeg/blocks.py

"""
Image block processing utilities.

This module provides helper functions for
splitting images into 8×8 blocks and
reconstructing images from blocks.
"""

import numpy as np


def split_blocks(image, block_size=8):
    """
    Split an image into non-overlapping blocks.

    Parameters
    ----------
    image : np.ndarray
        Input image.

    block_size : int, optional
        Block size (default: 8).

    Returns
    -------
    list[np.ndarray]
        List of image blocks.
    """
    h, w = image.shape

    if h % block_size != 0 or w % block_size != 0:
        raise ValueError(
            f"Image dimensions ({h}, {w}) "
            f"must be divisible by {block_size}."
        )

    blocks = []

    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            blocks.append(
                image[i:i+block_size, j:j+block_size]
            )

    return blocks


def merge_blocks(blocks, image_shape, block_size=8):
    """
    Reconstruct an image from blocks.

    Parameters
    ----------
    blocks : list[np.ndarray]
        List of image blocks.

    image_shape : tuple
        Original image shape (height, width).

    block_size : int, optional
        Block size (default: 8).

    Returns
    -------
    np.ndarray
        Reconstructed image.
    """
    h, w = image_shape

    image = np.zeros((h, w), dtype=np.float32)

    idx = 0

    for i in range(0, h, block_size):
        for j in range(0, w, block_size):

            if idx >= len(blocks):
                raise ValueError(
                    "Not enough blocks provided "
                    "for requested image shape."
                )

            image[i:i+block_size, j:j+block_size] = blocks[idx]
            idx += 1

    return image


def count_blocks(image_shape, block_size=8):
    """
    Compute the number of blocks in an image.

    Parameters
    ----------
    image_shape : tuple
        (height, width)

    block_size : int, optional
        Block size (default: 8).

    Returns
    -------
    int
    """
    h, w = image_shape

    if h % block_size != 0 or w % block_size != 0:
        raise ValueError(
            f"Image dimensions ({h}, {w}) "
            f"must be divisible by {block_size}."
        )

    return (h // block_size) * (w // block_size)