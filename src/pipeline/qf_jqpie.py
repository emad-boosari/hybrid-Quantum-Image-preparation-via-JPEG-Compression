# src/pipeline/qf_jqpie.py

"""
QF-JQPIE Pipeline implementation (Quantization-Free JQPIE).
"""

import numpy as np
from src.jpeg.blocks import split_blocks, merge_blocks
from src.jpeg.dct import DCT8, IDCT8
from src.jpeg.zigzag import zigzag, inverse_zigzag, keep_by_r
from src.quantum.encoding import prepare_amplitude_state


def qf_jqpie_encode(image, truncation_factor=5):
    """
    Encode an image using QF-JQPIE (Quantization-Free JQPIE).

    Parameters
    ----------
    image : np.ndarray
        Grayscale input image.
    truncation_factor : int
        Truncation factor r (retains 2^r DCT coefficients per block).

    Returns
    -------
    dict
        Quantum state representation and reconstruction metadata.
    """
    h, w = image.shape
    blocks = split_blocks(image, block_size=8)
    
    processed_blocks = []
    for block in blocks:
        # 1. DCT
        dct_block = DCT8(block)
        # 2. Zigzag & Truncation (no quantization)
        zz = zigzag(dct_block)
        trunc_zz = keep_by_r(zz, truncation_factor)
        # 3. Inverse zigzag & IDCT
        rec_dct = inverse_zigzag(trunc_zz)
        spatial_block = IDCT8(rec_dct)
        processed_blocks.append(spatial_block)
        
    reconstructed_image = merge_blocks(processed_blocks, (h, w), block_size=8)
    
    # Flatten for quantum amplitude encoding simulation
    flat_vector = reconstructed_image.flatten()
    quantum_state = prepare_amplitude_state(flat_vector)
    
    return {
        "method": "QF-JQPIE",
        "truncation_factor": truncation_factor,
        "quantum_state": quantum_state,
        "reconstructed_image": reconstructed_image
    }
