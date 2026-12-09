# src/pipeline/jqpie.py

"""
JQPIE Pipeline implementation.
"""

import numpy as np
from src.jpeg.blocks import split_blocks, merge_blocks
from src.jpeg.dct import DCT8, IDCT8
from src.jpeg.quantization import quantize, dequantize
from src.jpeg.zigzag import zigzag, inverse_zigzag, keep_by_r
from src.quantum.encoding import prepare_amplitude_state


def jqpie_encode(image, truncation_factor=5):
    """
    Encode an image using JQPIE (JPEG-assisted QPIE).

    Parameters
    ----------
    image : np.ndarray
        Grayscale input image.
    truncation_factor : int
        Truncation factor r (retains 2^r coefficients per block).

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
        # 2. Quantization
        q_block = quantize(dct_block)
        # 3. Zigzag & Truncation (keeping 2^truncation_factor coefficients)
        zz = zigzag(q_block)
        trunc_zz = keep_by_r(zz, truncation_factor)
        # 4. Inverse zigzag & Dequantization for classical reconstruction check
        rec_q_block = inverse_zigzag(trunc_zz)
        deq_block = dequantize(rec_q_block)
        spatial_block = IDCT8(deq_block)
        processed_blocks.append(spatial_block)
        
    reconstructed_image = merge_blocks(processed_blocks, (h, w), block_size=8)
    
    # Flatten for quantum amplitude encoding simulation
    flat_vector = reconstructed_image.flatten()
    quantum_state = prepare_amplitude_state(flat_vector)
    
    return {
        "method": "JQPIE",
        "truncation_factor": truncation_factor,
        "quantum_state": quantum_state,
        "reconstructed_image": reconstructed_image
    }
