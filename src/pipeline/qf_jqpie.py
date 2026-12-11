# src/pipeline/qf_jqpie.py

"""
Object-Oriented QF-JQPIE Pipeline Implementation (Quantization-Free JQPIE).
"""

import numpy as np
from qiskit import QuantumCircuit
from src.jpeg.blocks import split_blocks, merge_blocks
from src.jpeg.dct import DCT8, IDCT8
from src.jpeg.zigzag import zigzag, inverse_zigzag, keep_by_r
from src.quantum.encoding import prepare_amplitude_state
from src.quantum.zigzag import quantum_zigzag_circuit
from src.pipeline.base import BaseHybridEncoder


class QFJQPIEEncoder(BaseHybridEncoder):
    """
    Quantization-Free JQPIE (QF-JQPIE) Encoder class.
    Performs block-wise DCT, zigzag reordering, coefficient truncation (no quantization),
    inverse operations, and builds the quantum state & circuit representation.
    """

    def __init__(self, original_image: np.ndarray, truncation_factor: int = 5):
        super().__init__(original_image, method="QF-JQPIE", truncation_factor=truncation_factor)

    def _encode(self):
        h, w = self.original_image.shape
        blocks = split_blocks(self.original_image, block_size=8)
        
        processed_blocks = []
        for block in blocks:
            # 1. DCT
            dct_block = DCT8(block)
            # 2. Zigzag & Truncation (no quantization)
            zz = zigzag(dct_block)
            trunc_zz = keep_by_r(zz, self._truncation_factor)
            # 3. Inverse zigzag & IDCT
            rec_dct = inverse_zigzag(trunc_zz)
            spatial_block = IDCT8(rec_dct)
            processed_blocks.append(spatial_block)
            
        self._reconstructed_image = merge_blocks(processed_blocks, (h, w), block_size=8)
        
        # Flatten for quantum amplitude encoding simulation
        flat_vector = self._reconstructed_image.flatten()
        self._quantum_state = prepare_amplitude_state(flat_vector)
        
        # Build composite / representation quantum circuit
        try:
            zigzag_qc = quantum_zigzag_circuit(r=self._truncation_factor)
            self._circuit = zigzag_qc
        except Exception:
            self._circuit = QuantumCircuit(int(np.ceil(np.log2(max(2, len(flat_vector))))))


# Backward compatibility function wrapper
def qf_jqpie_encode(image, truncation_factor=5):
    """
    Functional wrapper for QFJQPIEEncoder returning a dictionary (for backward compatibility).
    """
    encoder = QFJQPIEEncoder(image, truncation_factor=truncation_factor)
    return {
        "method": encoder.method,
        "truncation_factor": encoder.truncation_factor,
        "quantum_state": encoder.quantum_state,
        "reconstructed_image": encoder.reconstructed_image,
        "psnr": encoder.psnr,
        "ssim": encoder.ssim,
        "circuit": encoder.circuit
    }

