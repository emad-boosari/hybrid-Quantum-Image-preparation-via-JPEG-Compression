# src/pipeline/jqpie.py

"""
Object-Oriented JQPIE Pipeline Implementation.
"""

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import StatePreparation
from src.jpeg.blocks import split_blocks, merge_blocks
from src.jpeg.dct import DCT8, IDCT8
from src.jpeg.quantization import quantize, dequantize
from src.jpeg.zigzag import zigzag, inverse_zigzag, keep_by_r
from src.quantum.encoding import prepare_amplitude_state
from src.quantum.zigzag import quantum_zigzag_circuit
from src.quantum.dct import quantum_dct_circuit
from src.pipeline.base import BaseHybridEncoder


class JQPIEEncoder(BaseHybridEncoder):
    """
    JPEG-Assisted QPIE (JQPIE) Encoder class.
    Performs block-wise DCT, JPEG quantization, zigzag reordering, coefficient truncation,
    inverse operations for classical reconstruction, and builds the quantum state & circuit representation.
    """

    def __init__(self, original_image: np.ndarray, truncation_factor: int = 5):
        super().__init__(original_image, method="JQPIE", truncation_factor=truncation_factor)

    def _encode(self):
        h, w = self.original_image.shape
        blocks = split_blocks(self.original_image, block_size=8)
        
        processed_blocks = []
        for block in blocks:
            # 1. DCT
            dct_block = DCT8(block)
            # 2. Quantization
            q_block = quantize(dct_block)
            # 3. Zigzag & Truncation (keeping 2^truncation_factor coefficients)
            zz = zigzag(q_block)
            trunc_zz = keep_by_r(zz, self._truncation_factor)
            # 4. Inverse zigzag & Dequantization for classical reconstruction check
            rec_q_block = inverse_zigzag(trunc_zz)
            deq_block = dequantize(rec_q_block)
            spatial_block = IDCT8(deq_block)
            processed_blocks.append(spatial_block)
            
        self._reconstructed_image = merge_blocks(processed_blocks, (h, w), block_size=8)
        
        # Flatten for quantum amplitude encoding simulation
        flat_vector = self._reconstructed_image.flatten()
        norm_val = np.linalg.norm(flat_vector)
        self._quantum_state = prepare_amplitude_state(flat_vector)
        
        # Build composite / representation quantum circuit:
        # State preparation -> Quantum Zigzag transform -> 2D Quantum DCT steps
        try:
            total_elements = len(flat_vector)
            n_qubits = int(np.ceil(np.log2(max(2, total_elements))))
            
            # Create a clean composite circuit
            qc = QuantumCircuit(n_qubits, name="JQPIE_Composite")
            
            # 1. State preparation of reconstructed classical image amplitudes
            if norm_val > 0:
                normalized_psi = flat_vector / norm_val
                qc.append(StatePreparation(normalized_psi), range(n_qubits))
            
            # 2. Quantum Zigzag transform circuit (if r <= n_qubits)
            if 2 <= self._truncation_factor <= n_qubits:
                zigzag_qc = quantum_zigzag_circuit(r=self._truncation_factor)
                qc.append(zigzag_qc, range(self._truncation_factor))
                
            # 3. Quantum 2D DCT across 8x8 blocks (3 qubits per dimension, 6 qubits total per 8x8 block)
            if n_qubits >= 6:
                qdct = quantum_dct_circuit(3).to_gate(label="QDCT")
                # Apply 2D DCT on block data qubits (sub-blocks)
                for block_idx in range(total_elements // 64):
                    base_q = block_idx * 6
                    if base_q + 5 < n_qubits:
                        qc.append(qdct, [base_q, base_q+1, base_q+2])
                        qc.append(qdct, [base_q+3, base_q+4, base_q+5])
                        
            self._circuit = qc
        except Exception:
            self._circuit = quantum_zigzag_circuit(r=self._truncation_factor)


# Backward compatibility function wrapper
def jqpie_encode(image, truncation_factor=5):
    """
    Functional wrapper for JQPIEEncoder returning a dictionary (for backward compatibility).
    """
    encoder = JQPIEEncoder(image, truncation_factor=truncation_factor)
    return {
        "method": encoder.method,
        "truncation_factor": encoder.truncation_factor,
        "quantum_state": encoder.quantum_state,
        "reconstructed_image": encoder.reconstructed_image,
        "psnr": encoder.psnr,
        "ssim": encoder.ssim,
        "circuit": encoder.circuit
    }


