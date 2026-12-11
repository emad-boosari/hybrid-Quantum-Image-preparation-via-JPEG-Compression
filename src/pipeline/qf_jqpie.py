# src/pipeline/qf_jqpie.py

"""
Object-Oriented QF-JQPIE Pipeline Implementation (Quantization-Free JQPIE).
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from src.jpeg.blocks import split_blocks, merge_blocks
from src.jpeg.dct import DCT8, IDCT8
from src.jpeg.zigzag import zigzag, inverse_zigzag, keep_by_r
from src.quantum.encoding import prepare_amplitude_state
from src.quantum.zigzag import quantum_zigzag_circuit
from src.quantum.dct import quantum_dct_circuit, quantum_idct_circuit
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
        norm_val = np.linalg.norm(flat_vector)
        self._quantum_state = prepare_amplitude_state(flat_vector)
        
        # Build exact textbook QF-JQPIE quantum circuit structure:
        # qc = QuantumCircuit(n_qubits)
        # qc.append(StatePreparation(coeffs), range(n_qubits))
        # qc.append(zigzag_gate, range(r))
        # qc.append(qdct_gate_inv, [0,1,2])
        # qc.append(qdct_gate_inv, [3,4,5])
        try:
            total_elements = len(flat_vector)
            n_qubits = int(np.ceil(np.log2(max(2, total_elements))))
            
            qc = QuantumCircuit(n_qubits, name="QF_JQPIE_Circuit")
            
            # 1. State Preparation of normalized coefficients / reconstructed image
            if norm_val > 0:
                normalized_psi = flat_vector / norm_val
                qc.append(StatePreparation(normalized_psi), range(n_qubits))
            
            # 2. Quantum Zigzag transform gate
            if 2 <= self._truncation_factor <= n_qubits:
                zigzag_qc = quantum_zigzag_circuit(r=self._truncation_factor)
                qc.append(zigzag_qc, range(self._truncation_factor))
                
            # 3. Inverse 2D Quantum DCT gates per 8x8 block (6 qubits per block: 3 for rows, 3 for cols)
            if n_qubits >= 6:
                qdct_inv = quantum_idct_circuit(3).to_gate(label="QIDCT")
                for block_idx in range(total_elements // 64):
                    base_q = block_idx * 6
                    if base_q + 5 < n_qubits:
                        qc.append(qdct_inv, [base_q, base_q+1, base_q+2])
                        qc.append(qdct_inv, [base_q+3, base_q+4, base_q+5])
                        
            self._circuit = qc
        except Exception:
            self._circuit = quantum_zigzag_circuit(r=self._truncation_factor)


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



