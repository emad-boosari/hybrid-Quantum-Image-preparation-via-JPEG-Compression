# examples/qf_jqpie_demo.py

"""
Example demonstration for QF-JQPIE (Quantization-Free JPEG-Assisted QPIE).
"""

import numpy as np
from src.pipeline import quantum_encoder
from src.quantum import quantum_zigzag_circuit, quantum_dct_circuit


def run_qf_jqpie_demo():
    print("=== QF-JQPIE Pipeline Demonstration ===")

    # 1. Create a sample 16x16 grayscale test image
    np.random.seed(42)
    sample_image = np.random.randint(50, 200, size=(16, 16), dtype=np.uint8)
    print(f"Sample image shape: {sample_image.shape}")

    # 2. Run QF-JQPIE encoding with truncation parameter r=4 (retains 2^4 = 16 coefficients per block)
    trunc_factor = 4
    print(f"\nRunning QF-JQPIE encoder with truncation factor r = {trunc_factor}...")
    result = quantum_encoder(sample_image, method="QF-JQPIE", truncation_factor=trunc_factor)

    print(f"Method: {result['method']}")
    print(f"Truncation Factor: {result['truncation_factor']}")
    print(f"Quantum State Norm: {result['quantum_state']['norm']:.4f}")
    print(f"Number of Qubits: {result['quantum_state']['num_qubits']}")
    print(f"Reconstructed Image Shape: {result['reconstructed_image'].shape}")

    # 3. Inspect Quantum Zigzag and DCT Circuits
    qc_zz = quantum_zigzag_circuit(r=trunc_factor)
    qc_dct = quantum_dct_circuit(num_qubits=3)
    print(f"\nQuantum Zigzag Circuit (r={trunc_factor}) depth: {qc_zz.depth()}")
    print(f"Quantum DCT Circuit depth: {qc_dct.depth()}")
    print("\nQF-JQPIE Demo completed successfully!")


if __name__ == "__main__":
    run_qf_jqpie_demo()
