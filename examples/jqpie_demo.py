# examples/jqpie_demo.py

"""
Example demonstration for JQPIE (JPEG-Assisted Quantum Pixel Information Encoding).
"""

import numpy as np
from src.pipeline import quantum_encoder
from src.quantum import quantum_zigzag_circuit, quantum_quantization_circuit


def run_jqpie_demo():
    print("=== JQPIE Pipeline Demonstration ===")

    # 1. Create a sample 16x16 grayscale test image
    np.random.seed(42)
    sample_image = np.random.randint(50, 200, size=(16, 16), dtype=np.uint8)
    print(f"Sample image shape: {sample_image.shape}")

    # 2. Run JQPIE encoding with truncation parameter r=3 (retains 2^3 = 8 coefficients per block)
    trunc_factor = 3
    print(f"\nRunning JQPIE encoder with truncation factor r = {trunc_factor}...")
    result = quantum_encoder(sample_image, method="JQPIE", truncation_factor=trunc_factor)

    print(f"Method: {result['method']}")
    print(f"Truncation Factor: {result['truncation_factor']}")
    print(f"Quantum State Norm: {result['quantum_state']['norm']:.4f}")
    print(f"Number of Qubits: {result['quantum_state']['num_qubits']}")
    print(f"Reconstructed Image Shape: {result['reconstructed_image'].shape}")

    # 3. Inspect Quantum Zigzag and Quantization Circuits
    qc_zz = quantum_zigzag_circuit(r=trunc_factor)
    qc_q = quantum_quantization_circuit()
    print(f"\nQuantum Zigzag Circuit (r={trunc_factor}) depth: {qc_zz.depth()}")
    print(f"Quantum Quantization Block-Encoding Circuit depth: {qc_q.depth()}")
    print("\nJQPIE Demo completed successfully!")


if __name__ == "__main__":
    run_jqpie_demo()
