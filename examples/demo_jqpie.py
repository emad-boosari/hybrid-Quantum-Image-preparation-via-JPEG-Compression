# examples/demo_jqpie.py

"""
Demonstration script for JQPIE and QF-JQPIE hybrid quantum image preparation pipelines.
"""

import numpy as np
import matplotlib.pyplot as plt
from src.pipeline import quantum_encoder
from src.quantum import quantum_zigzag_circuit, quantum_quantization_circuit, quantum_dct_circuit


def run_demo():
    print("=== Hybrid Quantum Image Preparation via JPEG Compression (JQPIE / QF-JQPIE) ===")

    # 1. Create a synthetic test image (16x16 pixels, grayscale 0-255)
    np.random.seed(42)
    sample_image = np.random.randint(50, 200, size=(16, 16), dtype=np.uint8)
    print(f"Generated sample image of shape {sample_image.shape}")

    # 2. Test JQPIE encoding with truncation parameter r=3 (retains 2^3 = 8 coefficients per block)
    trunc_factor = 3
    print(f"\n--- Running JQPIE encoding (truncation factor r={trunc_factor}) ---")
    jqpie_result = quantum_encoder(sample_image, method="JQPIE", truncation_factor=trunc_factor)
    
    print(f"Method: {jqpie_result['method']}")
    print(f"Truncation Factor: {jqpie_result['truncation_factor']}")
    print(f"Quantum State Norm: {jqpie_result['quantum_state']['norm']:.4f}")
    print(f"Number of Qubits: {jqpie_result['quantum_state']['num_qubits']}")
    print(f"Reconstructed Image Shape: {jqpie_result['reconstructed_image'].shape}")

    # 3. Test QF-JQPIE encoding with truncation parameter r=4 (retains 2^4 = 16 coefficients)
    print(f"\n--- Running QF-JQPIE encoding (truncation factor r=4) ---")
    qf_result = quantum_encoder(sample_image, method="QF-JQPIE", truncation_factor=4)
    
    print(f"Method: {qf_result['method']}")
    print(f"Truncation Factor: {qf_result['truncation_factor']}")
    print(f"Quantum State Norm: {qf_result['quantum_state']['norm']:.4f}")
    print(f"Number of Qubits: {qf_result['quantum_state']['num_qubits']}")
    print(f"Reconstructed Image Shape: {qf_result['reconstructed_image'].shape}")

    # 4. Demonstrate Quantum Building Blocks (Zigzag, Quantization, DCT)
    print("\n--- Testing Quantum Building Blocks ---")
    
    # Quantum Zigzag Circuit for r=3 (3 qubits)
    qc_zz = quantum_zigzag_circuit(r=3)
    print(f"Quantum Zigzag Circuit (r=3) Qubits: {qc_zz.num_qubits}, Depth: {qc_zz.depth()}")

    # Quantum Quantization Circuit (Block-encoded)
    qc_q = quantum_quantization_circuit()
    print(f"Quantum Quantization Circuit Qubits: {qc_q.num_qubits}, Depth: {qc_q.depth()}")

    # Quantum DCT Circuit (3 qubits for 8x8 block dimension)
    qc_dct = quantum_dct_circuit(num_qubits=3)
    print(f"Quantum DCT Circuit Qubits: {qc_dct.num_qubits}, Depth: {qc_dct.depth()}")

    print("\nDemo completed successfully!")


if __name__ == "__main__":
    run_demo()
