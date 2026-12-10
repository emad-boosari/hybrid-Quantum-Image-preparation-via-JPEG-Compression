# src/quantum/quantization.py

"""
Quantum Quantization and Block-Encoding Utilities using Qiskit.
Based on LCU and UCRYGate multiplexed angle rotation for JPEG quantization matrices.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UCRYGate
from qiskit.quantum_info import Operator


def block_encode_diag_matrix(q_vals, alpha=None):
    """
    Build ancilla-major block-encoding circuit of diag(q_0, q_1, ..., q_{N-1}).
    Qubits: data = log2(N) qubits, ancilla = 1 qubit (MSB overall).
    Top-left block of the resulting unitary equals diag(q_vals) / alpha.

    Parameters
    ----------
    q_vals : np.ndarray
        Flat coefficient array (e.g., flattened quantization or DCT coefficients).
    alpha : float, optional
        Normalization factor. If None, max(abs(q_vals)) is used.

    Returns
    -------
    tuple
        (QuantumCircuit, alpha, normalized_values)
    """
    q_vals = np.asarray(q_vals, dtype=float)
    if alpha is None:
        alpha = float(np.max(np.abs(q_vals)))
    if alpha == 0:
        alpha = 1.0

    d = q_vals / alpha
    if np.any(np.abs(d) > 1 + 1e-12):
        raise ValueError("Choose alpha >= max |q_k| to ensure valid block encoding.")

    # Compute multiplexed angles on ancilla
    theta = 2 * np.arccos(np.clip(d, -1.0, 1.0))
    angles = -theta  # length N

    n_data = int(np.log2(len(q_vals)))
    if 2**n_data != len(q_vals):
        raise ValueError("Length of q_vals must be a power of 2.")

    data_qubits = list(range(n_data))
    anc = n_data
    qc = QuantumCircuit(n_data + 1, name="BlockEncode_Quantization")

    # Uniformly controlled Ry on ancilla controlled by data qubits
    ucry = UCRYGate(angles.tolist())
    qc.append(ucry, data_qubits + [anc])

    # Final Z on ancilla to yield canonical block form
    qc.z(anc)

    return qc, alpha, d


def quantum_quantization_circuit(Q_matrix=None, alpha=None, order="row"):
    """
    Build quantum block-encoded quantization circuit for an 8x8 quantization matrix Q.
    
    Parameters
    ----------
    Q_matrix : np.ndarray, optional
        8x8 quantization matrix. Defaults to standard JPEG luma quantization matrix.
    alpha : float, optional
        Normalization factor.
    order : str
        Flattening order ('row' or 'zigzag').
        
    Returns
    -------
    QuantumCircuit
        Qiskit QuantumCircuit implementing the quantization block-encoding.
    """
    if Q_matrix is None:
        # Standard JPEG luminance quantization matrix
        Q_matrix = np.array([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109,103, 77],
            [24, 35, 55, 64, 81, 104,113, 92],
            [49, 64, 78, 87, 103,121,120,101],
            [72, 92, 95, 98, 112,100,103, 99]
        ], dtype=float)

    if order == "row":
        q_vals = Q_matrix.flatten(order='C')
    elif order == "zigzag":
        # Standard zigzag ordering indices for 8x8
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
        flat = Q_matrix.flatten(order='C')
        q_vals = flat[ZIGZAG_ORDER]
    else:
        q_vals = Q_matrix.flatten(order='C')

    qc, alpha, d = block_encode_diag_matrix(q_vals, alpha=alpha)
    return qc
