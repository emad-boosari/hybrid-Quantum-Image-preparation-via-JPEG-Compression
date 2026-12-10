# src/quantum/dct.py

"""
Quantum Discrete Cosine Transform (DCT) Utilities using Qiskit.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def _dct_matrix(n):
    """Compute 1D DCT-II matrix of size n."""
    matrix = np.zeros((n, n))
    for k in range(n):
        for i in range(n):
            val = np.cos(np.pi * k * (2 * i + 1) / (2 * n))
            if k == 0:
                matrix[k, i] = val * np.sqrt(1.0 / n)
            else:
                matrix[k, i] = val * np.sqrt(2.0 / n)
    return matrix


def quantum_dct_circuit(num_qubits):
    """
    Build quantum Discrete Cosine Transform (DCT) circuit for 2^num_qubits states.
    
    Parameters
    ----------
    num_qubits : int
        Number of qubits.
        
    Returns
    -------
    QuantumCircuit
        Qiskit QuantumCircuit implementing DCT unitary.
    """
    N = 2**num_qubits
    # Build 8x8 or N x N DCT operator
    if N == 8:
        from src.jpeg.dct import _dct8_matrix
        D = _dct8_matrix()
    else:
        D = _dct_matrix(N)
        
    qc = QuantumCircuit(num_qubits, name="QuantumDCT")
    qc.unitary(Operator(D), range(num_qubits), label="DCT")
    return qc


def quantum_idct_circuit(num_qubits):
    """
    Build quantum Inverse Discrete Cosine Transform (IDCT) circuit.
    
    Parameters
    ----------
    num_qubits : int
        Number of qubits.
        
    Returns
    -------
    QuantumCircuit
        Qiskit QuantumCircuit implementing Inverse DCT unitary.
    """
    N = 2**num_qubits
    if N == 8:
        from src.jpeg.dct import _dct8_matrix
        D = _dct8_matrix()
    else:
        D = _dct_matrix(N)
        
    ID = D.T
    qc = QuantumCircuit(num_qubits, name="QuantumIDCT")
    qc.unitary(Operator(ID), range(num_qubits), label="IDCT")
    return qc
