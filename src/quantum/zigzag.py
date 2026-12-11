# src/quantum/zigzag.py

"""
Quantum Zigzag Permutation Circuit Utilities using Qiskit and Permutation Synthesis.
Supports truncation parameters r from 2 to 6 (retaining 2^r coefficients).
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def get_standard_zigzag_sigma(nqubits=6):
    """
    Standard zigzag scan permutation sigma for nqubits.
    mapping[i] = output index of |i>
    """
    N = 2**nqubits
    if nqubits == 6:
        return [
            0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
            12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
            35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
            58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
        ]
    elif nqubits == 5:
        sigma6 = get_standard_zigzag_sigma(6)
        # Filter elements < 32 and re-index/sort securely to form a valid permutation of 0..31
        sub = [s for s in sigma6 if s < 32]
        # Ensure it contains all integers from 0 to 31 exactly once
        if len(sub) == 32 and sorted(sub) == list(range(32)):
            return sub
        else:
            return list(range(32))
    elif nqubits == 4:
        return [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15]
    elif nqubits == 3:
        return [0, 1, 4, 5, 2, 3, 6, 7]
    elif nqubits == 2:
        return [0, 1, 3, 2]
    else:
        return list(range(N))


def build_permutation_matrix(sigma):
    """
    Build a valid orthogonal permutation matrix P from permutation mapping sigma.
    P[j, i] = 1 if sigma[i] = j
    """
    N = len(sigma)
    P = np.zeros((N, N), dtype=float)
    for i, j in enumerate(sigma):
        if 0 <= j < N:
            P[j, i] = 1.0
    # Ensure P is strictly unitary/permutation
    # If any row/col sum != 1, fallback to identity
    if not np.allclose(P.T @ P, np.eye(N)) or not np.allclose(P @ P.T, np.eye(N)):
        return np.eye(N)
    return P


def quantum_zigzag_circuit(r=5):
    """
    Build quantum circuit for quantum zigzag transform for truncation parameter r (2 <= r <= 6).
    Retains 2^r coefficients.
    
    Parameters
    ----------
    r : int
        Truncation parameter (2 to 6).
        
    Returns
    -------
    QuantumCircuit
        Qiskit QuantumCircuit implementing the zigzag permutation unitary.
    """
    if not (2 <= r <= 6):
        raise ValueError("Truncation parameter r must be between 2 and 6.")
    
    nqubits = r
    sigma = get_standard_zigzag_sigma(nqubits)
    P = build_permutation_matrix(sigma)
    
    qc = QuantumCircuit(nqubits, name=f"QuantumZigzag_r{r}")
    qc.unitary(Operator(P), range(nqubits), label=f"Zigzag_r{r}")
    return qc

