# src/quantum/encoding.py

"""
Quantum state preparation and amplitude encoding utilities using Qiskit.
"""

import numpy as np


def prepare_amplitude_state(vector):
    """
    Prepare normalized vector as quantum state amplitudes.
    
    Parameters
    ----------
    vector : np.ndarray
        Flat coefficient vector.
        
    Returns
    -------
    dict
        State amplitudes or Qiskit quantum circuit representation.
    """
    norm = np.linalg.norm(vector)
    if norm > 0:
        normalized = vector / norm
    else:
        normalized = vector
    return {
        "normalized_vector": normalized,
        "norm": float(norm),
        "num_qubits": int(np.ceil(np.log2(max(len(vector), 1))))
    }
