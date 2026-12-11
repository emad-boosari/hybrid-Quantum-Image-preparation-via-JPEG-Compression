# src/pipeline/__init__.py

"""
Hybrid Quantum Image Preparation pipelines.
Provides object-oriented encoders (JQPIEEncoder, QFJQPIEEncoder) and the main `hybrid_encoder` API.
"""

import numpy as np
from .base import BaseHybridEncoder
from .jqpie import JQPIEEncoder, jqpie_encode
from .qf_jqpie import QFJQPIEEncoder, qf_jqpie_encode


def hybrid_encoder(classical_image: np.ndarray, method: str = "JQPIE", r: int = 5, truncation_factor: int = None):
    """
    Main Object-Oriented API for encoding digital images into hybrid quantum states via JPEG compression.

    Parameters
    ----------
    classical_image : np.ndarray
        Input 2D grayscale image (dimensions must be divisible by 8).
    method : str
        Compression method: "JQPIE" or "QF-JQPIE".
    r : int
        Truncation factor r (retains 2^r coefficients per block, default: 5).
    truncation_factor : int, optional
        Alias for r.

    Returns
    -------
    BaseHybridEncoder
        An instance of JQPIEEncoder or QFJQPIEEncoder containing properties:
        - .circuit : Qiskit QuantumCircuit
        - .psnr : float
        - .ssim : float
        - .image : np.ndarray (ready for plt.imshow)
        - .reconstructed_image : np.ndarray
        - .quantum_state : dict
    """
    factor = truncation_factor if truncation_factor is not None else r
    method_upper = method.upper()

    if method_upper == "JQPIE":
        return JQPIEEncoder(classical_image, truncation_factor=factor)
    elif method_upper in ["QF-JQPIE", "QF_JQPIE"]:
        return QFJQPIEEncoder(classical_image, truncation_factor=factor)
    else:
        raise ValueError(f"Unknown encoding method '{method}'. Supported methods: 'JQPIE', 'QF-JQPIE'.")


# Backward compatibility alias
def quantum_encoder(classical_image: np.ndarray, method: str = "JQPIE", truncation_factor: int = 5):
    """
    Legacy functional wrapper returning a dictionary.
    """
    encoder = hybrid_encoder(classical_image, method=method, r=truncation_factor)
    return {
        "method": encoder.method,
        "truncation_factor": encoder.truncation_factor,
        "quantum_state": encoder.quantum_state,
        "reconstructed_image": encoder.reconstructed_image,
        "psnr": encoder.psnr,
        "ssim": encoder.ssim,
        "circuit": encoder.circuit
    }


__all__ = [
    "hybrid_encoder",
    "quantum_encoder",
    "BaseHybridEncoder",
    "JQPIEEncoder",
    "QFJQPIEEncoder",
    "jqpie_encode",
    "qf_jqpie_encode",
]

