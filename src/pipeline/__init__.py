# src/pipeline/__init__.py

"""
Hybrid Quantum Image Preparation pipelines.
"""

import numpy as np
from .jqpie import jqpie_encode
from .qf_jqpie import qf_jqpie_encode


def quantum_encoder(classical_image, method="JQPIE", truncation_factor=5):
    """
    Main API for encoding digital images into quantum states via JPEG compression.

    Parameters
    ----------
    classical_image : np.ndarray
        Input 2D grayscale image (dimensions must be divisible by 8).
    method : str
        Compression method: "JQPIE" or "QF-JQPIE".
    truncation_factor : int
        Truncation factor r (retains 2^r coefficients, default: 5).

    Returns
    -------
    dict
        Encoding results containing quantum state representation, reconstruction, and metadata.
    """
    method_upper = method.upper()
    if method_upper == "JQPIE":
        return jqpie_encode(classical_image, truncation_factor=truncation_factor)
    elif method_upper in ["QF-JQPIE", "QF_JQPIE"]:
        return qf_jqpie_encode(classical_image, truncation_factor=truncation_factor)
    else:
        raise ValueError(f"Unknown encoding method '{method}'. Supported methods: 'JQPIE', 'QF-JQPIE'.")


__all__ = [
    "quantum_encoder",
    "jqpie_encode",
    "qf_jqpie_encode",
]
