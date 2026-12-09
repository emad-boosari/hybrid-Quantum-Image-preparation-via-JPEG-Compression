# tests/test_pipelines.py

"""
Unit tests for the quantum_encoder API and JQPIE / QF-JQPIE pipelines.
"""

import numpy as np
import pytest
from src.pipeline import quantum_encoder


def test_quantum_encoder_jqpie():
    # Create an 8x8 dummy image with pixel values divisible by block sizes
    img = np.random.randint(0, 256, size=(16, 16), dtype=np.uint8)
    result = quantum_encoder(img, method="JQPIE", truncation_factor=3)
    
    assert result["method"] == "JQPIE"
    assert result["truncation_factor"] == 3
    assert "quantum_state" in result
    assert "reconstructed_image" in result
    assert result["reconstructed_image"].shape == (16, 16)
    assert "num_qubits" in result["quantum_state"]


def test_quantum_encoder_qf_jqpie():
    img = np.random.randint(0, 256, size=(16, 16), dtype=np.uint8)
    result = quantum_encoder(img, method="QF-JQPIE", truncation_factor=4)
    
    assert result["method"] == "QF-JQPIE"
    assert result["truncation_factor"] == 4
    assert "quantum_state" in result
    assert "reconstructed_image" in result
    assert result["reconstructed_image"].shape == (16, 16)


def test_invalid_method():
    img = np.zeros((8, 8), dtype=np.uint8)
    with pytest.raises(ValueError):
        quantum_encoder(img, method="UNKNOWN")
