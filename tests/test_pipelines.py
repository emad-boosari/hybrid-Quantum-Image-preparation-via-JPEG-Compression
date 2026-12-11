# tests/test_pipelines.py

"""
Unit tests for the object-oriented hybrid_encoder API and JQPIE / QF-JQPIE pipelines.
"""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from src.pipeline import hybrid_encoder, quantum_encoder, JQPIEEncoder, QFJQPIEEncoder


def test_hybrid_encoder_oop_jqpie():
    # Create an 16x16 dummy image with pixel values
    img = np.random.randint(0, 256, size=(16, 16), dtype=np.uint8)
    encoder = hybrid_encoder(img, method="JQPIE", r=3)
    
    assert isinstance(encoder, JQPIEEncoder)
    assert encoder.method == "JQPIE"
    assert encoder.r == 3
    assert encoder.truncation_factor == 3
    assert isinstance(encoder.image, np.ndarray)
    assert encoder.image.shape == (16, 16)
    assert isinstance(encoder.circuit, QuantumCircuit)
    assert isinstance(encoder.psnr, float)
    assert isinstance(encoder.ssim, float)
    assert "quantum_state" in encoder.quantum_state


def test_hybrid_encoder_oop_qf_jqpie():
    img = np.random.randint(0, 256, size=(16, 16), dtype=np.uint8)
    encoder = hybrid_encoder(img, method="QF-JQPIE", r=4)
    
    assert isinstance(encoder, QFJQPIEEncoder)
    assert encoder.method == "QF-JQPIE"
    assert encoder.r == 4
    assert isinstance(encoder.image, np.ndarray)
    assert encoder.image.shape == (16, 16)
    assert isinstance(encoder.circuit, QuantumCircuit)
    assert isinstance(encoder.psnr, float)
    assert isinstance(encoder.ssim, float)


def test_invalid_method():
    img = np.zeros((8, 8), dtype=np.uint8)
    with pytest.raises(ValueError):
        hybrid_encoder(img, method="UNKNOWN")


def test_legacy_quantum_encoder():
    img = np.random.randint(0, 256, size=(16, 16), dtype=np.uint8)
    result = quantum_encoder(img, method="JQPIE", truncation_factor=3)
    assert result["method"] == "JQPIE"
    assert "psnr" in result
    assert "ssim" in result
    assert "circuit" in result

