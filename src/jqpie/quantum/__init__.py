"""Qiskit circuit construction. Low six bits are local pixel coordinates."""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation

from ..classical import dct8_matrix
from .inverse_zigzag import inverse_zigzag


def decompression(r):
    """Return the common six-qubit inverse zigzag and parallel IDCT stage."""
    circuit = inverse_zigzag(r)
    circuit.name = "Decompression"
    for start in (0, 3):
        circuit.unitary(dct8_matrix().T, range(start, start+3), label="IDCT")
    return circuit


def prepare(coefficients, n, r=None):
    circuit = QuantumCircuit(n, name="QPIE" if r is None else "JQPIE")
    width = 6 if r is None else r
    active = [*range(width), *range(6, n)]
    vector = np.zeros(2**len(active))
    vector[:coefficients.size] = coefficients.ravel()
    circuit.append(StatePreparation(vector / np.linalg.norm(vector)), active)
    if r is not None:
        circuit.compose(decompression(r), range(6), inplace=True)
    return circuit


def measured_resources(circuit):
    compiled = transpile(circuit, basis_gates=["u", "cx"], optimization_level=0)
    counts = compiled.count_ops()
    return dict(single=counts.get("u", 0), cx=counts.get("cx", 0),
                depth=compiled.depth(), gates=compiled.size())
