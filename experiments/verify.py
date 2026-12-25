"""Small independent Qiskit check for each prefix, including measured IZ costs."""
import numpy as np
from qiskit.quantum_info import state_fidelity

from jqpie import JQPIE, QPIE
from jqpie.classical import grayscale
from jqpie.quantum import inverse_zigzag, measured_resources


def main():
    image = grayscale("data/Kodak/kodim01.png")[:16, :16]
    direct = QPIE(image)
    for r in range(2, 6):
        x = JQPIE(image, r)
        fidelity = state_fidelity(x.statevector, direct.statevector)
        np.testing.assert_allclose(fidelity, x.fidelity, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(x.image, x.simulated_image())
        iz = inverse_zigzag(r)
        print(r, f"F={fidelity:.10f}", "IZ logical", iz.size(), measured_resources(iz))


if __name__ == "__main__":
    main()
