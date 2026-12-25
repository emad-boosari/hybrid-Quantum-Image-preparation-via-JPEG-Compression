from functools import cached_property

import numpy as np

from . import analysis, classical, metrics


class _Prepared:
    def __init__(self, image):
        self.original_image = classical.grayscale(image)
        self.original_image.setflags(write=False)
        self._blocks = classical.blocks(self.original_image)
        self.num_qubits = 6 + (len(self._blocks)-1).bit_length()

    def _configure(self, r, coefficients, fidelity):
        self.r = r
        self.coefficients = coefficients
        self.coefficients.setflags(write=False)
        self.k = coefficients.shape[1]
        self.loading_qubits = self.num_qubits - 6 + (6 if r is None else r)
        self.compression_ratio = 64 / self.k
        self.normalization = float(np.linalg.norm(coefficients))
        if not self.normalization:
            raise ValueError("An all-zero image has no normalized QPIE state")
        self.fidelity = fidelity
        self.trace_distance = float(np.sqrt(1-fidelity))

    @cached_property
    def circuit(self):
        from .quantum import prepare
        return prepare(self.coefficients, self.num_qubits, self.r)

    @cached_property
    def statevector(self):
        from qiskit.quantum_info import Statevector
        return Statevector.from_instruction(self.circuit)

    @cached_property
    def image(self):
        data = self._blocks if self.r is None else classical.reconstruct(self.coefficients)
        result = classical.pixels(data, self.original_image.shape)
        result.setflags(write=False)
        return result

    def simulated_image(self):
        """Undo global phase via positive DC sum before cropping and rounding."""
        data = self.statevector.data[:self._blocks.size]
        aligned = data * np.exp(-1j*np.angle(data.sum()))
        return classical.pixels(aligned.real * self.normalization, self.original_image.shape)

    @cached_property
    def psnr(self):
        return metrics.psnr(self.original_image, self.image)

    @cached_property
    def ssim(self):
        return metrics.ssim(self.original_image, self.image)

    def resources(self, *, transpiled=False):
        if transpiled:
            from .quantum import measured_resources
            return measured_resources(self.circuit)
        return analysis.estimate(self.num_qubits, self.r)

    def summary(self):
        return dict(method=type(self).__name__, shape=self.original_image.shape,
                    blocks=len(self._blocks), r=self.r, k=self.k,
                    compression_ratio=self.compression_ratio, num_qubits=self.num_qubits,
                    loading_qubits=self.loading_qubits, psnr=self.psnr, ssim=self.ssim,
                    fidelity=self.fidelity, trace_distance=self.trace_distance)

    def draw(self, output="text", **kwargs):
        return self.circuit.draw(output=output, **kwargs)

    def show(self):
        from matplotlib import pyplot as plt
        fig, axes = plt.subplots(1, 2, constrained_layout=True)
        for ax, title, data in zip(axes, ["Original", type(self).__name__],
                                   [self.original_image, self.image]):
            ax.imshow(data, cmap="gray", vmin=0, vmax=255)
            ax.set_title(title)
            ax.axis("off")
        return fig


class QPIE(_Prepared):
    """Direct amplitude loading in the same padded block order as JQPIE."""
    def __init__(self, image):
        super().__init__(image)
        self._configure(None, self._blocks.reshape(-1, 64), 1.0)


class JQPIE(_Prepared):
    """Use a fixed r (default 5) or select the smallest r meeting min_fidelity."""

    @cached_property
    def decompressed_statevector(self):
        """Simulate only decompression from the ideal output of the loader."""
        from qiskit.quantum_info import Statevector
        from .quantum import decompression

        # High bits select a block. Unused addresses and frequencies stay zero.
        initial = np.zeros((2**(self.num_qubits-6), 64), dtype=complex)
        initial[:len(self.coefficients), :self.k] = self.coefficients / self.normalization
        return Statevector(initial.ravel()).evolve(decompression(self.r), qargs=list(range(6)))

    def __init__(self, image, r=None, *, min_fidelity=None):
        if r is not None and min_fidelity is not None:
            raise ValueError("Specify only one of r and min_fidelity")
        if r is not None and (not isinstance(r, (int, np.integer)) or r not in analysis.IZ):
            raise ValueError("r must be 2, 3, 4 or 5")
        super().__init__(image)
        z = classical.transform(self._blocks)
        scores = analysis.fidelities(z)
        if min_fidelity is not None:
            r = analysis.choose_r(scores, min_fidelity)
        r = 5 if r is None else int(r)
        self._configure(r, z[:, :2**r].copy(), scores[r])
