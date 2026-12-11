# src/pipeline/base.py

"""
Base Object-Oriented Hybrid Quantum Image Preparation Encoder.
Provides common properties such as reconstructed image (.image / .reconstructed_image),
PSNR (.psnr), SSIM (.ssim), quantum circuit (.circuit), and quantum state representation.
"""

import numpy as np
from qiskit import QuantumCircuit
from src.metrics.quality import compute_psnr, compute_ssim


class BaseHybridEncoder:
    """
    Abstract base class for hybrid quantum image preparation encoders (e.g., JQPIE, QF-JQPIE).
    """

    def __init__(self, original_image: np.ndarray, method: str, truncation_factor: int = 5):
        """
        Initialize the hybrid encoder.

        Parameters
        ----------
        original_image : np.ndarray
            Input 2D grayscale image.
        method : str
            Name of the encoding method.
        truncation_factor : int
            Truncation factor r (retains 2^r coefficients, default: 5).
        """
        if not isinstance(original_image, np.ndarray) or original_image.ndim != 2:
            raise ValueError("Input image must be a 2D NumPy ndarray.")
        
        self.original_image = original_image.astype(np.float64)
        self._method = method
        self._truncation_factor = truncation_factor
        
        # Computed attributes to be populated by subclasses
        self._reconstructed_image = None
        self._quantum_state = None
        self._circuit = None

        # Execute encoding pipeline upon initialization
        self._encode()

    def _encode(self):
        """
        Internal encoding method to be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement _encode().")

    @property
    def method(self) -> str:
        """Returns the encoding method name."""
        return self._method

    @property
    def r(self) -> int:
        """Returns the truncation factor r."""
        return self._truncation_factor

    @property
    def truncation_factor(self) -> int:
        """Alias for truncation factor r."""
        return self._truncation_factor

    @property
    def reconstructed_image(self) -> np.ndarray:
        """Returns the classically reconstructed image after compression and truncation."""
        return self._reconstructed_image

    @property
    def image(self) -> np.ndarray:
        """
        Returns the reconstructed image ready for plotting via matplotlib (e.g., plt.imshow).
        """
        return self._reconstructed_image

    @property
    def quantum_state(self) -> dict:
        """Returns the quantum state representation dictionary."""
        return self._quantum_state

    @property
    def circuit(self) -> QuantumCircuit:
        """
        Returns the Qiskit QuantumCircuit representing the quantum image preparation circuit.
        """
        return self._circuit

    @property
    def psnr(self) -> float:
        """
        Returns the Peak Signal-to-Noise Ratio (PSNR) between original and reconstructed images.
        """
        if self._reconstructed_image is None:
            return 0.0
        return compute_psnr(self.original_image, self._reconstructed_image)

    @property
    def ssim(self) -> float:
        """
        Returns the Structural Similarity Index (SSIM) between original and reconstructed images.
        """
        if self._reconstructed_image is None:
            return 0.0
        return compute_ssim(self.original_image, self._reconstructed_image)

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} method='{self._method}' "
            f"r={self._truncation_factor} shape={self.original_image.shape} "
            f"PSNR={self.psnr:.2f}dB SSIM={self.ssim:.4f}>"
        )
