import unittest

import numpy as np
from qiskit.quantum_info import Operator, state_fidelity
from scipy.fft import dctn

from jqpie import JQPIE, QPIE
from jqpie.analysis import estimate
from jqpie.classical import ORDER, blocks, dct8_matrix, transform
from jqpie.quantum import inverse_zigzag


class TestPreparation(unittest.TestCase):
    def test_original_zigzag_sequences(self):
        for r, count, stages in [(2, 5, [2]), (3, 13, [2, 3]),
                                 (4, 36, [2, 3]), (5, 65, [2, 3, 4, 5])]:
            with self.subTest(r=r):
                qc = inverse_zigzag(r)
                self.assertEqual(qc.size(), count)
                labels = [op.operation.label for op in qc.data
                          if op.operation.name == "barrier"]
                self.assertEqual(labels, [f"r={s}" for s in stages])

    def test_permutations(self):
        for r in range(2, 6):
            k = 2**r
            actual = Operator(inverse_zigzag(r)).data[:, :k]
            np.testing.assert_allclose(actual, np.eye(64)[:, ORDER[:k]], atol=1e-12)

    def test_orthogonality_and_order(self):
        d = dct8_matrix()
        np.testing.assert_allclose(d.T @ d, np.eye(8), atol=1e-14)
        a = blocks(np.arange(16*16).reshape(16, 16))
        np.testing.assert_allclose(transform(a), dctn(a, axes=(1, 2), norm="ortho")
                                   .reshape(-1, 64)[:, ORDER], atol=1e-11)

    def test_three_paths(self):
        rng = np.random.default_rng(42)
        for shape in [(8, 8), (16, 16), (13, 19)]:
            image = rng.integers(0, 256, shape, dtype=np.uint8)
            direct = QPIE(image)
            np.testing.assert_array_equal(direct.simulated_image(), image)
            for r in range(2, 6):
                with self.subTest(shape=shape, r=r):
                    x = JQPIE(image, r)
                    partial = x.decompressed_statevector
                    self.assertNotIn("circuit", vars(x))
                    self.assertTrue(partial.equiv(x.statevector, atol=1e-9, rtol=1e-9))
                    self.assertEqual(x.circuit.data[0].operation.num_qubits, x.loading_qubits)
                    self.assertAlmostEqual(state_fidelity(x.statevector, direct.statevector),
                                           x.fidelity, places=10)
                    reference = dctn(blocks(image), axes=(-2, -1), norm="ortho")
                    reference.reshape(-1, 64)[:, ORDER[x.k:]] = 0
                    from scipy.fft import idctn
                    pixels = idctn(reference, axes=(-2, -1), norm="ortho").ravel()
                    target = np.zeros(2**x.num_qubits)
                    target[:pixels.size] = pixels / np.linalg.norm(pixels)
                    self.assertTrue(x.statevector.equiv(target, atol=1e-9, rtol=1e-9))
                    np.testing.assert_array_equal(x.simulated_image(), x.image)

    def test_lazy_and_adaptive(self):
        a = np.eye(8)*255
        x = JQPIE(a, r=4)
        self.assertEqual(JQPIE(a, min_fidelity=x.fidelity).r, 4)
        self.assertEqual(JQPIE(np.ones((8, 8)), min_fidelity=1).r, 2)
        x.summary()
        self.assertNotIn("circuit", vars(x))
        self.assertNotIn("statevector", vars(x))
        for kwargs in (dict(r=1), dict(r=4.5), dict(min_fidelity=1),
                       dict(r=3, min_fidelity=0.1)):
            with self.assertRaises(ValueError):
                JQPIE(a, **kwargs)
        for cls in (JQPIE, QPIE):
            with self.assertRaises(ValueError):
                cls(np.zeros_like(a))

    def test_estimates(self):
        for r, cx, depth in [(None, 4083, 8167), (2, 298, 554), (3, 586, 1118),
                             (4, 1232, 2371), (5, 2526, 4900)]:
            result = estimate(12, r)
            self.assertEqual((result["cx"], result["depth_bound"]), (cx, depth))
