"""Paper v6 analytical model. No circuit synthesis or simulation."""
import numpy as np

# Inverse zigzag (single-qubit gates, CX, depth) from the appendix.
IZ = {2: (18, 15, 24), 3: (63, 48, 78), 4: (251, 183, 309), 5: (609, 454, 792)}


def fidelities(z):
    energy = np.cumsum(np.sum(z*z, axis=0))
    if not energy[-1]:
        raise ValueError("An all-zero image has no normalized QPIE state")
    return {r: float(energy[2**r-1] / energy[-1]) for r in IZ}


def choose_r(scores, minimum):
    if not 0 <= minimum <= 1:
        raise ValueError("min_fidelity must be in [0, 1]")
    for r in IZ:
        if scores[r] >= minimum:
            return r
    raise ValueError("No supported r meets min_fidelity")


def estimate(n, r=None):
    """Empirical loading model extrapolated outside 4..12 active qubits."""
    m = n if r is None else n - 6 + r
    u, cx, depth = 2**m - 1, 2**m - m - 1, 2**(m+1) - 2*m - 1
    if r is not None:
        a, b, d = IZ[r]
        u, cx, depth = u+a+66, cx+b+36, depth+d+35
    return dict(loading_qubits=m, single=u, cx=cx, depth_bound=depth, gates=u+cx)


def reductions(n, r):
    direct, compressed = estimate(n), estimate(n, r)
    return {k: 100*(1-compressed[k]/direct[k]) for k in ("single", "cx", "depth_bound", "gates")}
