"""
Exact reference solver.

Ground states are obtained by the Lanczos algorithm for extremal eigenpairs,
via scipy.sparse.linalg.eigsh (which implements the implicitly restarted
Lanczos method for Hermitian operators). This is the standard classical
"iterative ground-state solver for extremal eigenpairs" and provides the exact
labels we benchmark the measurement-based pipeline against.

Exact expectation values are computed directly from the statevector and used
only as ground truth; the learning pipeline never sees them.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse.linalg as spla

from hamiltonians import build_tfim, single_site_op, two_site_op


def ground_state(x: np.ndarray):
    """Return (energy, statevector) of the ground state of H(x) via Lanczos."""
    H = build_tfim(x)
    # k=1 lowest eigenpair; 'SA' = smallest algebraic. eigsh runs Lanczos.
    vals, vecs = spla.eigsh(H, k=1, which="SA", maxiter=5000, tol=0)
    psi = vecs[:, 0]
    psi = psi / np.linalg.norm(psi)
    return float(vals[0]), psi


def expval(psi: np.ndarray, op) -> float:
    return float(np.real(np.vdot(psi, op @ psi)))


def zz_correlations(x: np.ndarray, psi: np.ndarray | None = None) -> np.ndarray:
    """Full matrix C[i, j] = <Z_i Z_j> for the ground state of H(x)."""
    n = len(x)
    if psi is None:
        _, psi = ground_state(x)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            if i == j:
                C[i, j] = 1.0
            else:
                op = two_site_op(n, i, j, "Z", "Z")
                C[i, j] = C[j, i] = expval(psi, op)
    return C


def order_parameter(x: np.ndarray, psi: np.ndarray | None = None) -> float:
    """Global ferromagnetic order parameter.

    O(x) = (2 / (n(n-1))) sum_{i<j} <Z_i Z_j>  in roughly [0, 1].
    Near 1 in the ordered (small-field) phase, near 0 in the disordered phase.
    """
    C = zz_correlations(x, psi)
    n = len(x)
    iu = np.triu_indices(n, k=1)
    return float(np.mean(C[iu]))


def nn_correlations(x: np.ndarray, psi: np.ndarray | None = None) -> np.ndarray:
    """Vector of nearest-neighbor correlations <Z_i Z_{i+1}>, length n-1."""
    n = len(x)
    if psi is None:
        _, psi = ground_state(x)
    out = np.zeros(n - 1)
    for i in range(n - 1):
        out[i] = expval(psi, two_site_op(n, i, i + 1, "Z", "Z"))
    return out
