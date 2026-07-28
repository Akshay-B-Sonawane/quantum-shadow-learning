"""
Classical shadows via random single-qubit Pauli measurements.

Protocol (Huang, Kueng, Preskill, "Predicting many properties of a quantum
system from very few measurements," Nature Physics 16, 1050 (2020)):

For each snapshot we pick a random measurement basis b_q in {X, Y, Z} for every
qubit q, measure, and record the +/-1 outcomes s_q. A single snapshot yields an
unbiased single-shot estimator of any Pauli observable P = tensor_q P_q:

    est(P) = prod_{q : P_q != I} [ 3 * s_q  if b_q == P_q  else 0 ].

Averaging over M snapshots gives an unbiased estimate of <P>. The number of
snapshots needed to estimate a k-local Pauli to fixed accuracy scales like
3^k / eps^2, independent of system size. This module simulates that
measurement data from an exact statevector so the rest of the pipeline can
learn from realistic, finite-shot measurement records.
"""

from __future__ import annotations
import numpy as np

# Basis codes.
_X, _Y, _Z = 0, 1, 2
_H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)
_SDG = np.array([[1, 0], [0, -1j]], dtype=complex)
# Rotations mapping the +1 (resp. -1) eigenstate of the measured Pauli to |0> (|1>).
_ROT = {
    _X: _H,                 # measure X
    _Y: _H @ _SDG,          # measure Y
    _Z: np.eye(2, dtype=complex),   # measure Z
}


def _apply_1q(psi_tensor: np.ndarray, gate: np.ndarray, q: int) -> np.ndarray:
    """Apply a 2x2 gate to qubit q of a statevector reshaped to (2,)*n.

    tensordot places the new (contracted) axis at position 0; moveaxis returns
    it to position q so the qubit ordering is preserved for all q.
    """
    return np.moveaxis(np.tensordot(gate, psi_tensor, axes=([1], [q])), 0, q)


def collect_shadows(psi: np.ndarray, n: int, n_snap: int,
                    rng: np.random.Generator | None = None):
    """Simulate `n_snap` random-Pauli snapshots of the state `psi`.

    Returns
    -------
    bases : int array (n_snap, n) with values in {0:X, 1:Y, 2:Z}
    signs : int8 array (n_snap, n) with values in {+1, -1}
    """
    rng = np.random.default_rng() if rng is None else rng
    bases = rng.integers(0, 3, size=(n_snap, n))
    signs = np.empty((n_snap, n), dtype=np.int8)
    dims = (2,) * n
    for m in range(n_snap):
        t = psi.reshape(dims).copy()
        for q in range(n):
            t = _apply_1q(t, _ROT[int(bases[m, q])], q)
        probs = np.abs(t.reshape(-1)) ** 2
        probs = probs / probs.sum()
        idx = rng.choice(probs.size, p=probs)
        bits = (idx >> np.arange(n - 1, -1, -1)) & 1        # MSB is qubit 0
        signs[m] = 1 - 2 * bits.astype(np.int8)             # bit 0 -> +1, 1 -> -1
    return bases, signs


def estimate_pauli(bases: np.ndarray, signs: np.ndarray, support: dict) -> float:
    """Estimate <P> for a Pauli P specified as {qubit: 'X'|'Y'|'Z'}."""
    code = {"X": _X, "Y": _Y, "Z": _Z}
    qs = list(support.keys())
    want = np.array([code[support[q]] for q in qs])
    match = np.all(bases[:, qs] == want[None, :], axis=1)      # snapshots usable
    contrib = np.prod(3 * signs[:, qs], axis=1) * match         # single-shot ests
    return float(contrib.mean())


def estimate_zz_matrix(bases, signs, n):
    """Estimate the full <Z_i Z_j> matrix from shadow data."""
    C = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            C[i, j] = C[j, i] = estimate_pauli(bases, signs, {i: "Z", j: "Z"})
    return C


def estimate_order_parameter(bases, signs, n) -> float:
    C = estimate_zz_matrix(bases, signs, n)
    iu = np.triu_indices(n, k=1)
    return float(np.mean(C[iu]))
