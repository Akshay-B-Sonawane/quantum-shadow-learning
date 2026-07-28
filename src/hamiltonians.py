"""
Disordered transverse-field Ising model (TFIM) on an open 1D chain.

We study a parameterized family of Hamiltonians

    H(x) = - sum_{i=0}^{n-2} Z_i Z_{i+1}  -  sum_{i=0}^{n-1} x_i X_i,

where the vector x = (x_0, ..., x_{n-1}) of local transverse fields is the
"control" that indexes a physical system. Each x gives a different ground
state |psi(x)>. The learning task is to predict ground-state properties as a
function of x from a limited number of quantum measurements.

This is the small-scale, self-contained analogue of the Hamiltonian family
used in Huang et al., "Provably efficient machine learning for quantum
many-body problems," Science 377, eabk3333 (2022).
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp

# Single-qubit Pauli matrices.
I2 = sp.identity(2, format="csr", dtype=complex)
X = sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
Y = sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
Z = sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def _kron_list(mats):
    out = mats[0]
    for m in mats[1:]:
        out = sp.kron(out, m, format="csr")
    return out


def single_site_op(n: int, site: int, pauli: str) -> sp.csr_matrix:
    """Operator that applies `pauli` on `site` and identity elsewhere."""
    mats = [I2] * n
    mats[site] = PAULI[pauli]
    return _kron_list(mats)


def two_site_op(n: int, i: int, j: int, pi: str, pj: str) -> sp.csr_matrix:
    mats = [I2] * n
    mats[i] = PAULI[pi]
    mats[j] = PAULI[pj]
    return _kron_list(mats)


def build_tfim(x: np.ndarray) -> sp.csr_matrix:
    """Build the sparse Hamiltonian H(x) for the disordered TFIM.

    Parameters
    ----------
    x : array of shape (n,)
        Per-site transverse field strengths.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    dim = 2 ** n
    H = sp.csr_matrix((dim, dim), dtype=complex)
    # Ferromagnetic ZZ couplings (fixed, unit strength).
    for i in range(n - 1):
        H = H - two_site_op(n, i, i + 1, "Z", "Z")
    # Site-dependent transverse fields.
    for i in range(n):
        H = H - x[i] * single_site_op(n, i, "X")
    return H.tocsr()


def sample_fields(n: int, n_samples: int, low: float = 0.2, high: float = 2.0,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Draw a batch of field vectors x uniformly from [low, high]^n."""
    rng = np.random.default_rng() if rng is None else rng
    return rng.uniform(low, high, size=(n_samples, n))
