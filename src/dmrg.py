"""
Tensor-network ground-state solver.

We build a matrix product operator (MPO) for the disordered TFIM and find its
ground state with two-site DMRG (density matrix renormalization group) as
implemented in quimb. DMRG optimizes a matrix product state (MPS) ansatz and is
the workhorse for 1D many-body ground states. Because the MPS representation is
compact for gapped 1D systems, DMRG reaches chain lengths far beyond exact
diagonalization and provides ground-state labels for the larger-system
experiments, as well as a cross-check of the exact solver at small n.
"""

from __future__ import annotations
import numpy as np
import quimb as qu
import quimb.tensor as qtn

_Z = qu.pauli("Z")
_X = qu.pauli("X")


def build_mpo(x: np.ndarray):
    """MPO for H(x) = -sum_i Z_i Z_{i+1} - sum_i x_i X_i."""
    n = len(x)
    B = qtn.SpinHam1D(S=1 / 2, cyclic=False)
    B += -1.0, _Z, _Z                      # -Z_i Z_{i+1} on every bond
    for i in range(n):
        B[i] += -float(x[i]), _X           # site-dependent transverse field
    return B.build_mpo(n)


def dmrg_ground_state(x: np.ndarray,
                      bond_dims=(20, 40, 60, 80, 100, 100, 100, 100),
                      cutoff=1e-13, tol=1e-11):
    """Return (energy, MPS) for the ground state of H(x) via two-site DMRG.

    The schedule ramps the bond dimension and then holds it for several extra
    sweeps, which is needed for robust convergence in the ordered phase where
    the two lowest states become nearly degenerate for long chains.
    """
    mpo = build_mpo(x)
    dmrg = qtn.DMRG2(mpo, bond_dims=list(bond_dims), cutoffs=cutoff)
    dmrg.solve(tol=tol, verbosity=0)
    return float(dmrg.energy), dmrg.state


def _full_zz(mps, i, j) -> float:
    """Full <Z_i Z_j> (not the connected correlation) for a normalized MPS."""
    ket = mps.gate(_Z, i, contract=True).gate(_Z, j, contract=True)
    return float(np.real((mps.H & ket) ^ all))


def zz_matrix_from_mps(mps, n) -> np.ndarray:
    """Full <Z_i Z_j> matrix from an MPS ground state.

    We use the full correlation to match the definitions in the exact and
    shadow estimators. The connected correlation would vanish whenever DMRG
    converges into a symmetry-broken ordered state, which happens for long
    chains, so it is not the right quantity here.
    """
    psi = mps.copy()
    psi.normalize()
    C = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            C[i, j] = C[j, i] = _full_zz(psi, i, j)
    return C


def order_parameter_from_mps(mps, n) -> float:
    C = zz_matrix_from_mps(mps, n)
    iu = np.triu_indices(n, k=1)
    return float(np.mean(C[iu]))
