"""
Qiskit demonstration of the classical-shadow measurement primitive.

The rest of the project samples shadows from an exact statevector for speed.
This module runs the *same* protocol as a real quantum workflow in Qiskit: it
prepares the ground state on a circuit, applies a random single-qubit Pauli
basis change on every qubit, and measures. Running many such single-shot
circuits produces exactly the (bases, signs) records the estimators consume.

The circuits execute on the Aer statevector simulator here. To run on real
hardware, replace AerSimulator with a backend from QiskitRuntimeService and
submit the circuit batch through a Sampler primitive; nothing else changes.
"""

from __future__ import annotations
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from exact import ground_state, order_parameter                 # noqa: E402
from shadows import estimate_order_parameter, estimate_pauli     # noqa: E402


def _basis_change(qc: QuantumCircuit, q: int, basis: int):
    """Rotate qubit q so a Z measurement reads the chosen Pauli (0:X,1:Y,2:Z)."""
    if basis == 0:        # X
        qc.h(q)
    elif basis == 1:      # Y
        qc.sdg(q)
        qc.h(q)
    # basis == 2 (Z): no rotation.


def qiskit_shadows(psi: np.ndarray, n: int, n_snap: int,
                   rng: np.random.Generator | None = None, seed_sim: int = 0):
    """Collect random-Pauli shadows of `psi` using Qiskit + Aer (one shot each)."""
    rng = np.random.default_rng() if rng is None else rng
    backend = AerSimulator()
    bases = rng.integers(0, 3, size=(n_snap, n))
    circuits = []
    base = QuantumCircuit(n)
    base.initialize(psi, range(n))              # state preparation
    for m in range(n_snap):
        qc = base.copy()
        for q in range(n):
            _basis_change(qc, q, int(bases[m, q]))
        qc.measure_all()
        circuits.append(qc)
    tqc = transpile(circuits, backend)
    result = backend.run(tqc, shots=1, seed_simulator=seed_sim).result()

    signs = np.empty((n_snap, n), dtype=np.int8)
    for m in range(n_snap):
        bitstring = next(iter(result.get_counts(m)))          # single shot
        # Qiskit is little-endian: rightmost char is qubit 0.
        bits = np.array([int(c) for c in bitstring[::-1]], dtype=np.int8)
        signs[m] = 1 - 2 * bits
    return bases, signs


def _demo():
    rng = np.random.default_rng(0)
    n = 6
    x = rng.uniform(0.2, 2.0, size=n)
    _, psi = ground_state(x)
    O_exact = order_parameter(x, psi)
    bases, signs = qiskit_shadows(psi, n, n_snap=2000, rng=rng)
    O_qiskit = estimate_order_parameter(bases, signs, n)
    zz = estimate_pauli(bases, signs, {0: "Z", n - 1: "Z"})
    print(f"n = {n}")
    print(f"exact order parameter          : {O_exact:.4f}")
    print(f"Qiskit-shadow order parameter  : {O_qiskit:.4f}")
    print(f"Qiskit-shadow <Z_0 Z_{n-1}>      : {zz:.4f}")


if __name__ == "__main__":
    _demo()
