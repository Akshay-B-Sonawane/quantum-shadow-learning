# Learning Ground-State Properties of Quantum Spin Systems from Classical-Shadow Measurements

A hybrid quantum-classical pipeline that predicts ground-state properties of a
many-body Hamiltonian family from a small number of randomized quantum
measurements, benchmarked against tensor-network (DMRG) and exact
(Lanczos) solvers.

This is a compact, fully reproducible study built around three capabilities
that recur in near-term quantum algorithm research: ground-state simulation of
physical systems, tensor-network methods, and the use of quantum measurement
data together with classical machine learning to predict properties of quantum
systems.

## 1. Problem statement

A central question in near-term quantum computing is whether we can predict
physical properties of a many-body ground state efficiently, using only a
limited number of measurements and modest classical post-processing. Two
results frame the problem:

1. **Classical shadows.** Randomized single-qubit measurements produce a
   classical sketch of an unknown state from which many low-weight observables
   can be estimated. The number of measurements needed to predict a k-local
   observable to fixed accuracy scales like 3^k and is independent of the
   number of qubits (Huang, Kueng, Preskill, *Nature Physics* 2020) [1].

2. **Learning across a Hamiltonian family.** If the ground state depends on a
   control vector x (for example local fields or couplings), a classical model
   trained on measurement data at sampled x can predict ground-state properties
   at unseen x, with rigorous sample and generalization guarantees
   (Huang et al., *Science* 2022) [2].

We reproduce this behavior at a scale that runs on a laptop and connect it to
the classical solvers used to validate it: the Lanczos iterative eigensolver
for exact reference ground states [4], and DMRG on a matrix product state
ansatz for the tensor-network reference and for reaching chain lengths beyond
exact diagonalization [3].

### System studied

We use a disordered transverse-field Ising chain on n open-boundary sites,

    H(x) = - sum_{i=0}^{n-2} Z_i Z_{i+1}  -  sum_{i=0}^{n-1} x_i X_i ,

where x = (x_0, ..., x_{n-1}) in [0.2, 2.0]^n is the control vector. The uniform
model has a ferromagnet-to-paramagnet quantum phase transition near field
strength 1, so the family spans an ordered and a disordered regime. The target
property is a global order parameter,

    O(x) = mean over i < j of  <Z_i Z_j>  (roughly 1 when ordered, near 0 when disordered).

### Learning task

Given measurement data at a set of sampled control vectors {x^(t)}, learn a map
x -> O(x) that generalizes to unseen x. Labels are estimated from a finite
number M of classical-shadow snapshots per state, so the model is trained on
realistic, noisy measurement records rather than exact expectation values.

## 2. Proposed solution and pipeline

    control x  ->  ground state |psi(x)>  ->  randomized measurements  ->  classical ML  ->  O(x)
                    (Lanczos / DMRG)          (classical shadows)          (kernel ridge)

1. **Ground states.** `src/exact.py` computes the exact ground state with the
   Lanczos method (`scipy.sparse.linalg.eigsh`). `src/dmrg.py` computes it with
   two-site DMRG over an MPO/MPS built in quimb, which validates against exact
   at small n and scales past it.
2. **Measurements.** `src/shadows.py` implements random single-qubit Pauli
   shadows and unbiased Pauli estimators. `src/shadows_qiskit.py` runs the same
   protocol as Qiskit circuits on the Aer simulator (swap in a real backend
   through `QiskitRuntimeService` to run on hardware).
3. **Learning.** `src/learn.py` fits an RBF kernel ridge regressor mapping x to
   the shadow-estimated O(x), with a small cross-validated grid over the kernel
   bandwidth and regularization.
4. **Analysis.** `run_experiment.py` produces the phase-sweep, generalization,
   sample-complexity, and DMRG-validation figures and a JSON summary.

## 3. How to run

    pip install -r requirements.txt
    python run_experiment.py                 # all figures + results/summary.json
    python src/shadows_qiskit.py             # Qiskit + Aer measurement demo

The full experiment runs in about 100 seconds on a single core.

## 4. Results

All numbers below are from `results/summary.json` (n = 10 qubits, up to 160
training Hamiltonians, up to 1500 shadow snapshots per state).

**Validation and phase sweep** (`figures/fig1_phase_sweep.png`). Across the
field sweep, the DMRG order parameter matches exact Lanczos to about 1e-4, and
the shadow-trained model reproduces the ferromagnet-to-paramagnet crossover
from measurement data alone.

**Generalization** (`figures/fig2_generalization.png`). Test error on unseen
Hamiltonians falls as the training set grows:

| training Hamiltonians | 20 | 40 | 80 | 120 | 160 |
|---|---|---|---|---|---|
| RMSE, shadow labels | 0.053 | 0.049 | 0.044 | 0.033 | 0.028 |
| RMSE, exact labels | 0.049 | 0.045 | 0.040 | 0.025 | 0.020 |

The gap between the two curves is the price of learning from finite
measurements rather than exact values, and it shrinks as measurements increase.

**Sample complexity** (`figures/fig3_sample_complexity.png`). The label error
tracks the expected 1/sqrt(M) shadow scaling, and the model error follows it
down:

| snapshots M | 50 | 100 | 250 | 500 | 1000 | 1500 |
|---|---|---|---|---|---|---|
| shadow label RMSE | 0.100 | 0.073 | 0.050 | 0.033 | 0.026 | 0.019 |
| model test RMSE | 0.057 | 0.047 | 0.049 | 0.040 | 0.038 | 0.033 |

**Tensor-network convergence and scaling**
(`figures/fig4_dmrg_validation.png`). DMRG energy converges to the exact value
as the bond dimension grows (relative error from 1e-3 at bond dimension 2 to
about 1e-14 at bond dimension 16), and the order parameter is computed on
chains up to n = 28, well beyond exact diagonalization, agreeing with exact
where both are available (n <= 12).

## 5. Repository structure

    quantum-shadow-learning/
      README.md
      requirements.txt
      run_experiment.py            # driver: all figures + summary
      src/
        hamiltonians.py            # disordered TFIM family (sparse operators)
        exact.py                   # Lanczos ground states + exact observables
        dmrg.py                    # DMRG (MPO/MPS) ground states + observables
        shadows.py                 # classical shadows + Pauli estimators
        shadows_qiskit.py          # same protocol as Qiskit circuits on Aer
        learn.py                   # dataset assembly + kernel ridge learning
      figures/                     # generated plots
      results/summary.json         # generated numeric summary

## 6. Notes and possible extensions

- The larger-n DMRG experiment uses DMRG-computed labels; on hardware these
  would be replaced by classical-shadow estimates from the device.
- Natural extensions: predict full correlation profiles rather than a single
  scalar; add thermal-state (finite-temperature) targets via purification or
  METTS; use the geometry-aware shadow kernel of [2] in place of the RBF
  kernel; and study the classical-hardness settings that give a provable
  quantum-classical separation for the learning problem.

## References

[1] H.-Y. Huang, R. Kueng, J. Preskill, "Predicting many properties of a
    quantum system from very few measurements," Nature Physics 16, 1050 (2020).
    arXiv:2002.08953.

[2] H.-Y. Huang, R. Kueng, G. Torlai, V. V. Albert, J. Preskill, "Provably
    efficient machine learning for quantum many-body problems," Science 377,
    eabk3333 (2022). arXiv:2106.12627.

[3] U. Schollwoeck, "The density-matrix renormalization group in the age of
    matrix product states," Annals of Physics 326, 96 (2011). arXiv:1008.3477.

[4] C. Lanczos, "An iteration method for the solution of the eigenvalue problem
    of linear differential and integral operators," J. Res. Natl. Bur. Stand.
    45, 255 (1950).

[5] N. Killoran, T. R. Bromley, J. M. Arrazola, M. Schuld, N. Quesada,
    S. Lloyd, "Continuous-variable quantum neural networks," Phys. Rev.
    Research 1, 033063 (2019). arXiv:1806.06871.
