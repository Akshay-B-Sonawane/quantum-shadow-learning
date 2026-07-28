"""
Learn a map from Hamiltonian parameters x to a ground-state property O(x).

Training labels come from a finite number of classical-shadow measurements of
each ground state, mimicking data that a quantum device would return. A kernel
ridge regressor (RBF kernel) then predicts O(x) at unseen x. This is the
small-scale analogue of the result in Huang et al. (Science 2022): a classical
model, trained on efficiently obtainable measurement data, generalizes across
the phase diagram of a many-body family.

Two experiments quantify the two axes the IBM role calls out:
  * generalization  (test error vs number of training Hamiltonians), and
  * sample complexity (test error vs number of shadow snapshots per state).
"""

from __future__ import annotations
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error

from exact import ground_state, order_parameter
from shadows import collect_shadows, estimate_order_parameter
from hamiltonians import sample_fields


def generate_exact_states(n, N, rng):
    """Return list of dicts with x, statevector psi, and exact O(x)."""
    X = sample_fields(n, N, rng=rng)
    data = []
    for x in X:
        _, psi = ground_state(x)
        data.append({"x": x, "psi": psi, "O_exact": order_parameter(x, psi)})
    return data


def shadow_labels(data, n, n_snap, rng):
    """Order-parameter labels estimated from n_snap shadow snapshots per state."""
    y = np.empty(len(data))
    for k, d in enumerate(data):
        b, s = collect_shadows(d["psi"], n, n_snap, rng=rng)
        y[k] = estimate_order_parameter(b, s, n)
    return y


def _fit_krr(Xtr, ytr):
    """RBF kernel ridge with a small grid search over (alpha, gamma)."""
    grid = GridSearchCV(
        KernelRidge(kernel="rbf"),
        {"alpha": [1e-3, 1e-2, 1e-1], "gamma": [0.05, 0.1, 0.3, 1.0]},
        cv=3, scoring="neg_root_mean_squared_error",
    )
    grid.fit(Xtr, ytr)
    return grid.best_estimator_


def train_eval(train_data, test_data, n, n_snap, rng, use_shadows=True):
    """Fit on training labels, return test RMSE against exact ground truth."""
    Xtr = np.array([d["x"] for d in train_data])
    Xte = np.array([d["x"] for d in test_data])
    yte = np.array([d["O_exact"] for d in test_data])       # ground truth
    if use_shadows:
        ytr = shadow_labels(train_data, n, n_snap, rng)
    else:
        ytr = np.array([d["O_exact"] for d in train_data])
    model = _fit_krr(Xtr, ytr)
    pred = model.predict(Xte)
    return float(np.sqrt(mean_squared_error(yte, pred))), model
