"""
End-to-end experiment driver.

Produces four figures and a JSON summary:
  fig1_phase_sweep.png     order parameter across the field sweep: exact vs DMRG
                           vs the shadow-trained model.
  fig2_generalization.png  test error vs number of training Hamiltonians.
  fig3_sample_complexity.png  test error vs number of shadow snapshots.
  fig4_dmrg_validation.png DMRG energy convergence and scaling beyond exact diag.

Run:  python run_experiment.py
"""

from __future__ import annotations
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from hamiltonians import sample_fields                       # noqa: E402
from exact import ground_state, order_parameter             # noqa: E402
from shadows import collect_shadows, estimate_order_parameter  # noqa: E402
from dmrg import dmrg_ground_state, order_parameter_from_mps, build_mpo  # noqa: E402
from learn import _fit_krr                                   # noqa: E402
import quimb.tensor as qtn                                   # noqa: E402

FIG = os.path.join(os.path.dirname(__file__), "figures")
RES = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

N_QUBITS = 10
N_TRAIN_POOL = 160
N_TEST = 80
M_MAX = 1500
SEED = 7

plt.rcParams.update({"figure.dpi": 130, "font.size": 11,
                     "axes.grid": True, "grid.alpha": 0.3})


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def build_pool(n, N, rng, with_shadows=False, m_max=0):
    """Ground states + exact O, optionally caching m_max shadow snapshots each."""
    X = sample_fields(n, N, rng=rng)
    pool = []
    for x in X:
        _, psi = ground_state(x)
        rec = {"x": x, "O_exact": order_parameter(x, psi)}
        if with_shadows:
            rec["bases"], rec["signs"] = collect_shadows(psi, n, m_max, rng=rng)
        pool.append(rec)
    return pool


def shadow_O(rec, n, M):
    """Order-parameter estimate from the first M cached snapshots of a record."""
    return estimate_order_parameter(rec["bases"][:M], rec["signs"][:M], n)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    n = N_QUBITS
    summary = {"n_qubits": n, "n_train_pool": N_TRAIN_POOL, "n_test": N_TEST,
               "m_max_snapshots": M_MAX, "seed": SEED}

    print("Building training pool (with cached shadows) ...")
    train_pool = build_pool(n, N_TRAIN_POOL, rng, with_shadows=True, m_max=M_MAX)
    print("Building test pool ...")
    test_pool = build_pool(n, N_TEST, rng)
    Xte = np.array([r["x"] for r in test_pool])
    yte = np.array([r["O_exact"] for r in test_pool])

    # ---------- Figure 2: generalization (test error vs N_train) ----------
    print("Experiment: generalization ...")
    Ntr_grid = [20, 40, 80, 120, 160]
    gen_shadow, gen_exact = [], []
    for Ntr in Ntr_grid:
        sub = train_pool[:Ntr]
        Xtr = np.array([r["x"] for r in sub])
        y_sh = np.array([shadow_O(r, n, M_MAX) for r in sub])
        y_ex = np.array([r["O_exact"] for r in sub])
        gen_shadow.append(rmse(yte, _fit_krr(Xtr, y_sh).predict(Xte)))
        gen_exact.append(rmse(yte, _fit_krr(Xtr, y_ex).predict(Xte)))
    summary["generalization"] = {"N_train": Ntr_grid,
                                 "rmse_shadow": gen_shadow,
                                 "rmse_exact": gen_exact}

    plt.figure(figsize=(5.4, 4))
    plt.plot(Ntr_grid, gen_shadow, "o-", label="trained on shadow labels")
    plt.plot(Ntr_grid, gen_exact, "s--", label="trained on exact labels")
    plt.xlabel("number of training Hamiltonians")
    plt.ylabel("test RMSE of predicted O(x)")
    plt.title("Generalization across the Hamiltonian family")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig2_generalization.png"))
    plt.close()

    # ---------- Figure 3: sample complexity (test error vs M) ----------
    print("Experiment: sample complexity ...")
    M_grid = [50, 100, 250, 500, 1000, 1500]
    sub = train_pool[:120]
    Xtr = np.array([r["x"] for r in sub])
    label_rmse, model_rmse = [], []
    for M in M_grid:
        y_sh = np.array([shadow_O(r, n, M) for r in sub])
        y_ex = np.array([r["O_exact"] for r in sub])
        label_rmse.append(rmse(y_ex, y_sh))                 # label noise
        model_rmse.append(rmse(yte, _fit_krr(Xtr, y_sh).predict(Xte)))
    summary["sample_complexity"] = {"M": M_grid,
                                    "label_rmse": label_rmse,
                                    "model_rmse": model_rmse}

    guide = label_rmse[0] * np.sqrt(M_grid[0]) / np.sqrt(M_grid)
    plt.figure(figsize=(5.4, 4))
    plt.loglog(M_grid, label_rmse, "o-", label="shadow label error")
    plt.loglog(M_grid, model_rmse, "s-", label="model test error")
    plt.loglog(M_grid, guide, "k:", label=r"$\propto 1/\sqrt{M}$")
    plt.xlabel("shadow snapshots per state, M")
    plt.ylabel("RMSE")
    plt.title("Sample complexity of measurement labels")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig3_sample_complexity.png"))
    plt.close()

    # ---------- Figure 1: phase sweep (exact vs DMRG vs learned model) ----------
    print("Experiment: phase sweep ...")
    # Train the deployed model on the full pool of shadow labels.
    Xtr_full = np.array([r["x"] for r in train_pool])
    y_full = np.array([shadow_O(r, n, M_MAX) for r in train_pool])
    model = _fit_krr(Xtr_full, y_full)

    hs = np.linspace(0.2, 2.0, 19)
    O_ex, O_dm, O_ml = [], [], []
    for h in hs:
        x = np.full(n, h)
        _, psi = ground_state(x)
        O_ex.append(order_parameter(x, psi))
        _, mps = dmrg_ground_state(x)
        O_dm.append(order_parameter_from_mps(mps, n))
        O_ml.append(float(model.predict(x.reshape(1, -1))[0]))
    summary["phase_sweep"] = {"h": hs.tolist(), "O_exact": O_ex,
                              "O_dmrg": O_dm, "O_model": O_ml}

    plt.figure(figsize=(5.4, 4))
    plt.plot(hs, O_ex, "-", lw=2, label="exact (Lanczos)")
    plt.plot(hs, O_dm, "x", ms=7, label="DMRG (tensor network)")
    plt.plot(hs, O_ml, "o", ms=5, label="shadow-trained model")
    plt.axvline(1.0, color="gray", ls=":", alpha=0.7)
    plt.text(1.02, 0.8, "crossover", color="gray", fontsize=9)
    plt.xlabel("transverse field  h  (uniform, x_i = h)")
    plt.ylabel("order parameter  O(x)")
    plt.title("Ferromagnet to paramagnet crossover")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig1_phase_sweep.png"))
    plt.close()

    # ---------- Figure 4: DMRG convergence + scaling beyond exact diag ----------
    print("Experiment: DMRG validation and scaling ...")
    x_fixed = np.full(12, 1.0)
    E_exact, _ = ground_state(x_fixed)
    chis = [2, 4, 8, 16, 32]
    err = []
    for chi in chis:
        mpo = build_mpo(x_fixed)
        d = qtn.DMRG2(mpo, bond_dims=[chi], cutoffs=1e-14)
        d.solve(tol=1e-12, verbosity=0)
        err.append(abs(float(d.energy) - E_exact) / abs(E_exact))
    ns = [8, 10, 12, 16, 20, 24, 28]
    O_scale, O_exact_small = [], []
    for nn in ns:
        x = np.full(nn, 0.8)
        _, mps = dmrg_ground_state(x)
        O_scale.append(order_parameter_from_mps(mps, nn))
        O_exact_small.append(order_parameter(x, ground_state(x)[1]) if nn <= 12 else np.nan)
    summary["dmrg"] = {"chi": chis, "rel_energy_error": err,
                       "n": ns, "O_dmrg": O_scale, "O_exact": O_exact_small}

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax[0].semilogy(chis, err, "o-")
    ax[0].set_xlabel("bond dimension  chi")
    ax[0].set_ylabel("relative energy error vs exact")
    ax[0].set_title("DMRG convergence (n = 12)")
    ax[1].plot(ns, O_scale, "o-", label="DMRG")
    ax[1].plot([m for m in ns if m <= 12],
               [v for m, v in zip(ns, O_exact_small) if m <= 12],
               "x", ms=9, label="exact (n <= 12)")
    ax[1].set_xlabel("chain length  n")
    ax[1].set_ylabel("order parameter O")
    ax[1].set_title("Scaling beyond exact diagonalization")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig4_dmrg_validation.png"))
    plt.close()

    summary["runtime_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done in {summary['runtime_seconds']} s. Figures in figures/, "
          f"summary in results/summary.json")


if __name__ == "__main__":
    main()
